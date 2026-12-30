"""Read-only native process-tree memory and Windows hard-paging diagnostics.

The caller supplies its own native Fluent Popen PID. The sampler follows only
that verified process and its Toolhelp descendants; it controls no processes.
Working-set sums count shared pages once per process. PROCESS_MEMORY_COUNTERS_EX
PageFaultCount combines soft and hard faults. Only the separate PDH Memory
Pages Input/sec and Page Reads/sec counters describe system hard paging.
All measurements are auxiliary; sampling failure never changes protection.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import ntpath
import os
import re
import socket
import subprocess
import time

MIB = 1024 * 1024
FILETIME_UNIX_OFFSET = 116444736000000000
PDH_FMT_DOUBLE = 0x00000200
PDH_VALID_DATA = {0, 1}
MPI_COMMAND_CACHE_SECONDS = 12.0
MPI_PORT = re.compile(r'(?:^|\s)-mport\s+127\.0\.0\.1:127\.0\.0\.1:([0-9]{1,5}):0(?:\s|$)', re.I)


def _host_layout(image_path):
    """Return the exact version directory and sibling MPI node image."""
    value = ntpath.normpath(image_path or '')
    parts = value.split('\\')
    if (len(parts) < 5 or parts[-1].lower() != 'fl2020.exe'
            or parts[-2].lower() != '3ddp_host' or parts[-3].lower() != 'win64'
            or not re.fullmatch(r'fluent[0-9]+(?:\.[0-9]+){2}', parts[-4], re.I)
            or parts[-5].lower() != 'fluent'):
        return None
    version = ntpath.dirname(ntpath.dirname(ntpath.dirname(value)))
    return dict(version=version, installation=ntpath.dirname(version),
                node=ntpath.join(version, 'win64', '3ddp_node', 'fl_mpi2020.exe'),
                mpiexec=ntpath.join(version, 'multiport', 'mpi', 'win64', 'intel', 'bin', 'mpiexec.exe'))


def _root_installation(image_path):
    value = ntpath.normpath(image_path or '')
    if ntpath.basename(value).lower() == 'fluent.exe':
        directory = ntpath.dirname(value)
        if (ntpath.basename(directory).lower() == 'win64'
                and ntpath.basename(ntpath.dirname(directory)).lower() == 'ntbin'):
            installation = ntpath.dirname(ntpath.dirname(directory))
            if ntpath.basename(installation).lower() == 'fluent':
                return installation
    layout = _host_layout(value)
    return layout['installation'] if layout else None


class _ProcessEntry(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('usage', wintypes.DWORD),
        ('pid', wintypes.DWORD), ('heap', ctypes.c_size_t), ('module', wintypes.DWORD),
        ('threads', wintypes.DWORD), ('parent_pid', wintypes.DWORD),
        ('priority', wintypes.LONG), ('flags', wintypes.DWORD),
        ('name', wintypes.WCHAR * 260)]


class _ProcessMemory(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('page_fault_count', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('peak_working_set', 'working_set',
            'quota_peak_paged_pool', 'quota_paged_pool', 'quota_peak_nonpaged_pool',
            'quota_nonpaged_pool', 'pagefile_usage', 'peak_pagefile_usage', 'private_usage')]


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ('commit_total', 'commit_limit', 'commit_peak',
            'physical_total', 'physical_available', 'system_cache', 'kernel_total',
            'kernel_paged', 'kernel_nonpaged', 'page_size')] + [
        (name, wintypes.DWORD) for name in ('handle_count', 'process_count', 'thread_count')]


class _TcpRow(ctypes.Structure):
    _fields_ = [(name, wintypes.DWORD) for name in (
        'state', 'local_address', 'local_port', 'remote_address', 'remote_port', 'pid')]


class _PdhValue(ctypes.Union):
    _fields_ = [('long_value', wintypes.LONG), ('double_value', ctypes.c_double),
               ('large_value', ctypes.c_longlong), ('ansi_value', ctypes.c_char_p),
               ('wide_value', ctypes.c_wchar_p)]


class _PdhFormatted(ctypes.Structure):
    _fields_ = [('status', wintypes.DWORD), ('value', _PdhValue)]


class WindowsMemoryBackend:
    def __init__(self):
        if os.name != 'nt':
            raise RuntimeError('Native memory telemetry requires Windows')
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.psapi = ctypes.WinDLL('psapi', use_last_error=True)
        signatures = {
            'CreateToolhelp32Snapshot': ([wintypes.DWORD, wintypes.DWORD], wintypes.HANDLE),
            'Process32FirstW': ([wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)], wintypes.BOOL),
            'Process32NextW': ([wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)], wintypes.BOOL),
            'OpenProcess': ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            'GetProcessId': ([wintypes.HANDLE], wintypes.DWORD),
            'QueryFullProcessImageNameW': ([wintypes.HANDLE, wintypes.DWORD,
                wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            'GetProcessTimes': ([wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)]*4, wintypes.BOOL),
            'CloseHandle': ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.kernel, name)
            function.argtypes = arguments
            function.restype = result
        self.psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_ProcessMemory), wintypes.DWORD]
        self.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        self.psapi.GetPerformanceInfo.argtypes = [
            ctypes.POINTER(_PerformanceInfo), wintypes.DWORD]
        self.psapi.GetPerformanceInfo.restype = wintypes.BOOL
        self._pdh = None
        self._query = None
        self._counters = {}
        self._pdh_primed = False
        self._pdh_error = None

    @staticmethod
    def checked(value):
        if not value:
            raise ctypes.WinError(ctypes.get_last_error())
        return value

    @contextmanager
    def process(self, pid):
        # QUERY_INFORMATION | VM_READ; neither control nor modification rights.
        handle = self.checked(self.kernel.OpenProcess(0x0400 | 0x0010, False, int(pid)))
        try:
            yield handle
        finally:
            self.kernel.CloseHandle(handle)

    def process_snapshot(self):
        # Reject a PID created after enumeration began, including a PID recycled
        # between Toolhelp and the later handle open. A valid new child appears
        # on the next sample.
        captured = time.time_ns()//100 + FILETIME_UNIX_OFFSET
        handle = self.kernel.CreateToolhelp32Snapshot(2, 0)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        rows = []
        try:
            entry = _ProcessEntry()
            entry.size = ctypes.sizeof(entry)
            more = self.kernel.Process32FirstW(handle, ctypes.byref(entry))
            while more:
                rows.append(dict(pid=int(entry.pid), parent_pid=int(entry.parent_pid),
                                 executable_name=entry.name))
                more = self.kernel.Process32NextW(handle, ctypes.byref(entry))
        finally:
            self.kernel.CloseHandle(handle)
        return dict(captured_filetime_100ns=captured, processes=rows)

    def process_memory(self, pid):
        with self.process(pid) as handle:
            if int(self.kernel.GetProcessId(handle)) != int(pid):
                raise RuntimeError('Process handle identity differs from requested PID')
            created, exited, kernel, user = [wintypes.FILETIME() for _ in range(4)]
            self.checked(self.kernel.GetProcessTimes(handle,
                *[ctypes.byref(value) for value in (created, exited, kernel, user)]))
            creation = int(created.dwLowDateTime) | (int(created.dwHighDateTime) << 32)
            value = _ProcessMemory()
            value.size = ctypes.sizeof(value)
            self.checked(self.psapi.GetProcessMemoryInfo(handle, ctypes.byref(value), value.size))
            size = wintypes.DWORD(32768)
            image = ctypes.create_unicode_buffer(size.value)
            self.checked(self.kernel.QueryFullProcessImageNameW(handle, 0, image, ctypes.byref(size)))
            return dict(pid=int(pid), creation_time_100ns=creation,
                        image_path=image.value,
                        working_set_mib=value.working_set/MIB,
                        private_commit_mib=value.private_usage/MIB,
                        page_faults_total=int(value.page_fault_count),
                        process_lifetime_peak_working_set_mib=value.peak_working_set/MIB)

    def tcp_listeners(self):
        """Read IPv4 TCP owner PIDs directly; no shell or network packets."""
        library = ctypes.WinDLL('iphlpapi', use_last_error=True)
        function = library.GetExtendedTcpTable
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD),
                             wintypes.BOOL, wintypes.ULONG, wintypes.ULONG, wintypes.ULONG]
        function.restype = wintypes.DWORD
        size = wintypes.DWORD()
        status = function(None, ctypes.byref(size), False, 2, 5, 0)
        if status not in (0, 122):
            raise OSError(status, 'GetExtendedTcpTable sizing failed')
        for attempt in range(3):
            buffer = ctypes.create_string_buffer(size.value)
            status = function(buffer, ctypes.byref(size), False, 2, 5, 0)
            if status == 122:
                continue
            if status:
                raise OSError(status, 'GetExtendedTcpTable failed')
            count = wintypes.DWORD.from_buffer(buffer).value
            if ctypes.sizeof(wintypes.DWORD)+count*ctypes.sizeof(_TcpRow) > len(buffer):
                raise RuntimeError('Invalid TCP table row count')
            result = []
            for index in range(count):
                row = _TcpRow.from_buffer_copy(buffer,
                    ctypes.sizeof(wintypes.DWORD)+index*ctypes.sizeof(_TcpRow))
                if row.state == 2:
                    address = socket.inet_ntoa(int(row.local_address).to_bytes(4, 'little'))
                    result.append(dict(pid=int(row.pid), local_address=address,
                                       port=socket.ntohs(row.local_port & 0xffff)))
            return result
        raise RuntimeError('TCP table changed during three read attempts')

    def mpi_commands(self, root_pid=None):
        """Name-limited CIM query, called only through the sampler's 12s cache."""
        root_filter = '' if root_pid is None else ' OR ProcessId='+str(int(root_pid))
        command = (
            "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
            "Get-CimInstance Win32_Process -Filter \"Name='fl_mpi2020.exe' OR Name='mpiexec.exe'"+
            root_filter+"\" | "
            "Select-Object @{n='pid';e={$_.ProcessId}},ExecutablePath,CommandLine,"
            "@{n='creation_time_100ns';e={$_.CreationDate.ToFileTimeUtc()}} | ConvertTo-Json -Compress")
        result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=12,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            raise RuntimeError('MPI command inspection failed: '+result.stderr[-600:])
        decoded = json.loads(result.stdout.strip() or '[]')
        return decoded if isinstance(decoded, list) else [decoded]

    def performance_info(self):
        value = _PerformanceInfo()
        value.size = ctypes.sizeof(value)
        self.checked(self.psapi.GetPerformanceInfo(ctypes.byref(value), value.size))
        scale = value.page_size/MIB
        return dict(available=True, source='GetPerformanceInfo',
                    system_cache_mib=value.system_cache*scale,
                    commit_used_mib=value.commit_total*scale,
                    commit_limit_mib=value.commit_limit*scale,
                    commit_headroom_mib=(value.commit_limit-value.commit_total)*scale,
                    commit_peak_mib=value.commit_peak*scale,
                    physical_total_mib=value.physical_total*scale,
                    physical_available_mib=value.physical_available*scale,
                    kernel_paged_mib=value.kernel_paged*scale,
                    kernel_nonpaged_mib=value.kernel_nonpaged*scale)

    def _init_pdh(self):
        self._pdh = ctypes.WinDLL('pdh', use_last_error=True)
        signatures = {
            'PdhOpenQueryW': ([wintypes.LPCWSTR, ctypes.c_size_t,
                              ctypes.POINTER(wintypes.HANDLE)], wintypes.LONG),
            'PdhAddEnglishCounterW': ([wintypes.HANDLE, wintypes.LPCWSTR,
                ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)], wintypes.LONG),
            'PdhCollectQueryData': ([wintypes.HANDLE], wintypes.LONG),
            'PdhGetFormattedCounterValue': ([wintypes.HANDLE, wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_PdhFormatted)], wintypes.LONG),
            'PdhCloseQuery': ([wintypes.HANDLE], wintypes.LONG),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self._pdh, name)
            function.argtypes = arguments
            function.restype = result
        handle = wintypes.HANDLE()
        self._pdh_checked(self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(handle)), 'PdhOpenQueryW')
        self._query = handle
        for key, counter_path in (
                ('pages_input_per_sec', r'\Memory\Pages Input/sec'),
                ('page_reads_per_sec', r'\Memory\Page Reads/sec')):
            counter = wintypes.HANDLE()
            self._pdh_checked(self._pdh.PdhAddEnglishCounterW(
                self._query, counter_path, 0, ctypes.byref(counter)), 'PdhAddEnglishCounterW')
            self._counters[key] = counter

    @staticmethod
    def _pdh_checked(status, action):
        if status:
            raise RuntimeError(f'{action} failed with PDH status 0x{status & 0xffffffff:08x}')

    def paging_rates(self):
        try:
            if self._pdh_error:
                return dict(available=False, error=self._pdh_error, source='PDH')
            if self._query is None:
                self._init_pdh()
            self._pdh_checked(self._pdh.PdhCollectQueryData(self._query), 'PdhCollectQueryData')
            if not self._pdh_primed:
                self._pdh_primed = True
                return dict(available=False, state='priming', source='PDH')
            result = dict(available=True, source='PDH', scope='whole_system',
                          interpretation='Hard-paging reads into RAM, including mapped-file faults; not process-attributed')
            for key, counter in self._counters.items():
                value = _PdhFormatted()
                counter_type = wintypes.DWORD()
                self._pdh_checked(self._pdh.PdhGetFormattedCounterValue(
                    counter, PDH_FMT_DOUBLE, ctypes.byref(counter_type),
                    ctypes.byref(value)), 'PdhGetFormattedCounterValue')
                if value.status not in PDH_VALID_DATA:
                    raise RuntimeError(f'Invalid PDH sample status 0x{value.status:08x}')
                result[key] = max(0., float(value.value.double_value))
            return result
        except Exception as error:
            self._pdh_error = f'{type(error).__name__}: {error}'
            self.close()
            return dict(available=False, source='PDH', error=self._pdh_error)

    def close(self):
        if self._query is not None and self._pdh is not None:
            self._pdh.PdhCloseQuery(self._query)
            self._query = None


class ProcessMemorySampler:
    def __init__(self, root_pid, *, backend=None):
        if isinstance(root_pid, bool) or int(root_pid) <= 0:
            raise ValueError('Native root PID must be positive')
        self.root_pid = int(root_pid)
        self.backend = backend
        self.root_creation = None
        self._identities = {}
        self._previous_faults = {}
        self._peak_working_set = 0.
        self._peak_private_commit = 0.
        self._peak_process_count = 0
        self._init_error = None
        self._mpi_commands = {}
        self._mpi_discovery_at = None
        self._mpi_cache_error = None
        self._mpi_expected_nodes = None
        try:
            self.backend = backend or WindowsMemoryBackend()
            initial = self.backend.process_memory(self.root_pid)
            self.root_creation = int(initial['creation_time_100ns'])
            self._identities[self.root_pid] = self.root_creation
        except Exception as error:
            self._init_error = f'{type(error).__name__}: {error}'

    def _include_service_mpi(self, accepted, rows, captured):
        """Bind service-spawned ranks to this host's owned listening mport."""
        installation = _root_installation(accepted[self.root_pid].get('image_path'))
        info = dict(mpi_nodes_verified=0, mpi_launchers_verified=0,
                    mpi_association_available=True, mpi_state='not_applicable',
                    mpi_control_ports=[], mpi_expected_nodes=None)
        if installation is None:
            return [], info, []
        info['mpi_state'] = 'awaiting_host'
        hosts = {}
        for pid, record in accepted.items():
            layout = _host_layout(record.get('image_path'))
            if layout and ntpath.normcase(layout['installation']) == ntpath.normcase(installation):
                hosts[pid] = (record, layout)
        if not hosts:
            info['mpi_association_available'] = False
            return [], info, []
        try:
            listeners = self.backend.tcp_listeners()
            ports = {}
            for listener in listeners:
                host = hosts.get(int(listener['pid']))
                if host is None or listener['local_address'] not in ('0.0.0.0', '127.0.0.1'):
                    continue
                original, layout = host
                current = self.backend.process_memory(int(listener['pid']))
                if (current['creation_time_100ns'] != original['creation_time_100ns']
                        or ntpath.normcase(current.get('image_path', '')) != ntpath.normcase(original['image_path'])):
                    continue
                ports[int(listener['port'])] = layout
            info['mpi_control_ports'] = sorted(ports)
            if not ports:
                info.update(mpi_association_available=False, mpi_state='awaiting_control_listener')
                return [], info, []
            now = time.monotonic()
            if self._mpi_discovery_at is None or now-self._mpi_discovery_at >= MPI_COMMAND_CACHE_SECONDS:
                self._mpi_discovery_at = now
                try:
                    self._mpi_commands = {int(row['pid']): row
                                          for row in self.backend.mpi_commands(self.root_pid)}
                    self._mpi_cache_error = None
                except Exception as error:
                    self._mpi_commands = {}
                    self._mpi_cache_error = f'{type(error).__name__}: {error}'
            if self._mpi_cache_error:
                raise RuntimeError(self._mpi_cache_error)
            additions, errors = [], []
            expected_nodes = set()
            root_command = self._mpi_commands.get(self.root_pid)
            if root_command:
                root = accepted[self.root_pid]
                if (int(root_command['creation_time_100ns'])//10 == self.root_creation//10
                        and ntpath.normcase(root_command.get('ExecutablePath') or '') ==
                            ntpath.normcase(root.get('image_path') or '')):
                    ranks = re.search(r'(?:^|\s)-t\s*([0-9]+)(?:\s|$)',
                                      root_command.get('CommandLine') or '')
                    if ranks:
                        expected_nodes.add(int(ranks.group(1)))
            for pid, command in self._mpi_commands.items():
                if pid not in rows:
                    continue
                match = MPI_PORT.search(command.get('CommandLine') or '')
                if not match or int(match.group(1)) not in ports:
                    continue
                layout = ports[int(match.group(1))]
                image = ntpath.normcase(ntpath.normpath(command.get('ExecutablePath') or ''))
                node = image == ntpath.normcase(layout['node'])
                launcher = image == ntpath.normcase(layout['mpiexec'])
                if not node and not launcher:
                    continue
                try:
                    value = self.backend.process_memory(pid)
                    created = int(value['creation_time_100ns'])
                    # Win32_Process CreationDate is a CIM_DATETIME with 1us
                    # precision; GetProcessTimes retains the final 100ns digit.
                    # Compare their common precision, then cache/recheck the
                    # exact Win32 FILETIME on every later sample.
                    if (created//10 != int(command['creation_time_100ns'])//10
                            or created < self.root_creation or created > captured
                            or ntpath.normcase(value.get('image_path', '')) != image
                            or (pid in self._identities and self._identities[pid] != created)):
                        errors.append(dict(pid=pid, reason='MPI image/creation identity mismatch'))
                        continue
                    self._identities[pid] = created
                    value.update(membership='verified_mpi_control_port', mpi_control_port=int(match.group(1)))
                    if pid not in accepted:
                        additions.append(value)
                    if node:
                        info['mpi_nodes_verified'] += 1
                    if launcher:
                        info['mpi_launchers_verified'] += 1
                        ranks = re.search(r'(?:^|\s)-n\s+([0-9]+)(?:\s|$)', command.get('CommandLine') or '')
                        if ranks:
                            expected_nodes.add(int(ranks.group(1)))
                except Exception as error:
                    errors.append(dict(pid=pid, reason=f'{type(error).__name__}: {error}'))
            if len(expected_nodes) == 1:
                self._mpi_expected_nodes = next(iter(expected_nodes))
            expected = self._mpi_expected_nodes if len(expected_nodes) <= 1 else None
            info['mpi_expected_nodes'] = expected
            info['mpi_state'] = 'verified' if info['mpi_nodes_verified'] else 'awaiting_mpi_nodes'
            info['mpi_association_available'] = bool(info['mpi_nodes_verified'] and not errors
                and expected is not None and expected == info['mpi_nodes_verified'])
            if info['mpi_nodes_verified'] and expected is None:
                info['mpi_state'] = 'expected_count_unavailable'
            info['mpi_command_cache_age_seconds'] = max(0., now-self._mpi_discovery_at)
            return additions, info, errors
        except Exception as error:
            info.update(mpi_association_available=False, mpi_state='inspection_error',
                        mpi_error=f'{type(error).__name__}: {error}')
            return [], info, []

    def sample(self):
        result = dict(schema_version=1, available=False, root_pid=self.root_pid,
                      complete=False, mpi_nodes_verified=0, mpi_launchers_verified=0,
                      mpi_association_available=False, mpi_state='unavailable',
                      root_creation_time_100ns=self.root_creation, updated_unix=time.time(),
                      working_set_interpretation='Sum of process resident sets; shared pages can be counted in several processes',
                      page_faults_interpretation='PROCESS_MEMORY_COUNTERS_EX PageFaultCount: soft plus hard faults',
                      telemetry_only=True)
        if self._init_error:
            result['error'] = self._init_error
            return result
        try:
            snapshot = self.backend.process_snapshot()
            rows = {int(row['pid']): row for row in snapshot['processes']}
            if self.root_pid not in rows:
                raise RuntimeError('Native root is absent from the process snapshot')
            root = self.backend.process_memory(self.root_pid)
            if int(root['creation_time_100ns']) != self.root_creation:
                self._mpi_commands.clear()
                self._mpi_discovery_at = None
                self._mpi_expected_nodes = None
                raise RuntimeError('Native root PID was reused; creation time changed')
            accepted = {self.root_pid: root}
            rejected, errors = [], []
            pending = [row for row in rows.values() if row['pid'] != self.root_pid]
            while pending:
                next_pending, progressed = [], False
                for row in pending:
                    pid, parent = int(row['pid']), int(row['parent_pid'])
                    if parent not in accepted:
                        next_pending.append(row)
                        continue
                    progressed = True
                    try:
                        value = self.backend.process_memory(pid)
                        created = int(value['creation_time_100ns'])
                        expected = self._identities.get(pid)
                        if (created < int(accepted[parent]['creation_time_100ns'])
                                or created > int(snapshot['captured_filetime_100ns'])
                                or (expected is not None and expected != created)):
                            rejected.append(dict(pid=pid, reason='Creation-time identity mismatch'))
                            continue
                        self._identities[pid] = created
                        accepted[pid] = value
                    except Exception as error:
                        errors.append(dict(pid=pid, error=f'{type(error).__name__}: {error}'))
                if not progressed:
                    break
                pending = next_pending
            additions, mpi_info, mpi_errors = self._include_service_mpi(
                accepted, rows, int(snapshot['captured_filetime_100ns']))
            for record in additions:
                accepted[int(record['pid'])] = record
            rejected.extend(mpi_errors)
            processes = []
            faults_delta = 0
            new_previous = {}
            for pid, record in accepted.items():
                identity = (pid, int(record['creation_time_100ns']))
                previous = self._previous_faults.get(identity)
                current = int(record['page_faults_total'])
                if previous is not None:
                    # PageFaultCount is DWORD and can wrap during long sessions.
                    faults_delta += (current-previous) % (1 << 32)
                new_previous[identity] = current
                processes.append(dict(**record, parent_pid=rows[pid]['parent_pid'],
                                      executable_name=rows[pid].get('executable_name')))
            self._previous_faults = new_previous
            working = sum(p['working_set_mib'] for p in processes)
            commit = sum(p['private_commit_mib'] for p in processes)
            self._peak_working_set = max(self._peak_working_set, working)
            self._peak_private_commit = max(self._peak_private_commit, commit)
            self._peak_process_count = max(self._peak_process_count, len(processes))
            result.update(available=True, processes=processes, process_count=len(processes),
                          complete=not errors and not rejected and mpi_info['mpi_association_available'],
                          working_set_mib=working, private_commit_mib=commit,
                          page_faults_total=sum(p['page_faults_total'] for p in processes),
                          page_faults_since_previous=faults_delta,
                          peak_working_set_mib=self._peak_working_set,
                          peak_private_commit_mib=self._peak_private_commit,
                          peak_process_count=self._peak_process_count,
                          rejected_processes=rejected, process_errors=errors)
            result.update(mpi_info)
        except Exception as error:
            result.update(error=f'{type(error).__name__}: {error}')
        for name, function in (('system_memory', self.backend.performance_info),
                               ('paging', self.backend.paging_rates)):
            try:
                result[name] = function()
            except Exception as error:
                result[name] = dict(available=False, error=f'{type(error).__name__}: {error}')
        return result

    def close(self):
        if getattr(self, 'backend', None) is not None:
            try:
                self.backend.close()
            except Exception:
                pass

    def __del__(self):
        self.close()
