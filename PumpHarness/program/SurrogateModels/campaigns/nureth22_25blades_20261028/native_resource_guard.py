"""Lightweight native-worker resource observer; process ownership stays with caller.

The returned reason requests the caller's existing owned-Popen cleanup. This
module samples resources and writes its own JSON; it never controls a process.
Low physical headroom requests reclamation and a wait after the current
checkpoint. Only critical allocation/VRAM headroom may abort an in-flight block.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

MIB = 1024 * 1024
SAMPLE_INTERVAL_SECONDS = 3.0
CONSECUTIVE_FAILURE_LIMIT = 3
CHATGPT_RECLAIM_THRESHOLD_MIB = 768.0
CHATGPT_RECLAIM_INTERVAL_SECONDS = 120.0
HERE = Path(__file__).resolve().parent


def _reclaim_chatgpt_memory():
    return dict(state='disabled', working_set_reclaimed_mib=0)


class _MemoryStatus(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in (
            'total_physical', 'available_physical', 'commit_limit', 'commit_headroom',
            'total_virtual', 'available_virtual', 'available_extended_virtual')]


def memory_snapshot():
    """Read Windows physical availability and current commit headroom in MiB."""
    if os.name != 'nt':
        raise RuntimeError('GlobalMemoryStatusEx requires Windows')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    function = kernel.GlobalMemoryStatusEx
    function.argtypes = [ctypes.POINTER(_MemoryStatus)]
    function.restype = wintypes.BOOL
    value = _MemoryStatus(); value.length = ctypes.sizeof(value)
    if not function(ctypes.byref(value)):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(available_mib=value.available_physical/MIB,
                commit_headroom_mib=value.commit_headroom/MIB,
                total_physical_mib=value.total_physical/MIB,
                commit_limit_mib=value.commit_limit/MIB,
                memory_load_percent=int(value.load))


def gpu_snapshot(gpu_index=0):
    """Query actual device memory; the reported usage includes all GPU clients."""
    executable = shutil.which('nvidia-smi.exe') or shutil.which('nvidia-smi')
    if executable is None:
        raise RuntimeError('nvidia-smi is unavailable')
    result = subprocess.run([executable, '--id='+str(int(gpu_index)),
        '--query-gpu=memory.total,memory.free,memory.used', '--format=csv,noheader,nounits'],
        shell=False, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=2, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-300:]
        raise RuntimeError(f'nvidia-smi exited {result.returncode}: {detail}')
    rows = [line for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError('Expected one GPU memory row')
    values = [float(token.strip()) for token in rows[0].split(',')]
    if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Invalid GPU memory sample')
    total, free, used = values
    if total <= 0 or free > total or used > total:
        raise ValueError('Inconsistent GPU memory totals')
    return dict(gpu_index=int(gpu_index), gpu_total_mib=total,
                gpu_free_mib=free, gpu_used_mib=used)


def atomic_json(path, value):
    """Unique temporary file and short PermissionError retries on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        for attempt in range(3):
            try:
                if temporary is None:
                    descriptor, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
                    temporary = Path(name)
                    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
                        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                        stream.flush(); os.fsync(stream.fileno())
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 2:
                    raise
                # Recreate the temporary file even if the interrupted write
                # was partial; only a complete JSON document may be published.
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
                    temporary = None
                time.sleep(.04*(attempt+1))
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


class NativeResourceGuard:
    def __init__(self, output_json, gpu_enabled=False, minimum_available_mib=384,
                 minimum_commit_headroom_mib=2048, minimum_gpu_free_mib=768,
                 sustained_seconds=5, *, gpu_index=0):
        thresholds = dict(available_mib=float(minimum_available_mib),
                          commit_headroom_mib=float(minimum_commit_headroom_mib))
        if gpu_enabled:
            thresholds['gpu_free_mib'] = float(minimum_gpu_free_mib)
        if any(not math.isfinite(v) or v < 0 for v in thresholds.values()):
            raise ValueError('Resource thresholds must be finite and nonnegative')
        if not math.isfinite(float(sustained_seconds)) or sustained_seconds < 0:
            raise ValueError('sustained_seconds must be finite and nonnegative')
        self.output_json = Path(output_json)
        self.gpu_enabled = bool(gpu_enabled)
        self.gpu_index = int(gpu_index)
        self.sustained_seconds = float(sustained_seconds)
        self.thresholds = thresholds
        self.hard_thresholds = {'commit_headroom_mib': 512.0}
        if self.gpu_enabled:
            self.hard_thresholds['gpu_free_mib'] = 256.0
        self._telemetry = None
        self._telemetry_pid = None
        self._next_remediation_time = 0.0
        self.pause_at_checkpoint = False
        self._last_sample_time = None
        self._pressure_since = {}
        self._native_pid = None
        self._stop_reason = None
        self._last_remediation_time = None
        self.state = dict(schema_version=1, purpose='native resource protection',
            state='awaiting_first_sample', gpu_enabled=self.gpu_enabled,
            policy_version='checkpoint_boundary_memory_v2_20261102',
            hard_thresholds=self.hard_thresholds,
            physical_low_action='finish_current_block_then_wait_before_next_launch',
            thresholds=thresholds, sustained_seconds=self.sustained_seconds,
            sample_interval_seconds=SAMPLE_INTERVAL_SECONDS,
            consecutive_failure_limit=CONSECUTIVE_FAILURE_LIMIT,
            sample_current=None, sample_valid=False,
            minimum_observed_available_mib=None, minimum_observed_commit_headroom_mib=None,
            gpu_baseline_used_mib=None, gpu_peak_used_mib=None,
            consecutive_sampling_failures=0, consecutive_write_failures=0,
            remediation_state='not_requested', remediation_error=None,
            remediation_trigger_available_mib=CHATGPT_RECLAIM_THRESHOLD_MIB,
            remediation_interval_seconds=CHATGPT_RECLAIM_INTERVAL_SECONDS,
            gpu_usage_scope='whole_device_all_clients' if self.gpu_enabled else None,
            interpretation='Low headroom is a protective trigger; it does not identify the cause of CFD slowness')

    def wait_before_launch(self, stop_check, on_wait=None, *, sleep=None):
        """Wait with no Fluent alive; preserve runner, checkpoint and power guard."""
        sleep = sleep or time.sleep
        stable_since = None
        waiting = self.pause_at_checkpoint
        while not stop_check():
            now = time.monotonic()
            try:
                sample = memory_snapshot()
                if self.gpu_enabled:
                    sample.update(gpu_snapshot(self.gpu_index))
                required = max(2560.0, self.state.get('native_peak_working_set_mib', 0)+768.0)
                required_commit = max(4096.0, self.state.get('native_peak_private_commit_mib', 0)+1024.0)
                valid = all(math.isfinite(float(sample[k])) and sample[k] >= 0
                            for k in ('available_mib', 'commit_headroom_mib'))
                ready = (valid and sample['available_mib'] >= required
                         and sample['commit_headroom_mib'] >= required_commit
                         and (not self.gpu_enabled or sample['gpu_free_mib'] >= 768))
                if not ready:
                    waiting = True
                    stable_since = None
                    self._remediate(now, sample)
                elif stable_since is None:
                    stable_since = now
                duration = 0 if stable_since is None else now-stable_since
                self.state.update(state='waiting_resources' if waiting else 'ready_to_launch',
                    sample_current=sample, sample_valid=valid, updated_unix=time.time(),
                    admission_available_mib=required, admission_commit_headroom_mib=required_commit,
                    admission_stable_seconds=15, resource_stable_seconds=duration,
                    boundary_wait=True, active_native_pid=None, stop_reason=None)
                atomic_json(self.output_json, self.state)
                if ready and (not waiting or duration >= 15):
                    self.pause_at_checkpoint = False
                    return True
            except Exception as error:
                waiting = True
                stable_since = None
                self.state.update(state='waiting_for_resource_monitor', sampling_error=str(error),
                                  updated_unix=time.time(), active_native_pid=None)
            if on_wait:
                try:
                    on_wait(dict(self.state))
                    self.state.pop('wait_status_error',None)
                except OSError as error:
                    # A transient Windows reader can share status.json during
                    # atomic replacement. Keep the checkpoint and retry locally.
                    self.state['wait_status_error'] = str(error)
            sleep(SAMPLE_INTERVAL_SECONDS)
        return False

    def _remediate(self, now, sample):
        if self.gpu_enabled or now < self._next_remediation_time:
            return
        self._last_remediation_time = now
        self.state.update(remediation_attempt_unix=time.time(),
                          remediation_available_before_mib=sample.get('available_mib'), remediation_error=None)
        try:
            result = _reclaim_chatgpt_memory()
            delay = (max(3., float(result.get('retry_after_seconds', 3)))
                     if result.get('state') in ('cooldown','busy') else CHATGPT_RECLAIM_INTERVAL_SECONDS)
            self._next_remediation_time = now+delay
            self.state.update(remediation_state=result.get('state'),
                remediation_working_set_reclaimed_mib=result.get('working_set_reclaimed_mib'),
                remediation_retry_after_seconds=delay)
        except Exception as error:
            self._next_remediation_time = now+30
            self.state.update(remediation_state='error', remediation_error=str(error))

    def __call__(self, process, elapsed, last_iteration):
        now = time.monotonic()
        pid = int(process.pid)
        if pid != self._native_pid:
            self._native_pid = pid
            self._last_sample_time = None
            self._pressure_since.clear()
            self._stop_reason = None
            self.state.update(consecutive_sampling_failures=0, consecutive_write_failures=0,
                              state='awaiting_first_sample')
        if self._last_sample_time is not None and now-self._last_sample_time < SAMPLE_INTERVAL_SECONDS:
            return self._stop_reason
        self._last_sample_time = now
        self.state.update(active_native_pid=pid, elapsed_native_seconds=float(elapsed),
                          last_iteration=last_iteration, updated_unix=time.time(),
                          updated_at=datetime.now(timezone.utc).isoformat())
        reason = self._stop_reason
        try:
            sample = memory_snapshot()
            available = sample.get('available_mib')
            if (reason is None and not self.gpu_enabled and available is not None
                    and math.isfinite(float(available)) and 0 <= float(available) < CHATGPT_RECLAIM_THRESHOLD_MIB
                    and now >= self._next_remediation_time):
                self._remediate(now, sample)
                # Evaluate the original protection thresholds using fresh physical
                # and commit samples after remediation, even if reclaim failed.
                sample = memory_snapshot()
                self.state['remediation_available_after_mib'] = sample.get('available_mib')
            if self.gpu_enabled:
                sample.update(gpu_snapshot(self.gpu_index))
            for key in self.thresholds:
                if key not in sample or not math.isfinite(float(sample[key])) or float(sample[key]) < 0:
                    raise ValueError(f'Missing or invalid resource sample: {key}')
            self.state.update(sample_current=sample, sample_valid=True,
                              consecutive_sampling_failures=0, sampling_error=None)
            try:
                if self._telemetry_pid != pid:
                    from memory_telemetry import ProcessMemorySampler
                    self._telemetry = ProcessMemorySampler(pid)
                    self._telemetry_pid = pid
                diagnostic = self._telemetry.sample()
                self.state['native_memory'] = diagnostic
                self.state.pop('telemetry_error', None)
                if diagnostic.get('available') and diagnostic.get('complete'):
                    self.state['native_peak_working_set_mib'] = max(
                        self.state.get('native_peak_working_set_mib',0), diagnostic['working_set_mib'])
                    self.state['native_peak_private_commit_mib'] = max(
                        self.state.get('native_peak_private_commit_mib',0), diagnostic['private_commit_mib'])
            except Exception as error:
                self.state['telemetry_error'] = str(error)
            for key in ('available_mib', 'commit_headroom_mib'):
                name = 'minimum_observed_'+key
                old = self.state[name]
                self.state[name] = float(sample[key]) if old is None else min(old, float(sample[key]))
            if self.gpu_enabled:
                if self.state['gpu_baseline_used_mib'] is None:
                    self.state['gpu_baseline_used_mib'] = sample['gpu_used_mib']
                previous = self.state['gpu_peak_used_mib']
                self.state['gpu_peak_used_mib'] = sample['gpu_used_mib'] if previous is None else max(previous, sample['gpu_used_mib'])
            durations = {}
            self.pause_at_checkpoint = any(sample[k] < value for k,value in self.thresholds.items())
            self.state['pause_at_checkpoint'] = self.pause_at_checkpoint
            for key, threshold in self.hard_thresholds.items():
                if sample[key] < threshold:
                    self._pressure_since.setdefault(key, now)
                    durations[key] = max(0., now-self._pressure_since[key])
                else:
                    self._pressure_since.pop(key, None)
            self.state['pressure_durations_seconds'] = durations
            if reason is None:
                self.state['state'] = ('critical_pressure_pending' if durations else
                                       'checkpoint_wait_requested' if self.pause_at_checkpoint else 'healthy')
                for key, duration in durations.items():
                    if duration >= self.sustained_seconds:
                        reason = (f'resource pressure: {key}={sample[key]:.1f} MiB < '
                                  f'{self.hard_thresholds[key]:.1f} MiB for {duration:.1f}s')
                        self.state['state'] = 'resource_stop_requested'
                        break
        except Exception as error:
            self._pressure_since.clear()
            self.state.update(sample_valid=False, sampling_error=f'{type(error).__name__}: {error}',
                              pressure_durations_seconds={})
            self.state['consecutive_sampling_failures'] += 1
            self.state['state'] = 'sampling_error'
            if self.state['consecutive_sampling_failures'] >= CONSECUTIVE_FAILURE_LIMIT:
                self.pause_at_checkpoint = True
                self.state['state'] = 'monitoring_degraded_checkpoint_pending'
        # Report the prospective write as successful. Only a confirmed failure
        # increments the in-memory streak; its next successful JSON write clears it.
        previous_write_failures = self.state['consecutive_write_failures']
        self.state.update(consecutive_write_failures=0, persistence_error=None, stop_reason=reason)
        try:
            atomic_json(self.output_json, self.state)
        except Exception as error:
            self.state.update(consecutive_write_failures=previous_write_failures+1,
                              persistence_error=f'{type(error).__name__}: {error}')
            if reason is None:
                self.state['state'] = 'persistence_degraded'
            if self.state['consecutive_write_failures'] >= CONSECUTIVE_FAILURE_LIMIT:
                self.pause_at_checkpoint = True
                self.state['state'] = 'monitoring_degraded_checkpoint_pending'
            self.state['stop_reason'] = reason
        self._stop_reason = reason
        return reason
