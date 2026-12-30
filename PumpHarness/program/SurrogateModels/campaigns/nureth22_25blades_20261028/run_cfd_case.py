"""Restartable native-Fluent campaign case, preserving the BladeSOP setup.

Only this runner's output directory and its recorded ASCII native work directory
are updated. Native checkpoint pairs alternate between two slots; an atomic
state file publishes a slot only after both HDF5 files and its reports validate.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

CAMPAIGN = Path(__file__).resolve().parent
PROJECT = CAMPAIGN.parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT/'fluent_pump_curves'))
from BladeSOP.config import OperatingPoint
from BladeSOP.cfd import settings_text, reports, finish
from BladeSOP.jobs import alive, runtimes
import run_point
from native_reports import parse_point

POLICY = dict(version='nureth22_25blades_v2_user_5pct', minimum_total_iterations=1000,
              monitor_samples=6, minimum_monitor_iteration_span=500,
              residual_samples=3, residual_limit=.001,
              residual_role='diagnostic_only',
              mass_imbalance_rel=.002, outlet_flow_error_rel=.002,
              head_range_rel=.05, efficiency_range_rel=.05, torque_range_rel=.05,
              authority='User SOP explicitly specifies 5 percent on 2026-10-28',
              range_definition='(max-min)/abs(mean) over last six monitors spanning at least 500 iterations')
RESIDUAL_KEYS = ('continuity', 'x_velocity', 'y_velocity', 'z_velocity', 'k', 'omega')
NATIVE_RECOVERY = dict(version='checkpoint_transport_recovery_v2',maximum_retries=2,
                       retryable_kinds=['mpi_transport','no_progress','license_transport'],
                       backoff_awake_seconds=6,license_backoff_awake_seconds=30)

class StopRequested(InterruptedError):
    """An explicit user stop, separate from native or filesystem errors."""
    pass


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def owned_native_children(parent_pid):
    """Read Windows process ancestry before taking over a stale runner lock."""
    if os.name != 'nt' or not parent_pid:
        return []
    import ctypes
    from ctypes import wintypes
    class Entry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD),
                    ('th32ProcessID', wintypes.DWORD), ('th32DefaultHeapID', ctypes.c_size_t),
                    ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', wintypes.LONG),
                    ('dwFlags', wintypes.DWORD), ('szExeFile', wintypes.WCHAR*260)]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateToolhelp32Snapshot(2, 0)
    if handle == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(), 'Cannot inspect native worker ancestry')
    entries = []
    try:
        row = Entry(); row.dwSize = ctypes.sizeof(Entry)
        more = kernel.Process32FirstW(handle, ctypes.byref(row))
        while more:
            entries.append((int(row.th32ProcessID), int(row.th32ParentProcessID), row.szExeFile))
            more = kernel.Process32NextW(handle, ctypes.byref(row))
    finally:
        kernel.CloseHandle(handle)
    descendants = {int(parent_pid)}
    for _ in range(len(entries)+1):
        found = {pid for pid, ppid, _ in entries if ppid in descendants}
        if found.issubset(descendants):
            break
        descendants.update(found)
    return [dict(pid=pid, executable=name) for pid, _, name in entries
            if pid != parent_pid and pid in descendants and re.match(r'fluent|fl\d|fl_mpi|cortex|cx\d|mpiexec|hydra|pmi_proxy', name, re.I)]


def acceptance_check(history):
    checks = dict(policy=dict(POLICY), accepted=False)
    if not history:
        return False, {**checks, 'reason': 'no_native_samples'}
    total = history[-1].get('iteration')
    checks['total_iterations'] = total
    checks['minimum_iterations_ok'] = finite(total) and total >= POLICY['minimum_total_iterations']
    if len(history) < POLICY['monitor_samples']:
        return False, {**checks, 'reason': 'insufficient_monitor_samples'}
    tail = history[-POLICY['monitor_samples']:]
    required = ('head_m', 'eta_h', 'torque_drive_nm', 'qv_m3_s',
                'mass_imbalance_rel', 'outlet_flow_error_rel', 'iteration')
    if any(not finite(row.get(key)) for row in tail for key in required):
        return False, {**checks, 'reason': 'missing_or_nonfinite_monitor'}
    steps = [row['iteration'] for row in tail]
    checks['monitor_iteration_span'] = steps[-1]-steps[0]
    checks['distinct_window_ok'] = all(b > a for a, b in zip(steps, steps[1:])) and steps[-1]-steps[0] >= POLICY['minimum_monitor_iteration_span']
    signatures = {(r.get('case'), r.get('rpm'), r.get('q_set_m3_s'),
                   r.get('rho_kg_m3'), r.get('mu_pa_s'), r.get('g_m_s2')) for r in tail}
    checks['same_operating_point_ok'] = len(signatures) == 1
    checks['physical_integrals_ok'] = all(r['head_m'] > 0 and 0 < r['eta_h'] <= 1 and r.get('p_shaft_w', 0) > 0 for r in tail)
    checks['mass_balance_ok'] = all(0 <= r['mass_imbalance_rel'] <= POLICY['mass_imbalance_rel'] for r in tail)
    checks['outlet_flow_error_ok'] = all(0 <= r['outlet_flow_error_rel'] <= POLICY['outlet_flow_error_rel'] for r in tail)
    checks['residual_ok'] = all(finite(row.get('residuals', {}).get(k)) and 0 <= row['residuals'][k] <= POLICY['residual_limit']
                                for row in tail[-POLICY['residual_samples']:] for k in RESIDUAL_KEYS)
    checks['residual_role'] = POLICY['residual_role']
    checks['residual_diagnostics'] = {k: [row.get('residuals', {}).get(k)
                                        for row in tail[-POLICY['residual_samples']:]]
                                      for k in RESIDUAL_KEYS}
    checks['window'] = {}
    for key, limit, label in [('head_m', POLICY['head_range_rel'], 'head'),
                              ('eta_h', POLICY['efficiency_range_rel'], 'efficiency'),
                              ('torque_drive_nm', POLICY['torque_range_rel'], 'torque')]:
        values = [r[key] for r in tail]
        mean = sum(values)/len(values)
        spread = (max(values)-min(values))/max(abs(mean), 1e-12)
        checks['window'][key] = dict(min=min(values), max=max(values), mean=mean,
                                     range_absolute=max(values)-min(values), range_relative=spread,
                                     limit_relative=limit)
        checks[label+'_stability_ok'] = spread <= limit
    flags = ['minimum_iterations_ok', 'distinct_window_ok', 'same_operating_point_ok',
             'physical_integrals_ok', 'mass_balance_ok', 'outlet_flow_error_ok',
             'head_stability_ok', 'efficiency_stability_ok', 'torque_stability_ok']
    accepted = all(checks[k] for k in flags)
    checks.update(accepted=accepted, failed_checks=[k for k in flags if not checks[k]])
    return accepted, checks


def valid_hdf(path):
    import h5py
    path = Path(path)
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        with h5py.File(path, 'r') as handle:
            return bool(list(handle.keys()))
    except (OSError, ValueError):
        return False


def checkpoint_valid(work, checkpoint, verify_hash=False):
    if not checkpoint:
        return False
    for kind in ('case', 'data'):
        path = work/checkpoint[kind]
        if not valid_hdf(path):
            return False
        if verify_hash and digest(path) != checkpoint[kind+'_sha256']:
            return False
    return True


class Runner:
    def __init__(self, case, operating, cores, max_iterations, advance_iterations=0):
        self.case = Path(case).resolve()
        self.out = self.case/'cfd'
        self.out.mkdir(exist_ok=True)
        self.op = OperatingPoint(**load(operating)).validate()
        if max_iterations < 1000 or max_iterations % 100:
            raise ValueError('Absolute max_iterations must be a multiple of 100 and at least 1000')
        if cores not in (1, 2, 4):
            raise ValueError('Supported requested cores: 1, 2, 4')
        self.max_iterations = max_iterations
        if advance_iterations < 0 or advance_iterations % 100:
            raise ValueError('Advance iterations must be a nonnegative multiple of 100')
        self.audit = load(self.case/'cad_audit.json')
        if not math.isclose(self.audit['scale'], self.op.cad_scale):
            raise ValueError('Operating CAD scale differs from geometry audit')
        self.mesh = self.case/'mesh/min_mixed_full_annulus.msh'
        blade = load(self.case/'blade_params.json')
        self.identity = dict(mesh_sha256=digest(self.mesh), blade_json_sha256=digest(self.case/'blade_params.json'),
                             geometry_sha256=fingerprint({k: blade[k] for k in ('global_parameters', 'blade_layers')}),
                             operating_point={k: v for k, v in asdict(self.op).items() if k != 'max_iterations'})
        from execution_policy import resolve_execution_policy
        from native_resource_guard import NativeResourceGuard
        self.execution_policy=resolve_execution_policy(CAMPAIGN,cores,self.identity['operating_point'])
        cores=self.execution_policy['cpu_cores']
        self.gpgpus=self.execution_policy['gpgpus']
        self.resource_guard=NativeResourceGuard(self.out/'native_resources.json',gpu_enabled=bool(self.gpgpus))
        self.state_path = self.out/'runner_state.json'
        self.state = load(self.state_path)
        if self.state and self.state['identity'] != self.identity:
            raise ValueError('Saved CFD identity differs from geometry, mesh or fixed operating point')
        if self.state:
            self.work = Path(self.state['work'])
        else:
            old = load(self.out/'status.json', {})
            native_key=str(self.case)+'|'+self.identity['mesh_sha256']
            self.work = Path(old['work']) if old.get('work') else Path(os.environ['TEMP'])/('nureth22_'+hashlib.sha256(native_key.encode()).hexdigest()[:16])
            self.state = dict(schema_version=1, runner=str(Path(__file__).resolve()), work=str(self.work),
                              identity=self.identity, history=[], active_checkpoint=None,
                              previous_checkpoint=None, effective_cores=cores, events=[], created_unix=time.time())
        if not str(self.work).isascii():
            raise ValueError('Native Fluent work directory must have an ASCII path')
        self.work.mkdir(parents=True, exist_ok=True)
        self.state['requested_cores'] = cores
        if self.execution_policy['validated'] and self.state['effective_cores']<cores:
            self.state.setdefault('events',[]).append(dict(time_unix=time.time(),event='qualified_core_increase',
                from_cores=self.state['effective_cores'],to_cores=cores,iteration=self.iteration,
                performance_policy_sha256=self.execution_policy['policy_sha256']))
            self.state['effective_cores']=cores
        self.state['execution_policy']=self.execution_policy
        if self.state['effective_cores'] > cores:
            self.state.setdefault('events',[]).append(dict(time_unix=time.time(),event='requested_core_reduction',
                 from_cores=self.state['effective_cores'],to_cores=cores,iteration=self.iteration))
            self.state['effective_cores']=cores
        self.state['max_iterations'] = max_iterations
        runtime = runtimes()
        if runtime.get('fluent_executable'):
            run_point.FLUENT = Path(runtime['fluent_executable'])
        self.lock_path = self.out/'runner.lock.json'
        self.required_end_iteration = self.iteration + advance_iterations
        if self.required_end_iteration > self.max_iterations:
            raise ValueError('Requested continuation exceeds the absolute iteration budget')

    def acquire(self):
        old = load(self.lock_path, {})
        if old.get('pid') and alive(old['pid']):
            raise RuntimeError(f'Case is already owned by running PID {old["pid"]}')
        children = owned_native_children(old.get('pid'))
        if children:
            raise RuntimeError(f'Previous runner exited while its native Fluent worker remains alive: {children}')
        if self.lock_path.exists():
            self.lock_path.unlink()
        fd = os.open(self.lock_path, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(dict(pid=os.getpid(), started_unix=time.time()), stream)

    def persist(self):
        self.state['updated_unix'] = time.time()
        save(self.state_path, self.state)

    def status(self, name, **extra):
        save(self.out/'status.json', dict(state=name, work=str(self.work), pid=os.getpid(),
             runner='nureth22_restartable_v1', cumulative_iterations=self.iteration,
             effective_cores=self.state['effective_cores'], max_iterations=self.max_iterations,
             gpgpus=getattr(self,'gpgpus',0),execution_backend=getattr(self,'execution_policy',{}).get('selected_mode','cpu'),
             updated_unix=time.time(), **extra))

    @property
    def iteration(self):
        return int((self.state.get('active_checkpoint') or {}).get('iteration', 0))

    def stopped(self):
        return any(p.exists() for p in (CAMPAIGN/'stop.flag', self.case/'stop.flag', self.out/'stop.flag'))

    def batch(self, commands, label):
        # Always allocate a fresh journal/transcript sequence, including retries.
        anchor=self.iteration
        key=f'{label}:{anchor}'
        recovery=self.state.setdefault('native_batch_recovery',{}).setdefault(key,
                 dict(policy=NATIVE_RECOVERY,failures=[],retries_used=0,completed=False))
        recovery['policy']=NATIVE_RECOVERY.copy()
        if recovery.get('exhausted'):
            raise RuntimeError(f'Native retry budget exhausted for {key}; committed checkpoint retained for review')
        while True:
            if self.stopped():
                raise StopRequested('Stop flag received before native batch/retry; committed checkpoint preserved')
            guard = getattr(self, 'resource_guard', None)
            if guard is not None:
                def waiting(memory):
                    self.status('waiting_resources', stage=label, resume_from_iteration=anchor,
                                memory_admission=memory.get('admission_available_mib'),
                                resource_state=memory.get('state'))
                if not guard.wait_before_launch(self.stopped, on_wait=waiting):
                    raise StopRequested('Stop flag received while waiting at a committed checkpoint')
            sequence = max([int(p.stem.split('_')[-1]) for p in self.work.glob('batch_*.jou')] or [-1])+1
            attempt_commands=[]
            for command in commands:
                write=re.fullmatch(r'(/file/write-(?:case|data)\s+"([^"]+)")(?:\s+yes)?',command)
                if write:
                    target=Path(write[2]);target=target if target.is_absolute() else self.work/target
                    command=write[1]+(' yes' if target.exists() else '')
                attempt_commands.append(command)
            if label=='export_committed_checkpoint' and (self.work/'field_export.csv').exists():
                (self.work/'field_export.csv').rename(self.work/f'field_export_partial_before_{sequence:04d}.csv')
            self.status('running', stage=label, current_sequence=sequence)
            if getattr(self,'resource_guard',None) is not None:
                self.resource_guard.state.update(cpu_cores=self.state['effective_cores'],gpgpus=self.gpgpus,
                    selected_mode=self.execution_policy['selected_mode'])
            try:
                text, log = run_point.run_batch(self.work, finish(attempt_commands), sequence, self.state['effective_cores'],
                         gpgpus=getattr(self,'gpgpus',0),resource_observer=getattr(self,'resource_guard',None))
                recovery.update(completed=True,successful_sequence=sequence,successful_log=str(log))
                self.persist()
                return text, log
            except Exception as error:
                stderr = self.work/f'batch_{sequence:04d}.stderr.log'
                detail=error.as_dict() if hasattr(error,'as_dict') else dict(failure_kind=type(error).__name__,retryable=False)
                evidence=str(error)+'\n'+str(detail.get('evidence',''))
                if stderr.exists():evidence+='\n'+stderr.read_text(encoding='utf-8',errors='replace')[-12000:]
                transcript=Path(detail['transcript']) if detail.get('transcript') else None
                if transcript and transcript.exists():
                    evidence+='\n'+transcript.read_text(encoding='utf-8',errors='replace')[-12000:]
                failure=dict(sequence=sequence,time_unix=time.time(),iteration=anchor,
                             effective_cores=self.state['effective_cores'],message=str(error),**detail)
                recovery['failures'].append(failure)
                self.state.setdefault('events',[]).append(dict(event='native_batch_failed',stage=label,**failure))
                self.persist()
                hpc = re.search(r'(?:insufficient|not enough|unable to (?:check ?out|obtain)|cannot (?:check ?out|obtain)|not (?:available|licensed)|exceed[^\n]*)[^\n]{0,100}(?:hpc|parallel licen[sc]e|licensed[^\n]{0,30}(?:process(?:or|es)|core))|(?:hpc|parallel)[^\n]{0,100}(?:not available|not licensed|exceed|insufficient|licen[sc]e[^\n]{0,40}(?:error|fail|denied))', evidence, re.I)
                if self.state['effective_cores'] == 4 and hpc:
                    if owned_native_children(os.getpid()):
                        raise RuntimeError('HPC fallback waits for this runner native descendants to exit') from error
                    checkpoint=self.state.get('active_checkpoint')
                    if checkpoint and not checkpoint_valid(self.work,checkpoint,True):
                        raise ValueError('Committed checkpoint failed integrity before HPC fallback') from error
                    self.state['events'].append(dict(time_unix=time.time(), event='explicit_parallel_license_fallback',
                                                     from_cores=4, to_cores=2, evidence=hpc.group(0), sequence=sequence))
                    self.state['effective_cores'] = 2
                    self.persist()
                    continue
                transient=(getattr(error,'retryable',False) is True
                           and detail.get('failure_kind') in NATIVE_RECOVERY['retryable_kinds'])
                if transient and recovery['retries_used']>=NATIVE_RECOVERY['maximum_retries']:
                    recovery['exhausted']=True
                    self.persist()
                if not transient or recovery.get('exhausted') or self.stopped():
                    raise
                # Retrying replays the journal from the committed source slot.
                # Verify ownership and both source files before launching again.
                children=owned_native_children(os.getpid())
                for _ in range(5):
                    if not children:break
                    if self.stopped():raise StopRequested('Stop flag received during native process drain') from error
                    time.sleep(1)
                    children=owned_native_children(os.getpid())
                if children:
                    raise RuntimeError(f'Native recovery waits for owned descendants to exit: {children}') from error
                checkpoint=self.state.get('active_checkpoint')
                if checkpoint and not checkpoint_valid(self.work,checkpoint,True):
                    raise ValueError('Committed checkpoint failed integrity before native recovery') from error
                pending=self.state.get('pending_batch')
                if label=='iterate_and_checkpoint' and (not checkpoint or not pending or pending.get('from_iteration')!=anchor):
                    raise ValueError('Native recovery requires a matching committed iteration and pending block') from error
                previous_cores=self.state['effective_cores']
                kind=detail['failure_kind']
                if previous_cores>1 and kind!='license_transport':
                    self.state['effective_cores']=max(1,previous_cores//2)
                backoff=(NATIVE_RECOVERY['license_backoff_awake_seconds'] if kind=='license_transport'
                         else NATIVE_RECOVERY['backoff_awake_seconds'])
                recovery['retries_used']+=1
                self.state['events'].append(dict(event='native_checkpoint_retry',time_unix=time.time(),stage=label,
                     iteration=anchor,failed_sequence=sequence,retry_number=recovery['retries_used'],
                     failure_kind=kind,backoff_awake_seconds=backoff,
                     from_cores=previous_cores,to_cores=self.state['effective_cores']))
                self.persist()
                self.status('retry_wait',stage=label,failed_sequence=sequence,retry_number=recovery['retries_used'],
                            recovery_failure_kind=kind,resume_from_iteration=anchor,
                            retry_backoff_awake_seconds=backoff)
                for _ in range(backoff):
                    if self.stopped():raise StopRequested('Stop flag received during native recovery backoff') from error
                    time.sleep(1)
                print(json.dumps(dict(event='native_checkpoint_retry',stage=label,iteration=anchor,
                     failed_sequence=sequence,effective_cores=self.state['effective_cores'],
                     retry_number=recovery['retries_used']),ensure_ascii=False),flush=True)
                continue

    def material_readback(self, case_path):
        import h5py
        with h5py.File(case_path, 'r') as handle:
            text = bytes(handle['settings/Rampant Variables'][0]).decode('utf-8')
        verified = {}
        for name, expected in [('density', self.op.rho), ('viscosity', self.op.mu)]:
            m = re.search(r'\(lbe fluid.*?\('+name+r' \(constant \. ([-+0-9.eE]+)\)', text, re.S)
            if not m or not math.isclose(float(m[1]), expected, rel_tol=1e-10):
                raise ValueError('Persisted native material differs: '+name)
            verified[name] = float(m[1])
        for pattern, expected in [(r'\(operating-density\s+([-+0-9.eE]+)\)', 0.),
                                  (r'\(gravity/z\s+([-+0-9.eE]+)\)', -self.op.gravity)]:
            m = re.search(pattern, text)
            if not m or not math.isclose(float(m[1]), expected, abs_tol=1e-10):
                raise ValueError('Persisted pressure/gravity setting differs')
        save(self.out/'material_readback.json', verified)

    def commit(self, slot, iteration, history, log):
        checkpoint = dict(slot=slot, iteration=iteration, case=f'checkpoint_{slot}.cas.h5',
                          data=f'checkpoint_{slot}.dat.h5', source_transcript=str(log))
        if not checkpoint_valid(self.work, checkpoint):
            raise ValueError('Native checkpoint case/data pair is missing or invalid HDF5')
        for kind in ('case', 'data'):
            checkpoint[kind+'_sha256'] = digest(self.work/checkpoint[kind])
        self.state['previous_checkpoint'] = self.state.get('active_checkpoint')
        self.state['active_checkpoint'] = checkpoint
        self.state['history'] = history
        self.state.pop('pending_batch', None)
        self.persist()

    def setup(self):
        checkpoint = self.state.get('active_checkpoint')
        if checkpoint:
            if not checkpoint_valid(self.work, checkpoint, True):
                previous = self.state.get('previous_checkpoint')
                if not checkpoint_valid(self.work, previous, True):
                    raise ValueError('Neither committed native checkpoint pair passes integrity checks')
                self.state['events'].append(dict(time_unix=time.time(), event='recovered_previous_checkpoint', iteration=previous['iteration']))
                self.state['active_checkpoint'] = previous
                self.state['previous_checkpoint'] = None
                self.state['history'] = [r for r in self.state['history'] if r['iteration'] <= previous['iteration']]
                self.persist()
            self.material_readback(self.work/self.state['active_checkpoint']['case'])
            return
        # Adopt an existing SOP checkpoint only after checking its original inputs.
        old_result = load(self.out/'result.json', {})
        old_op = load(self.out/'operating_input.json', {})
        legacy_case, legacy_data = self.work/'restart.cas.h5', self.work/'restart.dat.h5'
        if old_result.get('history') and valid_hdf(legacy_case) and valid_hdf(legacy_data):
            if not (self.work/'mesh.msh').exists() or digest(self.work/'mesh.msh') != self.identity['mesh_sha256']:
                raise ValueError('Existing SOP native mesh differs; cannot adopt checkpoint')
            for k, v in self.identity['operating_point'].items():
                if k not in old_op or not math.isclose(old_op[k], v, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError('Existing SOP operating inputs differ; cannot adopt checkpoint')
            self.material_readback(legacy_case)
            for source, target in [(legacy_case, self.work/'checkpoint_a.cas.h5'), (legacy_data, self.work/'checkpoint_a.dat.h5')]:
                shutil.copy2(source, target)
            self.commit('a', old_result['history'][-1]['iteration'], old_result['history'], old_result.get('source_transcript', 'legacy_SOP_checkpoint'))
            return
        self.persist()
        save(self.out/'operating_input.json', asdict(self.op))
        if (self.work/'mesh.msh').exists() and digest(self.work/'mesh.msh') != self.identity['mesh_sha256']:
            raise ValueError('Native work directory contains a different mesh')
        if not (self.work/'mesh.msh').exists():
            shutil.copy2(self.mesh, self.work/'mesh.msh')
        template = (PROJECT/'fluent_pump_curves/SIMULATION_physical.set').read_text(encoding='utf-8')
        (self.work/'physical.set').write_text(settings_text(template, self.op), encoding='utf-8')
        setup_case = self.work/'setup.cas.h5'
        setup_verified = self.work/'setup_verified.json'
        if not valid_hdf(setup_case):
            setup = ['/file/set-tui-version "20.2"', '/file/read-case "mesh.msh"', '/mesh/check', '/mesh/quality',
                     '/define/boundary-conditions/modify-zones/zone-name fluid annular_passage_solid',
                     '/define/boundary-conditions/modify-zones/zone-name interior interior-annular_passage_solid',
                     '/define/boundary-conditions/modify-zones/zone-type inlet pressure-inlet',
                     '/define/boundary-conditions/modify-zones/zone-type outlet mass-flow-outlet',
                     '/file/read-settings "physical.set"',
                     f'/define/named-expressions/add rotor_omega definition "{-self.op.rpm*2*math.pi/60:.16g} [rad/s]" quit',
                     f'/define/named-expressions/add outlet_volume_flow definition "{self.op.outlet_flow_m3_s:.16g} [m^3/s]" quit',
                     '/define/boundary-conditions/set/fluid annular_passage_solid () mrf-motion? yes mrf-omega no "rotor_omega" mrf-x-origin no 0 mrf-y-origin no 0 mrf-z-origin no 0 quit',
                     '/define/boundary-conditions/set/wall blade hub () relative? yes rotating? yes omega no 0 quit',
                     '/define/boundary-conditions/set/wall shroud () relative? no rotating? yes omega no 0 quit',
                     f'/define/boundary-conditions/set/mass-flow-outlet outlet () mass-flow no "outlet_volume_flow*{self.op.rho:.16g} [kg/m^3]" quit',
                     '/define/operating-conditions/operating-density? yes 0',
                     f'/define/operating-conditions/gravity yes 0 0 {-self.op.gravity:.16g}',
                     '/solve/set/p-v-coupling 24', "(rpsetvar 'pseudo-transient-formulation? #t)",
                     "(rpsetvar 'pseudo-auto-time-step-scale-factor 0.01)",
                     "(rpsetvar 'pressure-coupled/courant-number 5)", "(rpsetvar 'mom/scheme 1)",
                     '/solve/monitors/residual/check-convergence yes yes yes yes yes yes',
                     '/solve/monitors/residual/convergence-criteria 0.001 0.001 0.001 0.001 0.001 0.001',
                     '/solve/monitors/residual/check-convergence no no no no no no',
                     '/file/write-case "setup.cas.h5"'+(' yes' if setup_case.exists() else '')]
            text, log = self.batch(setup, 'setup')
            (self.out/'setup.log').write_text(text, encoding='utf-8')
            if re.search(r'non-positive volume detected|left-handed faces detected', text, re.I):
                raise ValueError('Native mesh integrity check failed')
            save(setup_verified, dict(case_sha256=digest(setup_case), mesh_sha256=self.identity['mesh_sha256']))
        elif not setup_verified.exists():
            text, log = self.batch(['/file/set-tui-version "20.2"', '/file/read-case "setup.cas.h5"',
                                    '/mesh/check', '/mesh/quality'], 'verify_preexisting_setup_mesh')
            if re.search(r'non-positive volume detected|left-handed faces detected', text, re.I):
                raise ValueError('Native mesh integrity check failed')
            save(setup_verified, dict(case_sha256=digest(setup_case), mesh_sha256=self.identity['mesh_sha256']))
        self.material_readback(setup_case)
        commands = ['/file/set-tui-version "20.2"', '/file/read-case "setup.cas.h5"',
                    '/solve/initialize/hyb-initialization']
        for kind, suffix in [('case', 'cas'), ('data', 'dat')]:
            path = self.work/f'checkpoint_a.{suffix}.h5'
            commands.append(f'/file/write-{kind} "{path.name}"'+(' yes' if path.exists() else ''))
        _, log = self.batch(commands, 'initialize_and_commit_iteration_zero')
        self.commit('a', 0, [], log)

    def result(self, accepted, checks, training_eligible=False):
        latest = self.state['history'][-1] if self.state['history'] else {}
        record = dict(latest, history=self.state['history'], checks=checks,
                      convergence_checks=checks, converged=accepted, engineering_accepted=accepted,
                      training_eligible=training_eligible, smoke_test=False,
                      acceptance_basis='fixed_campaign_numerical_acceptance_v1',
                      native_work=str(self.work), checkpoint=self.state['active_checkpoint'],
                      identity=self.identity, cumulative_iterations=self.iteration,
                      max_iterations=self.max_iterations, effective_cores=self.state['effective_cores'],
                      events=self.state['events'], updated_unix=time.time())
        save(self.out/'result.json', record)
        return record

    def export(self, accepted, checks):
        if not self.state['history']:
            return False
        checkpoint = self.state['active_checkpoint']
        destination = self.work/'field_export.csv'
        if destination.exists():
            destination.unlink()
        commands = ['/file/set-tui-version "20.2"',
                    f'/file/read-case "{checkpoint["case"]}"', f'/file/read-data "{checkpoint["data"]}"',
                    '/file/export/ascii "field_export.csv" () yes absolute-pressure x-velocity y-velocity z-velocity () yes']
        _, log = self.batch(commands, 'export_committed_checkpoint')
        count = 0
        with destination.open(encoding='ascii', newline='') as stream:
            reader = csv.reader(stream)
            header = [s.strip() for s in next(reader)]
            expected = {'cellnumber', 'x-coordinate', 'y-coordinate', 'z-coordinate',
                        'absolute-pressure', 'x-velocity', 'y-velocity', 'z-velocity'}
            if set(header) != expected or len(header) != len(expected):
                raise ValueError('Unexpected native field columns')
            for row in reader:
                if len(row) != len(header) or not all(math.isfinite(float(v)) for v in row):
                    raise ValueError('Nonfinite or malformed native field row')
                count += 1
        if not count:
            raise ValueError('Native field export is empty')
        dataset = self.case/'dataset'
        dataset.mkdir(exist_ok=True)
        for source, target in [(destination, dataset/'flow_field.csv'), (self.case/'blade_params.json', dataset/'blade_params.json')]:
            tmp = target.with_name(target.name+'.tmp')
            shutil.copy2(source, tmp)
            tmp.replace(target)
        metadata = dict(rho_kg_m3=self.op.rho, mu_pa_s=self.op.mu, g_m_s2=self.op.gravity,
                        rated_rpm=self.op.rpm, qv_m3_s=self.state['history'][-1]['qv_m3_s'],
                        rated_qv_m3_s=self.op.outlet_flow_m3_s, omega_rad_s=-self.op.rpm*2*math.pi/60,
                        rotation_origin_xyz_m=[0, 0, 0], velocity_frame='absolute', coordinates='physical_m',
                        pressure_kind='absolute_static_pressure_pa', operating_density_kg_m3=0,
                        engineering_accepted=accepted, training_eligible=False, smoke_test=False,
                        source='native_fluent', cell_count=count, cad_scale=self.audit['scale'],
                        mesh_sha256=self.identity['mesh_sha256'], geometry_sha256=self.identity['geometry_sha256'],
                        csv_sha256=digest(dataset/'flow_field.csv'), source_case=str(self.work/checkpoint['case']),
                        source_data=str(self.work/checkpoint['data']), source_case_sha256=checkpoint['case_sha256'],
                        source_data_sha256=checkpoint['data_sha256'], native_iteration=self.iteration,
                        export_transcript=str(log), acceptance_policy=POLICY)
        save(dataset/'operating_conditions.json', metadata)
        save(dataset/'fluent_performance.json', self.result(accepted, checks, False))
        from FluentWallTorque import export_committed_case
        wall_audit = export_committed_case(self.case, dataset)
        metadata.update(wall_faces_sha256=wall_audit['wall_faces_sha256'],
                        wall_torque_verification_sha256=digest(dataset/'wall_torque_verification.json'),
                        wall_torque_native_verified=wall_audit['native_comparison']['passed'],
                        operating_pressure_pa=wall_audit['operating_pressure_pa'])
        save(dataset/'operating_conditions.json', metadata)
        from BladeSOP.check_dataset import verify
        verify(self.case)
        metadata['training_eligible'] = accepted
        save(dataset/'operating_conditions.json', metadata)
        save(dataset/'fluent_performance.json', self.result(accepted, checks, accepted))
        return True

    def execute(self):
        self.acquire()
        started = time.time()
        try:
            if self.stopped() and not self.state.get('active_checkpoint'):
                self.persist()
                self.result(False, {'reason': 'stop_flag_before_native_initialization', 'policy': POLICY})
                self.status('needs_review', stop_reason='stop_flag', training_eligible=False)
                return dict(case=self.case.name, accepted=False, cumulative_iterations=0, stop_reason='stop_flag')
            self.setup()
            accepted, checks = acceptance_check(self.state['history'])
            while (not accepted or self.iteration < self.required_end_iteration) and self.iteration < self.max_iterations and not self.stopped():
                current = self.state['active_checkpoint']
                target_slot = 'b' if current['slot']=='a' else 'a'
                expected_iteration = self.iteration+100
                commands = ['/file/set-tui-version "20.2"', f'/file/read-case "{current["case"]}"',
                            f'/file/read-data "{current["data"]}"', '/solve/iterate 100', *reports()]
                for kind, suffix in [('case', 'cas'), ('data', 'dat')]:
                    path = self.work/f'checkpoint_{target_slot}.{suffix}.h5'
                    commands.append(f'/file/write-{kind} "{path.name}"'+(' yes' if path.exists() else ''))
                self.state['pending_batch'] = dict(from_iteration=self.iteration, to_iteration=expected_iteration, slot=target_slot)
                self.persist()
                text, log = self.batch(commands, 'iterate_and_checkpoint')
                point = parse_point(text, case=self.case.name, rpm=self.op.rpm, q_set=self.op.outlet_flow_m3_s,
                                    rho=self.op.rho, mu=self.op.mu, g=self.op.gravity, operating_density=0)
                if point['iteration'] != expected_iteration:
                    raise ValueError(f'Native iteration {point["iteration"]} differs from expected {expected_iteration}')
                point.update(source_transcript=str(log), rotation_origin_xyz_m=[0, 0, 0],
                             recorded_unix=time.time(), effective_cores=self.state['effective_cores'])
                history = self.state['history']+[point]
                self.commit(target_slot, expected_iteration, history, log)
                accepted, checks = acceptance_check(history)
                self.result(accepted, checks)
                print(json.dumps(dict(case=self.case.name, iteration=self.iteration, accepted=accepted,
                                      H=point['head_m'], eta=point['eta_h'],
                                      failed=checks.get('failed_checks', [checks.get('reason')]))), flush=True)
                if abs(point['head_m']) > 100 or point['mass_imbalance_rel'] > .1:
                    raise RuntimeError('Divergent head or mass balance; committed diagnostics retained')
            self.result(accepted, checks)
            exported = self.export(accepted, checks)
            reason = 'accepted' if accepted else 'stop_flag' if self.stopped() else 'absolute_iteration_budget_exhausted'
            self.state['last_run_wall_seconds'] = time.time()-started
            self.state['last_stop_reason'] = reason
            self.persist()
            self.status('completed' if accepted else 'needs_review', engineering_accepted=accepted,
                        training_eligible=accepted and exported, dataset_readback=exported,
                        stop_reason=reason, last_run_wall_seconds=time.time()-started)
            return dict(case=self.case.name, accepted=accepted, cumulative_iterations=self.iteration,
                        dataset_exported=exported, stop_reason=reason, work=str(self.work))
        except StopRequested:
            accepted,checks=acceptance_check(self.state['history'])
            self.result(accepted,checks,False)
            self.state['last_stop_reason']='stop_flag'
            self.persist()
            self.status('stopped_at_checkpoint',training_eligible=False,stop_reason='stop_flag',
                        resume_from_iteration=self.iteration)
            return dict(case=self.case.name,accepted=False,cumulative_iterations=self.iteration,
                        dataset_exported=False,stop_reason='stop_flag',work=str(self.work))
        except BaseException as error:
            # The committed slot remains the sole resume source after failures.
            accepted, checks = acceptance_check(self.state['history'])
            self.result(accepted, checks, False)
            conditions = self.case/'dataset/operating_conditions.json'
            if conditions.exists():
                value = load(conditions)
                value['training_eligible'] = False
                save(conditions, value)
            self.status('failed', error=str(error), training_eligible=False,
                        native_failure_kind=getattr(error,'failure_kind',type(error).__name__),
                        resume_from_iteration=self.iteration)
            raise
        finally:
            if load(self.lock_path, {}).get('pid') == os.getpid():
                # An interrupted Python wait can leave its owned native child
                # finishing the current block. Preserve the lock for recovery.
                if not owned_native_children(os.getpid()):
                    self.lock_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--operating', type=Path, required=True)
    parser.add_argument('--cores', type=int, default=4)
    parser.add_argument('--max-iterations', type=int, default=8000)
    parser.add_argument('--minimum-iterations', type=int, default=1000)
    parser.add_argument('--advance-iterations', type=int, default=0)
    args = parser.parse_args()
    if args.minimum_iterations < 1000 or args.minimum_iterations % 100:
        parser.error('minimum-iterations must be a multiple of 100 and >=1000')
    POLICY['minimum_total_iterations'] = args.minimum_iterations
    if args.minimum_iterations != 1000:
        POLICY['version'] = 'nureth22_5pct_confirmed_maturity_v3'
    runner = Runner(args.case, args.operating, args.cores, args.max_iterations, args.advance_iterations)
    print(json.dumps(runner.execute(), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
