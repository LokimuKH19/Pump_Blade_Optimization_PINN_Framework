"""Bounded, restartable native-Fluent operating-point calculation.

The solver works in one ASCII temporary directory. Only two restart files are
overwritten; every scalar sample and the original Fluent transcript are retained.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from native_reports import parse_point, convergence_check
from case_pressure_reference import read_pressure_reference, read_solver_numerics

FLUENT = Path(os.environ.get("FLUENT_EXE") or shutil.which("fluent") or "fluent.exe")


def awake_seconds():
    """Watchdog time excludes Windows sleep; do not change system power policy."""
    if os.name == 'nt':
        import ctypes
        ticks = ctypes.c_ulonglong()
        if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
            raise OSError('QueryUnbiasedInterruptTime failed')
        return ticks.value / 10_000_000
    return time.monotonic()


class FluentBatchError(RuntimeError):
    """Native failure evidence for the caller's bounded recovery policy."""
    def __init__(self, message, *, failure_kind, retryable=False, evidence="",
                 journal=None, transcript=None, stderr=None, returncode=None,
                 last_iteration=None, elapsed_awake_seconds=None, idle_awake_seconds=None,
                 elapsed_wall_seconds=None, suspend_gap_seconds=None):
        super().__init__(message)
        self.failure_kind = failure_kind
        self.retryable = retryable
        self.evidence = evidence
        self.journal = str(journal) if journal else None
        self.transcript = str(transcript) if transcript else None
        self.stderr = str(stderr) if stderr else None
        self.returncode = returncode
        self.last_iteration = last_iteration
        self.elapsed_awake_seconds = elapsed_awake_seconds
        self.idle_awake_seconds = idle_awake_seconds
        self.elapsed_wall_seconds = elapsed_wall_seconds
        self.suspend_gap_seconds = suspend_gap_seconds

    def as_dict(self):
        return {key: getattr(self, key) for key in (
            "failure_kind", "retryable", "evidence", "journal", "transcript", "stderr",
            "returncode", "last_iteration", "elapsed_awake_seconds", "idle_awake_seconds",
            "elapsed_wall_seconds", "suspend_gap_seconds")}


class FluentBatchTimeout(FluentBatchError, TimeoutError):
    """A structured timeout, also compatible with existing TimeoutError handlers."""


def classify_native_failure(text):
    """Prioritize concrete solver/input failures over their secondary MPI exits."""
    patterns = (
        # Explicit entitlement failures outrank any secondary client/port exit.
        ("license", False, r"licen[sc]e[^\n]*(?:denied|not available|not licensed|expired)|"
         r"(?:requested\s+)?feature[^\n]*(?:not found|does not exist|not available|not licensed|unknown)|"
         r"No such feature exists|licen[sc]e[^\n]*has expired|insufficient[^\n]*HPC"),
        ("numerical", False, r"floating[ -]point (?:exception|error)|divergence detected|AMG solver diverged"),
        ("memory", False, r"out of memory|Can't allocate new tree nodes|cannot allocate memory"),
        ("input", False, r"invalid command \[|(?:invalid|negative|zero)[^\n]{0,35}(?:cell volume|mesh)|"
         r"(?:cannot|unable to|error (?:in|while))[^\n]{0,40}(?:read|open)[^\n]{0,35}(?:case|data|mesh)|"
         r"mesh[^\n]{0,40}(?:invalid|corrupt|negative volume)"),
        ("native_startup", False, r"The fl process could not be started\."),
        # This exact local-client port-read failure can be transient after wake.
        # Concrete solver/input failures above and generic license errors below
        # retain their separate recovery meaning.
        ("license_transport", True,
         r"ANSYSLI\s+exited\s+or\s+could\s+not\s+read\s+server\s+port\s+['\"]?"
         r"(?:ANSYSLI_DEMO_PORT|FNE_PORT|ansyscl[A-Za-z0-9_.-]*)\b"),
        ("license", False, r"ANSYS LICENSE MANAGER ERROR:|Unexpected license problem; exiting\.|"
         r"(?:unable|failed|cannot|could not)\s+to\s+(?:check\s*out|obtain)[^\n]*licen[sc]e|"
         r"licen[sc]e[^\n]*(?:denied|not available|not licensed)|insufficient[^\n]*HPC"),
        ("mpi_transport", True, r"connection to proxy\s+\d+[^\n]*failed|"
         r"mpt_read:[^\n]*(?:errno\s*=\s*10054|read failed|failed)|"
         r"(?:hydra|mpiexec)[^\n]*(?:connection (?:reset|refused|closed)|process manager error)|"
         r"(?:MPI|PMI)[^\n]*(?:connection reset|connection closed|communication failure)"),
        ("native_abnormal_exit", False, r"Abnormal Exit!"),
        ("solver_error", False, r"^\s*Error:"),
    )
    for kind, retryable, expression in patterns:
        match = re.search(expression, text, re.M | re.I)
        if match:
            start = text.rfind("\n", 0, match.start()) + 1
            end = text.find("\n", match.end())
            return dict(failure_kind=kind, retryable=retryable,
                        evidence=text[start:end if end >= 0 else len(text)][:2000])
    return None


def native_failure_message(text):
    failure = classify_native_failure(text)
    return failure["evidence"] if failure else None


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def stop_owned_process(process):
    # The Popen handle identifies only the Fluent process launched by this run.
    if process.poll() is None:
        if os.name == 'nt':
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW, check=False)
        else:
            process.kill()


def _tail_text(path, limit=262144):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _file_activity(paths):
    result = {}
    for path in paths:
        try:
            stat = path.stat()
            result[str(path)] = (stat.st_size, stat.st_mtime_ns)
        except FileNotFoundError:
            pass
    return result


def _watchdog_setting(value, environment_name, default):
    number = float(os.environ.get(environment_name, default) if value is None else value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{environment_name} must be finite and positive")
    return number


def run_batch(work: Path, journal: str, sequence: int, cores: int = 8, *,
              no_progress_timeout_s=None, max_total_timeout_s=None,
              poll_interval_s=None, gpgpus=0, resource_observer=None) -> tuple[str, Path]:
    """Monitor only this launched Fluent tree, preserving native restart files.

    Progress is real log or checkpoint activity, measured in awake seconds.
    Healthy blocks may exceed 45 minutes; defaults are 15 minutes without file
    activity and a separate six-hour total cap. Environment overrides use
    FLUENT_BATCH_NO_PROGRESS_SECONDS / MAX_TOTAL_SECONDS / POLL_SECONDS.
    """
    if isinstance(gpgpus,bool) or not isinstance(gpgpus,int) or gpgpus<0:
        raise ValueError('gpgpus must be a nonnegative integer')
    no_progress = _watchdog_setting(no_progress_timeout_s, "FLUENT_BATCH_NO_PROGRESS_SECONDS", 900)
    max_total = _watchdog_setting(max_total_timeout_s, "FLUENT_BATCH_MAX_TOTAL_SECONDS", 21600)
    poll_interval = _watchdog_setting(poll_interval_s, "FLUENT_BATCH_POLL_SECONDS", 3)
    work = Path(work)
    journal_path = work / f"batch_{sequence:04d}.jou"
    journal_path.write_text(journal, encoding="ascii")
    before = set(work.glob("*.trn"))
    stderr_path = work / f"batch_{sequence:04d}.stderr.log"
    # Existing error logs are examined only after native activity changes them;
    # a failure from the previous invocation cannot poison a fresh retry.
    error_before = _file_activity(work.glob("*error*.log"))
    outputs = []
    for filename in re.findall(r'/file/write-(?:case|data)\s+"([^"]+)"', journal, re.I):
        target = Path(filename)
        outputs.append(target if target.is_absolute() else work / target)
    with stderr_path.open("wb") as err:
        command=[str(FLUENT), "3ddp", "-g", f"-t{cores}"]
        if gpgpus:command.append(f'-gpgpu={gpgpus}')
        command.extend(['-i',journal_path.name])
        process = subprocess.Popen(command,
                                   cwd=work, stdout=subprocess.DEVNULL, stderr=err,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        started = awake_seconds()
        started_wall = time.time()
        last_progress = started
        activity = _file_activity([stderr_path, *outputs])
        last_iteration = None
        transcript = None
        def fail(failure_kind, retryable, evidence, *, timeout=False):
            stop_owned_process(process)
            now = awake_seconds()
            elapsed_wall = time.time() - started_wall
            error_type = FluentBatchTimeout if timeout else FluentBatchError
            raise error_type(f"Fluent {failure_kind}: {evidence}; journal={journal_path}",
                failure_kind=failure_kind, retryable=retryable, evidence=evidence,
                journal=journal_path, transcript=transcript, stderr=stderr_path,
                returncode=process.poll(), last_iteration=last_iteration,
                elapsed_awake_seconds=now-started, idle_awake_seconds=now-last_progress,
                elapsed_wall_seconds=elapsed_wall,
                suspend_gap_seconds=max(0.0, elapsed_wall-(now-started)))
        while process.poll() is None:
            new = set(work.glob("*.trn")) - before
            if new:
                transcript = max(new, key=lambda p: p.stat().st_mtime)
            error_activity = _file_activity(work.glob("*error*.log"))
            changed_errors = [Path(path) for path, stamp in error_activity.items()
                              if error_before.get(path) != stamp]
            paths = [stderr_path, *outputs, *new, *changed_errors]
            observed = _file_activity(paths)
            now = awake_seconds()
            if observed != activity:
                activity = observed
                last_progress = now
            stderr_text = _tail_text(stderr_path)
            text = "\n".join(_tail_text(path) for path in sorted(new))
            text += "\n" + stderr_text + "\n" + "\n".join(_tail_text(path) for path in changed_errors)
            iterations = re.findall(r"^\s*(\d+)\s+[+-]?(?:\d+\.?\d*|\.\d+)[eE][+-]?\d+\s", text, re.M)
            if iterations:
                last_iteration = int(iterations[-1])
            failure = classify_native_failure(text)
            if failure:
                fail(**failure)
            if resource_observer is not None:
                try:resource_failure=resource_observer(process,now-started,last_iteration)
                except Exception as error:
                    fail('resource_monitor_error',False,str(error))
                if resource_failure:
                    fail('resource_limit',False,str(resource_failure))
            if now - started > max_total:
                fail("total_budget", False, f"exceeded {max_total:g} awake seconds total budget", timeout=True)
            if now - last_progress > no_progress:
                fail("no_progress", True, f"no native log/checkpoint activity for {no_progress:g} awake seconds", timeout=True)
            time.sleep(poll_interval)
    if transcript is None:
        new = set(work.glob("*.trn")) - before
        transcript = max(new, key=lambda p: p.stat().st_mtime) if new else None
    if transcript is None:
        raise FluentBatchError(f"Fluent produced no transcript: {journal_path}",
            failure_kind="missing_transcript", retryable=False, journal=journal_path,
            stderr=stderr_path, returncode=process.poll())
    text = transcript.read_text(encoding="utf-8", errors="replace")
    stderr_text = _tail_text(stderr_path)
    error_activity = _file_activity(work.glob("*error*.log"))
    changed_errors = [Path(path) for path, stamp in error_activity.items() if error_before.get(path) != stamp]
    failure = classify_native_failure(text + '\n' + stderr_text + '\n' + '\n'.join(_tail_text(p) for p in changed_errors))
    if failure:
        fail(**failure)
    if process.returncode not in (0, None) or "CODEX_BATCH_COMPLETE" not in text:
        fail("incomplete_batch", False, f"returncode={process.returncode}; completion marker={bool('CODEX_BATCH_COMPLETE' in text)}")
    return text, transcript


def solve_point(*, work: Path, input_case: Path, input_data: Path | None,
                case: str, rpm: float, q: float, origin: tuple[float, float, float],
                max_blocks: int = 16, cores: int = 8, solver: str = "coupled",
                time_scale: float = .05,
                pressure_scheme: int | None = None,
                momentum_scheme: int | None = None,
                courant: float | None = None,
                rotating_zones: tuple[str, ...] = ("blade", "hub")) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    if not str(work).isascii():
        raise ValueError("Fluent work directory must use an ASCII path")
    start_case, start_data = work / "input.cas.h5", work / "input.dat.h5"
    if input_case.resolve() != start_case.resolve():
        shutil.copy2(input_case, start_case)
    if input_data is not None and input_data.resolve() != start_data.resolve():
        shutil.copy2(input_data, start_data)
    pressure_reference = read_pressure_reference(start_case)
    initial_numerics = read_solver_numerics(start_case)
    history = []
    started = time.time()
    x, y, z = origin
    status_path = work / "status.json"
    restart_case, restart_data = work / "restart.cas.h5", work / "restart.dat.h5"
    sequence = max([int(p.stem.split("_")[-1]) for p in work.glob("batch_*.jou")] or [0])
    for batch in range(math.ceil(max_blocks / 2)):
        sequence += 1
        load_case = start_case if batch == 0 else restart_case
        load_data = (start_data if input_data is not None else None) if batch == 0 else restart_data
        commands = ["/file/set-tui-version \"20.2\"", f'/file/read-case "{load_case.name}"']
        if load_data:
            commands.append(f'/file/read-data "{load_data.name}"')
        commands += [
            f'/define/named-expressions/edit rotor_omega definition "{-rpm * 2 * math.pi / 60:.15g} [rad/s]" quit',
            f'/define/named-expressions/edit outlet_volume_flow definition "{q:.15g} [m^3/s]" quit',
            f'/define/boundary-conditions/set/fluid annular_passage_solid () mrf-x-origin no {x:.15g} mrf-y-origin no {y:.15g} mrf-z-origin no {z:.15g} quit',
            '/file/auto-save/data-frequency 0',
            # Fluent 20.2 only prompts for targets of enabled equations. Re-enable
            # before resetting values, including after loading our saved case.
            '/solve/monitors/residual/check-convergence yes yes yes yes yes yes',
            '/solve/monitors/residual/convergence-criteria 1e-3 1e-3 1e-3 1e-3 1e-3 1e-3',
            # Run full monitoring blocks; the joint criterion below decides
            # acceptance, preventing premature stops on residuals alone.
            '/solve/monitors/residual/check-convergence no no no no no no',
        ]
        if solver == "simple":
            commands += ['/solve/set/p-v-coupling 20',
                         "(rpsetvar 'pseudo-transient-formulation? #f)",
                         '/solve/set/under-relaxation/pressure 0.3',
                         '/solve/set/under-relaxation/mom 0.5',
                         '/solve/set/under-relaxation/k 0.5',
                         '/solve/set/under-relaxation/omega 0.5']
        else:
            commands += ['/solve/set/p-v-coupling 24',
                         "(rpsetvar 'pseudo-transient-formulation? #t)",
                         f"(rpsetvar 'pseudo-auto-time-step-scale-factor {time_scale:.12g})"]
        if momentum_scheme is not None:
            commands.append(f"(rpsetvar 'mom/scheme {momentum_scheme})")
        if courant is not None:
            if not math.isfinite(courant) or courant <= 0:
                raise ValueError('Courant number must be finite and positive')
            commands.append(f"(rpsetvar 'pressure-coupled/courant-number {courant:.12g})")
        if pressure_scheme is not None:
            commands.append(f"(rpsetvar 'pressure/scheme {pressure_scheme})")
        if load_data is None:
            commands.append('/solve/initialize/hyb-initialization')
        for _ in range(min(2, max_blocks - 2 * batch)):
            commands += ['/solve/iterate 100',
                         '/report/fluxes/mass-flow no inlet outlet () no',
                         '/report/surface-integrals/flow-rate inlet outlet () total-pressure no',
                         '/report/surface-integrals/flow-rate inlet outlet () z-coordinate no',
                         '/report/surface-integrals/mass-weighted-avg inlet outlet () total-pressure no',
                         '/report/surface-integrals/mass-weighted-avg inlet outlet () z-coordinate no',
                         f'/report/forces/wall-moments yes {x:.15g} {y:.15g} {z:.15g} 0 0 1 no']
        for kind, path in (("case", restart_case), ("data", restart_data)):
            commands.append(f'/file/write-{kind} "{path.name}"' + (' yes' if path.exists() else ''))
        commands += ['(display "CODEX_BATCH_COMPLETE")', '(newline)', '/exit yes']
        write_json(status_path, {"state": "running", "case": case, "rpm": rpm, "q_set_m3_s": q,
                                 "blocks_completed": len(history), "batch": sequence,
                                 "started_unix": started, "updated_unix": time.time()})
        print(f"RUNNING {case} {rpm:g} rpm Q={q:.7g} batch={sequence}", flush=True)
        try:
            text, log = run_batch(work, "\n".join(commands) + "\n", sequence, cores)
        except Exception as error:
            # Imported callers must not leave a stale "running" work status.
            status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
            status.update(state="failed", error=str(error), updated_unix=time.time())
            write_json(status_path, status)
            raise
        actual_numerics = read_solver_numerics(restart_case)
        if actual_numerics['velocity_formulation'] != initial_numerics['velocity_formulation']:
            raise RuntimeError('Native solver changed velocity formulation unexpectedly')
        if momentum_scheme is not None and actual_numerics['momentum_scheme'] != momentum_scheme:
            raise RuntimeError('Native solver did not persist the requested momentum scheme')
        for block in re.split(r"^> /solve/iterate \d+\s*$", text, flags=re.M)[1:]:
            sample = parse_point(block, case=case, rpm=rpm, q_set=q, rotating_zones=rotating_zones,
                                 operating_density=pressure_reference['operating_density_kg_m3'])
            sample["source_transcript"] = str(log)
            sample["rotation_origin_xyz_m"] = list(origin)
            history.append(sample)
        if abs(history[-1]["head_m"]) > 100 or history[-1]["mass_imbalance_rel"] > .1:
            write_json(work / "diverged_samples.json", history)
            raise RuntimeError("Divergent head/mass balance; samples excluded from the performance curves")
        ok, checks = convergence_check(history)
        result = {**history[-1], "converged": ok, "convergence_checks": checks,
                  "iterations_added_this_call": 100 * len(history),
                  "initial_iteration": history[0]['iteration'] - 100,
                  "blocks_completed": len(history), "restart_case": str(restart_case),
                  "restart_data": str(restart_data), "history": history,
                  "solver_method": solver, "wall_clock_seconds": time.time() - started}
        result['pseudo_time_scale_factor'] = time_scale
        result['requested_pressure_scheme'] = pressure_scheme
        result['requested_momentum_scheme'] = momentum_scheme
        result['requested_courant_number'] = courant
        result['native_solver_numerics'] = actual_numerics
        warmup = actual_numerics['momentum_scheme'] == 0
        result['numerical_stage'] = 'initialization_only' if warmup else 'second_order'
        if warmup:
            # A first-order warmup can be stable, but cannot enter final curves.
            result['warmup_stable'] = ok
            result['converged'] = False
        write_json(work / "result.json", result)
        state = ('warmup_stable' if warmup else 'converged') if ok else 'continuing'
        write_json(status_path, {"state": state, "case": case,
                                "rpm": rpm, "q_set_m3_s": q, "blocks_completed": len(history),
                                "head_m": result["head_m"], "eta_h": result["eta_h"],
                                "updated_unix": time.time()})
        print(f"SAMPLE H={result['head_m']:.7g} eta={result['eta_h']} state={state}", flush=True)
        if ok:
            return result
        if (work / 'stop_after_batch.flag').exists():
            write_json(status_path, {'state': 'paused_after_checkpoint', 'case': case,
                                    'rpm': rpm, 'q_set_m3_s': q, 'updated_unix': time.time()})
            return result
    write_json(status_path, {"state": "iteration_limit", "case": case, "rpm": rpm,
                            "q_set_m3_s": q, "blocks_completed": len(history), "updated_unix": time.time()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--input-case", type=Path, required=True)
    parser.add_argument("--input-data", type=Path)
    parser.add_argument("--case", default="SIMULATION")
    parser.add_argument("--rpm", type=float, default=210)
    parser.add_argument("--q", type=float, required=True)
    parser.add_argument("--origin", type=float, nargs=3, required=True)
    parser.add_argument("--max-blocks", type=int, default=16)
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--solver", choices=("coupled", "simple"), default="coupled")
    parser.add_argument("--time-scale", type=float, default=.05)
    parser.add_argument("--pressure-scheme", type=int, choices=(12, 13, 14))
    parser.add_argument("--momentum-scheme", type=int, choices=(0, 1))
    parser.add_argument("--courant", type=float)
    args = parser.parse_args()
    try:
        result = solve_point(work=args.work, input_case=args.input_case, input_data=args.input_data,
                             case=args.case, rpm=args.rpm, q=args.q, origin=tuple(args.origin),
                             max_blocks=args.max_blocks, cores=args.cores, solver=args.solver,
                             time_scale=args.time_scale, pressure_scheme=args.pressure_scheme,
                             momentum_scheme=args.momentum_scheme, courant=args.courant)
        print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2), flush=True)
    except Exception as error:
        if args.work.exists():
            write_json(args.work / "status.json", {"state": "failed", "error": str(error), "updated_unix": time.time()})
        raise
