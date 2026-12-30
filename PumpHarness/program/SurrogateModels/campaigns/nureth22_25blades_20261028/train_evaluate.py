"""Geometry-isolated HFB development, frozen refit, and one final evaluation.

The CLI is inert until an explicit subcommand is supplied. CFD CSVs are read
only after split membership is checked. Development never opens test CSVs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from training_io import atomic_write_json, atomic_write, atomic_replace, retry_io
from SurrogateFieldMetrics import (VERSION as FIELD_METRIC_VERSION, DEFINITION as FIELD_METRIC_DEFINITION,
                                    reference_statistics as field_reference_statistics, evaluate_fields)
CAMPAIGN = Path(__file__).resolve().parent
FIELDS = ("UR", "UT", "UZ", "P")
METRICS = {
    "total_head_m": {"unit": "m", "floor": 1e-4, "direction": "maximize"},
    "hydraulic_efficiency": {"unit": "fraction", "floor": 1e-3, "direction": "maximize"},
    "feature_velocity_m_s": {"unit": "m/s", "floor": 1e-3, "direction": "minimize"},
    "relative_velocity_mean_m_s": {"unit": "m/s", "floor": 1e-3, "direction": "minimize"},
    "relative_velocity_p95_m_s": {"unit": "m/s", "floor": 1e-3, "direction": "minimize"},
    "relative_velocity_max_m_s": {"unit": "m/s", "floor": 1e-3, "direction": "minimize"},
    "driving_torque_n_m": {"unit": "N m", "floor": 1e-4, "direction": "signed_diagnostic"},
}
PROFILES = {
    "baseline": dict(modes=8, high_modes=16, width=16, depth=6),
    "expanded": dict(modes=10, high_modes=20, width=24, depth=6),
    "large": dict(modes=12, high_modes=24, width=32, depth=8),
}
TRAINER_KEYS = {
    "modes", "high_modes", "width", "depth", "z_padding", "fourier_feature_bands", "hf_high_gate_init", "hf_use_local_highpass",
    "lr", "weight_decay", "field_loss_weights", "gradient_clip_norm", "data_weight", "physics_weight", "warmup_epochs", "ramp_epochs",
    "pressure_smoothing", "pressure_highpass_weight", "pressure_highpass_normalized", "pressure_supervision_mode",
    "physics_discretization", "rhie_chow_strength", "momentum_diagonal_floor", "convection_interpolation",
    "learn_ibm_params", "ibm_c_range", "ibm_epsilon_range", "ibm_hidden", "batch_size", "micro_batch_size", "slice_batch_size",
    "auto_cuda_batching", "cuda_memory_fraction", "use_activation_checkpointing", "sample_cache_size",
    "input_parameter_transform",
    "energy_flux_covariance_output", "energy_flux_covariance_weight",
    "pressure_moment_loss_weight",
    "field_loss_normalization",
}
TRAINING_KEYS = {"early_stopping_patience", "min_epochs", "lr_schedule", "min_lr", "lr_decay_factor", "lr_patience", "lr_decay_epochs", "precision",
                 "training_fit_diagnostic", "require_hydraulic_qualification"}


class TrainingStopped(RuntimeError):
    pass


class MissingTrainingCheckpointError(FileNotFoundError):
    """Completed-epoch evidence exists, but its actual weights were removed."""
    pass


def load_trial_config(path):
    """A JSON data interface: no imports, expressions, executable callbacks or test overrides."""
    raw = read_json(path) if path else {}
    nested = "trainer_parameters" in raw or "training" in raw
    if nested and set(raw) - {"trainer_parameters", "training", "schema_version", "trial_id", "description"}:
        raise ValueError(f"Unknown configuration sections: {set(raw) - {'trainer_parameters', 'training', 'schema_version', 'trial_id', 'description'}}")
    trainer, training = (raw.get("trainer_parameters", {}), raw.get("training", {})) if nested else (raw, {})
    if not isinstance(trainer, dict) or not isinstance(training, dict):
        raise ValueError("trainer_parameters and training must be JSON objects")
    if set(trainer) - TRAINER_KEYS or set(training) - TRAINING_KEYS:
        raise ValueError(f"Unknown trial parameters: trainer={set(trainer)-TRAINER_KEYS}, training={set(training)-TRAINING_KEYS}")
    for key in ("modes", "high_modes", "width", "depth", "batch_size", "slice_batch_size", "micro_batch_size", "sample_cache_size"):
        if key in trainer and (isinstance(trainer[key], bool) or not isinstance(trainer[key], int) or trainer[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lr", "weight_decay", "data_weight", "physics_weight", "gradient_clip_norm"):
        if key in trainer and (not isinstance(trainer[key], (int, float)) or not math.isfinite(trainer[key]) or trainer[key] < 0 or (key in {"lr", "gradient_clip_norm"} and trainer[key] == 0)):
            raise ValueError(f"Invalid {key}")
    if set(trainer.get("field_loss_weights", {})) - set(FIELDS):
        raise ValueError("field_loss_weights accepts UR/UT/UZ/P")
    if training.get("precision", "fp32") not in {"fp32", "tf32"}:
        raise ValueError("HFB Fourier/Chebyshev FFT path uses fp32; precision accepts fp32 or tf32 convolution/matmul acceleration")
    if training.get("lr_schedule", "constant") not in {"constant", "cosine", "plateau"}:
        raise ValueError("lr_schedule accepts constant/cosine/plateau")
    if trainer.get("field_loss_normalization", "absolute") not in {"absolute", "relative_energy", "p95_amplitude"}:
        raise ValueError("field_loss_normalization accepts absolute/relative_energy/p95_amplitude")
    return dict(trainer), dict(training)


def stop_paths(output, manifest):
    return [output / "stop.flag", Path(manifest).resolve().parent / "training" / "control" / "stop.flag",
            Path(manifest).resolve().parent / "stop.flag"]


def append_jsonl(path, row):
    def append():
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
    retry_io(append)


def resource_snapshot():
    import torch
    result = {}
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]
        m = Memory(); m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            result.update(available_mib=m.avail_phys / 1024**2, commit_headroom_mib=m.avail_page / 1024**2)
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result.update(gpu_used_mib=(total-free)/1024**2, gpu_total_mib=total/1024**2,
                      gpu_allocated_mib=torch.cuda.memory_allocated()/1024**2,
                      gpu_reserved_mib=torch.cuda.memory_reserved()/1024**2)
    return result


def field_metric(log):
    # Equal field weighting; pressure is normalized by its spatial contrast so
    # a large operating-pressure offset cannot conceal pressure-drop error.
    keys = ("field_ur_relative_l2_percent", "field_ut_relative_l2_percent", "field_uz_relative_l2_percent", "field_p_contrast_relative_l2_percent")
    values = [float(log[k]) for k in keys if log.get(k) is not None and math.isfinite(float(log[k]))]
    return sum(values) / len(values) if len(values) == len(keys) else None


def aggregate_case_field_errors(rows):
    """One definition for development/final, using each case's hard fluid mask."""
    values = []
    for row in rows:
        errors = row.get("field_errors", {})
        components = [errors.get(key, {}).get("pressure_contrast_relative_l2" if key == "P" else "relative_l2") for key in FIELDS]
        valid = all(isinstance(v, (int, float)) and math.isfinite(v) for v in components)
        row["field_relative_l2_percent"] = 100.0 * sum(components) / len(FIELDS) if valid else None
        if valid:
            values.append(row["field_relative_l2_percent"])
    legacy_mean = sum(values) / len(values) if values and len(values) == len(rows) else None
    if rows and all(all(row.get("field_errors", {}).get(field, {}).get("p95_normalized_l2_percent") is not None for field in FIELDS) for row in rows):
        normalized = []
        for row in rows:
            row["legacy_field_relative_l2_percent"] = row["field_relative_l2_percent"]
            components = [row["field_errors"][field]["p95_normalized_l2_percent"] for field in FIELDS]
            valid = all(isinstance(value, (int, float)) and math.isfinite(value) for value in components)
            row["field_relative_l2_percent"] = sum(components) / len(FIELDS) if valid else None
            if valid:
                normalized.append(row["field_relative_l2_percent"])
        return {"field_relative_l2_percent": sum(normalized) / len(normalized) if len(normalized) == len(rows) else None,
                "legacy_field_relative_l2_percent": legacy_mean, "field_metric_case_count": len(normalized),
                "field_metric_definition": FIELD_METRIC_DEFINITION, "field_metric_version": FIELD_METRIC_VERSION}
    return {"field_relative_l2_percent": legacy_mean,
            "field_metric_case_count": len(values),
            "field_metric_definition": "Equal case mean of the equal four-field mean: UR/UT/UZ relative L2 and pressure-contrast relative L2, in percent. The immutable blade mask defines fluid cells; cylindrical radius supplies volume weights. Absolute pressure error remains in the numerator; operating-pressure offsets cannot conceal pressure-drop error.",
            "field_metric_version": "hard_fluid_cylindrical_four_field_v1"}


def hydraulic_metric_scalars(report):
    metrics = report.get("comparison_relations", {}).get("native_to_model", {}).get("metrics", {})
    out = {}
    for prefix, key in (("head", "total_head_m"), ("efficiency", "hydraulic_efficiency")):
        row = metrics.get(key, {})
        out[f"{prefix}_mape_percent"] = row.get("stabilized_relative_mae_percent")
        out[f"{prefix}_pairwise_accuracy"] = row.get("pairwise_accuracy")
        out[f"{prefix}_spearman"] = row.get("spearman")
        out[f"{prefix}_valid_case_count"] = row.get("valid_case_count")
    return out


def read_json(path):
    return retry_io(lambda: json.loads(Path(path).read_text(encoding="utf-8-sig")))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    atomic_write_json(path, clean(value))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def physical_source_binding():
    return {"SurrogateHydraulics.py": digest(ROOT / "SurrogateHydraulics.py"),
            "training_hydraulics.py": digest(CAMPAIGN / "training_hydraulics.py"),
            "SurrogateModelingData.py": digest(ROOT / "SurrogateModelingData.py"),
            "FluentWallTorque.py": digest(ROOT / "FluentWallTorque.py")}


def resolve_path(value, base):
    p = Path(value).expanduser()
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


def load_manifest(path):
    from SurrogateModelingSplit import geometry_digest
    path = Path(path).resolve()
    doc = read_json(path)
    records = []
    for raw in doc["cases"]:
        record = copy.deepcopy(raw)
        record["case_id"] = str(raw["case_id"])
        record["folder"] = resolve_path(raw["folder"], path.parent)
        record["dataset_folder"] = resolve_path(raw.get("dataset_folder", str(record["folder"] / "dataset")), path.parent)
        record["split"] = str(raw["split"]).lower()
        if record["split"] not in {"train", "test"}:
            raise ValueError("Outer split must use train/test; validation is drawn from the 20 train geometries.")
        blade = record["dataset_folder"] / "blade_params.json"
        if not blade.is_file():
            blade = record["folder"] / "blade_params.json"
        if not blade.is_file() and raw.get("input_path"):
            blade = resolve_path(raw["input_path"], path.parent)
        if not blade.is_file() and raw.get("input_relative_path"):
            blade = resolve_path(raw["input_relative_path"], path.parent)
        if blade.is_file():
            geometry = read_json(blade)
        elif raw.get("blade_params"):
            geometry = raw["blade_params"]
        else:
            raise FileNotFoundError(f"Geometry JSON is required before planning: {record['case_id']}")
        # Match the trainer's geometry digest, including normalized int/float values.
        def normalize(value):
            if isinstance(value, dict):
                return {k: normalize(v) for k, v in value.items()}
            if isinstance(value, list):
                return [normalize(v) for v in value]
            return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value
        canonical = normalize({k: geometry[k] for k in ("global_parameters", "blade_layers")})
        record["geometry_sha256"] = hashlib.sha256(json.dumps(canonical, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
        record["geometry_json"] = blade
        record["_geometry"] = canonical
        records.append(record)
    ids = [r["case_id"] for r in records]
    hashes = [r["geometry_sha256"] for r in records]
    if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
        raise ValueError("Each campaign case must have a distinct ID and geometry hash.")
    counts = {s: sum(r["split"] == s for r in records) for s in ("train", "test")}
    if counts != {"train": 20, "test": 5}:
        raise ValueError(f"Expected exactly 20 train + 5 interpolation-test geometries, got {counts}.")
    membership = [{k: str(r[k]) for k in ("case_id", "dataset_folder", "split", "geometry_sha256")} for r in records]
    fingerprint = object_digest({"cases": sorted(membership, key=lambda x: x["case_id"]), "operating_point": doc.get("operating_point")})
    return doc, records, fingerprint


def interpolation_audit(records):
    """Check numeric design vectors against the convex hull of the 20 trains.

    Author-provided construction proof is retained when vectors are unavailable.
    Neither option uses CFD labels.
    """
    import numpy as np
    from scipy.optimize import linprog
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    def flatten(value, prefix=""):
        out = {}
        if isinstance(value, dict):
            for k, v in sorted(value.items()):
                out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                out.update(flatten(v, f"{prefix}[{i}]"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            out[prefix] = float(value)
        return out
    vectors = [flatten(r["_geometry"]) for r in records]
    keys = sorted(set.intersection(*(set(v) for v in vectors))) if vectors else []
    if not keys:
        return {"status": "construction_proof_required", "reason": "No common numeric design coordinates", "test_case_ids": [r["case_id"] for r in test]}
    by_id = {r["case_id"]: v for r, v in zip(records, vectors)}
    x = np.array([[by_id[r["case_id"]][k] for k in keys] for r in train])
    span = np.ptp(x, axis=0)
    active = span > 1e-12
    if not active.any():
        return {"status": "construction_proof_required", "reason": "Common generation metadata has no varying design coordinates"}
    xs = (x[:, active] - x[:, active].min(axis=0)) / span[active]
    rows = []
    for r in test:
        y = np.array([by_id[r["case_id"]][k] for k in keys])
        target = (y[active] - x[:, active].min(axis=0)) / span[active]
        sol = linprog(np.zeros(len(train)), A_eq=np.vstack((xs.T, np.ones(len(train)))), b_eq=np.r_[target, 1.0], bounds=(0, None), method="highs")
        residual = float(np.max(np.abs(xs.T @ sol.x - target))) if sol.success else None
        rows.append({"case_id": r["case_id"], "convex_hull": bool(sol.success and residual < 1e-7), "residual": residual,
                     "train_weights": {t["case_id"]: float(w) for t, w in zip(train, sol.x) if w > 1e-8} if sol.success else {}})
    return {"status": "verified" if all(r["convex_hull"] for r in rows) else "design_coordinates_outside_hull", "coordinate_scope": "actual_numeric_geometry_JSON_parameters", "coordinate_keys": [k for k, a in zip(keys, active) if a], "tests": rows}


def environment():
    import numpy as np
    import scipy
    import torch
    ram = {}
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]
        m = Memory()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            ram = {"total_bytes": m.total_phys, "available_bytes": m.avail_phys}
    gpu = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        gpu = {"name": torch.cuda.get_device_name(0), "total_bytes": total, "free_bytes": free}
    return {"python": sys.executable, "python_version": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": gpu, "ram": ram, "numpy": np.__version__, "scipy": scipy.__version__}


def data_check(record):
    """Read lightweight metadata, bind CSV hash, and enforce CFD acceptance."""
    folder = record["dataset_folder"]
    blade, field, metadata = (folder / n for n in ("blade_params.json", "flow_field.csv", "operating_conditions.json"))
    if any(not p.is_file() for p in (blade, field, metadata)):
        raise FileNotFoundError(f"{record['case_id']}: dataset requires blade_params.json, flow_field.csv, operating_conditions.json")
    from SurrogateModelingSplit import geometry_digest
    if geometry_digest(folder) != record["geometry_sha256"]:
        raise ValueError(f"Geometry changed after planning: {record['case_id']}")
    conditions = read_json(metadata)
    for key in ("qv_m3_s", "mu_pa_s", "rho_kg_m3", "omega_rad_s", "g_m_s2"):
        value = float(conditions[key])
        if not math.isfinite(value) or (key != "omega_rad_s" and value <= 0):
            raise ValueError(f"{record['case_id']}: invalid recorded {key}")
    if conditions.get("velocity_frame") != "absolute" or conditions.get("coordinates") != "physical_m":
        raise ValueError(f"{record['case_id']}: export absolute velocities and SI coordinates")
    if conditions.get("pressure_kind") not in {"absolute_static_pressure_pa", "absolute_static"}:
        raise ValueError(f"{record['case_id']}: specify absolute static pressure in Pa")
    status_path = resolve_path(record.get("status_path", str(record["folder"] / "cfd" / "status.json")), CAMPAIGN)
    status = read_json(status_path) if status_path.is_file() else {}
    sources = [status, conditions]
    accepted = any(v.get("training_eligible") is True or v.get("engineering_accepted") is True for v in sources)
    smoke = any(v.get("smoke") is True or v.get("smoke_test") is True for v in sources)
    if not accepted or smoke or any(v.get("training_eligible") is False for v in sources):
        raise ValueError(f"{record['case_id']}: CFD must be accepted and training eligible; status={status_path}")
    sha = digest(field)
    if conditions.get("csv_sha256") and conditions["csv_sha256"] != sha:
        raise ValueError(f"{record['case_id']}: CSV SHA256 differs from export metadata")
    with field.open(encoding="utf-8-sig") as f:
        columns = [c.strip().lower() for c in next(csv.reader(f))]
    required = {"x-coordinate", "y-coordinate", "z-coordinate", "x-velocity", "y-velocity", "z-velocity", "absolute-pressure"}
    if not required.issubset(columns):
        raise ValueError(f"{record['case_id']}: missing canonical Fluent CSV columns {required - set(columns)}")
    return {"case_id": record["case_id"], "geometry_sha256": record["geometry_sha256"], "csv_sha256": sha, "conditions": conditions, "status_path": str(status_path), "status": status}


def check_locked_conditions(checks, operating):
    expected = {"rho_kg_m3": operating.get("rho"), "mu_pa_s": operating.get("mu"), "g_m_s2": operating.get("gravity")}
    if "rpm" in operating:
        expected["omega_rad_s"] = -abs(float(operating["rpm"])) * 2 * math.pi / 60
    for check in checks:
        for key, target in expected.items():
            if target is not None and not math.isclose(float(check["conditions"][key]), float(target), rel_tol=1e-5, abs_tol=1e-9):
                raise ValueError(f"{check['case_id']}: recorded {key} differs from campaign operating_point")
        target = operating.get("outlet_flow_m3_s")
        if target is not None:
            condition = check["conditions"]
            prescribed = condition.get("rated_qv_m3_s", condition.get("q_set_m3_s", target))
            if not math.isclose(float(prescribed), float(target), rel_tol=1e-8, abs_tol=1e-11):
                raise ValueError(f"{check['case_id']}: prescribed outlet flow differs from campaign operating_point")
            tolerance = float(condition.get("acceptance_policy", {}).get("outlet_flow_error_rel", .002))
            if abs(float(condition["qv_m3_s"]) - float(target)) / abs(float(target)) > tolerance + 1e-9:
                raise ValueError(f"{check['case_id']}: measured outlet flow exceeds the CFD acceptance tolerance")


def preprocessing_importer_sha():
    if str(CAMPAIGN) not in sys.path:
        sys.path.insert(0, str(CAMPAIGN))
    from training_hydraulics import make_periodic_supervised_case
    return object_digest({**{name: digest(ROOT / name) for name in
        ("SurrogateModelingData.py", "SurrogateModelingConfig.py", "PumpOperatingDefaults.py")},
        "periodic_projection_function_sha256": hashlib.sha256(inspect.getsource(make_periodic_supervised_case).encode("utf-8")).hexdigest(),
        "label_version": "full_annulus_periodic_mean_and_energy_covariance_v1"})


def case_cache_binding(record, n, importer_sha):
    return {"csv_sha256": record.get("_verified_csv_sha256") or digest(record["dataset_folder"] / "flow_field.csv"),
            "geometry_sha256": record["geometry_sha256"], "conditions_sha256": digest(record["dataset_folder"] / "operating_conditions.json"),
            "n": int(n), "importer_sha256": importer_sha}


def complete_case_cache(cache):
    info = cache / "case.json"
    if not info.is_file():
        return False
    try:
        metadata = read_json(info)
        return all((cache / f"{field}.npy").is_file() for field in metadata.get("cache_array_names", FIELDS))
    except (ValueError, OSError):
        return False


def resolve_resume_checkpoint(output, explicit=None):
    """Prefer a complete last checkpoint; a best checkpoint is a real fallback."""
    output = Path(output)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise MissingTrainingCheckpointError(f"Requested resume weights are unavailable: {path}. Completed-epoch metadata cannot replace model weights.")
        return str(path), "explicit"
    for name in ("last_checkpoint.pt", "best_checkpoint.pt"):
        path = output / name
        if path.is_file():
            return str(path), "auto_last" if name.startswith("last") else "auto_best_fallback"
    previous = read_json(output / "run_summary.json") if (output / "run_summary.json").is_file() else {}
    history = output / "history.jsonl"
    evidence = (int(previous.get("completed_epochs", 0)) > 0 or (output / "selection.json").exists()
                or (history.is_file() and history.stat().st_size > 0))
    if evidence:
        raise MissingTrainingCheckpointError(f"Completed training evidence exists in {output}, but last/best weights are unavailable. Preserve these diagnostics and start an explicitly versioned replacement run.")
    return None, "untrained"


def validate_resume_metadata(payload, run, params, split):
    metadata = payload.get("extra_metadata", {})
    for key in ("campaign_fingerprint", "phase", "seed", "split_seed", "grid_size"):
        if key in metadata and metadata[key] != run[key]:
            raise ValueError(f"Resume checkpoint differs at {key}")
    if metadata.get("campaign_fingerprint") != run["campaign_fingerprint"] or metadata.get("phase") != run["phase"]:
        raise ValueError("Resume checkpoint must match the campaign and training phase")
    for key, value in params.items():
        actual = payload.get("model_config", {}).get(key, payload.get("trainer_config", {}).get(key))
        if key == "field_loss_normalization" and actual is None:
            actual = "absolute"
        if actual is not None and clean(actual) != clean(value):
            raise ValueError(f"Resume configuration differs at {key}; use a new trial for changed objectives/architecture")
    old_split = payload.get("dataset_split")
    if old_split:
        identity = lambda doc: sorted((str(row.get("case_id")), str(row["split"]), str(row.get("geometry_sha256"))) for row in doc["records"])
        if identity(old_split) != identity(split):
            raise ValueError("Resume checkpoint geometry split membership changed")


def initialize_from_parent(trainer, parent_path, parent_sha256, run, params, split, checks, *, final=False, parent_identity=None):
    """Explicit objective migration: weights only, fresh Adam/RNG, epoch zero."""
    from SurrogateModeling import load_checkpoint_payload
    parent_path = Path(parent_path).resolve()
    if not parent_sha256 or digest(parent_path) != parent_sha256:
        raise ValueError("Warm-start checkpoint SHA256 differs from the explicitly pinned parent")
    if params.get("field_loss_normalization") != "p95_amplitude":
        raise ValueError("Warm-start objective migration requires explicit p95_amplitude normalization")
    payload = load_checkpoint_payload(parent_path, map_location="cpu")
    metadata = payload.get("extra_metadata", {})
    for key in ("campaign_fingerprint", "seed", "split_seed", "grid_size"):
        if metadata.get(key) != run[key]:
            raise ValueError(f"Warm-start parent differs at {key}")
    old_split = payload.get("dataset_split")
    if not old_split:
        raise ValueError("Warm-start parent must record its isolated geometry split")
    identity = lambda rows: sorted((str(row.get("case_id")), str(row.get("geometry_sha256"))) for row in rows)
    if final:
        old_pool = [row for row in old_split["records"] if row["split"] in {"train", "val"}]
        new_pool = [row for row in split["records"] if row["split"] == "train"]
        if len(old_pool) != 20 or len(new_pool) != 20 or identity(old_pool) != identity(new_pool):
            raise ValueError("Frozen parent and 20-case refit must share the same outer training pool")
    else:
        label = lambda rows: sorted((str(row.get("case_id")), str(row.get("geometry_sha256")), row["split"]) for row in rows)
        if label(old_split["records"]) != label(split["records"]):
            raise ValueError("Development warm-start requires the exact same fixed 16/4 geometry membership")
    runtime_keys = {"field_loss_normalization", "sample_cache_size", "batch_size", "micro_batch_size", "slice_batch_size",
                    "auto_cuda_batching", "cuda_memory_fraction", "use_activation_checkpointing"}
    for key, value in params.items():
        actual = payload.get("model_config", {}).get(key, payload.get("trainer_config", {}).get(key))
        if key not in runtime_keys and actual is not None and clean(actual) != clean(value):
            raise ValueError(f"Warm-start parent differs at {key}; architecture and physical/optimizer hyperparameters stay fixed")
    inherited = dict(parent_identity or {})
    audit_path = Path(inherited.get("input_audit_path") or parent_path.parent / "input_audit.json")
    if not audit_path.is_file():
        raise ValueError("Warm-start parent input audit is required to bind the original CFD labels")
    audit_sha = digest(audit_path)
    if inherited.get("input_audit_sha256") and inherited["input_audit_sha256"] != audit_sha:
        raise ValueError("Frozen parent's CFD input audit changed")
    audit = read_json(audit_path)
    expected = {row["case_id"]: row["csv_sha256"] for row in checks}
    if audit.get("campaign_fingerprint") != run["campaign_fingerprint"] or expected != {row["case_id"]: row["csv_sha256"] for row in audit["cases"]}:
        raise ValueError("Warm-start parent used different training-pool CFD field labels")
    completed = len(payload.get("history") or [])
    old_objective = payload.get("trainer_config", {}).get("field_loss_normalization", "absolute")
    info = {"checkpoint_path": str(parent_path), "checkpoint_sha256": parent_sha256,
            "parent_trial_id": inherited.get("parent_trial_id", metadata.get("trial_id", parent_path.parent.name)),
            "completed_epochs": completed, "input_audit_path": str(audit_path.resolve()), "input_audit_sha256": audit_sha,
            "parent_field_loss_normalization": old_objective, "new_field_loss_normalization": "p95_amplitude",
            "loading_scope": "model_and_IBM_weights_only; optimizer_reset; model_seed_RNG_reset; new_epoch_zero",
            "final_refit_initialization": "same_frozen_parent_weights_then_twenty_training_cases"}
    # Release this inspection mmap before the loader creates its short-lived
    # mapping; the loader then drops all source tensor references on Windows.
    del payload
    trainer.load_checkpoint(parent_path, load_optimizer=False)
    trainer.optimizer.state.clear()
    import numpy as np
    import torch
    random.seed(run["seed"]); np.random.seed(run["seed"]); torch.manual_seed(run["seed"])
    if trainer.device.type == "cuda":
        torch.cuda.manual_seed_all(run["seed"])
    return info


def reconcile_epoch_records(output, history):
    """Replay from the weight checkpoint, archiving any newer uncommitted rows."""
    output = Path(output)
    canonical = [{**row, "epoch": int(row.get("epoch", i + 1))} for i, row in enumerate(history)]
    if [row["epoch"] for row in canonical] != list(range(1, len(canonical) + 1)):
        raise ValueError("Resume checkpoint history must contain contiguous complete epochs")
    serialized = "".join(json.dumps(clean(row), ensure_ascii=False, allow_nan=False) + "\n" for row in canonical)
    for name in ("history.jsonl", "metrics.jsonl"):
        path = output / name
        old = path.read_text(encoding="utf-8") if path.is_file() else ""
        if old == serialized:
            continue
        if old:
            archive = output / f"{path.stem}.before_resume_{time.time_ns()}.jsonl"
            atomic_write(archive, lambda temporary: Path(temporary).write_text(old, encoding="utf-8"))
        atomic_write(path, lambda temporary: Path(temporary).write_text(serialized, encoding="utf-8"))
    return canonical


def memory_admission_plan(records, n, params, has_validation, cache_root=None):
    cache_root = Path(cache_root or CAMPAIGN / "training/cache")
    importer_sha = preprocessing_importer_sha()
    cold = [r["case_id"] for r in records if not complete_case_cache(cache_root / object_digest(case_cache_binding(r, n, importer_sha)))]
    resident = max(1, int(params.get("sample_cache_size", 2))) * (1 + bool(has_validation))
    estimated = n ** 3 * 4 * (32 * resident + 6 * len(records))
    reserve = (1536 if cold else 256) * 1024**2
    return {"estimated_dataset_cpu_bytes": estimated, "minimum_available_ram_before_interpolation_bytes": estimated + reserve,
            "preprocessing_cache_cold_case_ids": cold, "preprocessing_cache_all_warm": not cold,
            "cache_strategy": "float32_memory_maps_bounded_tensor_cache; interpolation reserve only for actual cold cases"}


def load_cases(records, n, cache_root=None, allow_final_test=False, output=None):
    """Preprocess one CSV at a time, then memory-map immutable float32 fields.

    Geometry, conditions and importer source hashes invalidate every affected
    cache. Only members supplied by the caller are read, preserving test seal.
    """
    import numpy as np
    if str(CAMPAIGN) not in sys.path:
        sys.path.insert(0, str(CAMPAIGN))
    from training_hydraulics import make_periodic_supervised_case
    cache_root = Path(cache_root or CAMPAIGN / "training" / "cache")
    importer_sha = preprocessing_importer_sha()
    cases = []
    for r in records:
        if output is not None and any(p.is_file() for p in stop_paths(Path(output), CAMPAIGN / "manifest.json")):
            raise TrainingStopped("Stop observed between complete preprocessing cases; cached cases retained")
        if r["split"] != "train" and not allow_final_test:
            raise ValueError("Development preprocessing accepts training records only; final test loader requires explicit frozen evaluation flag")
        binding = case_cache_binding(r, n, importer_sha)
        key = object_digest(binding)
        cache = cache_root / key
        info_path = cache / "case.json"
        if complete_case_cache(cache):
            c = read_json(info_path)
        else:
            if os.environ.get('NURETH22_STORAGE_ROOT'):
                from training_storage import ensure_space
                if not ensure_space(root=CAMPAIGN,required_f_bytes=128*1024**2)['ready']:
                    raise OSError('Disk reserve reached before CFD preprocessing cache write')
            cache.mkdir(parents=True, exist_ok=True)
            c = make_periodic_supervised_case(r, n=n, allow_final_test=allow_final_test, interpolation_chunk_size=50000)
            array_names = [key for key, value in c.items() if isinstance(value, np.ndarray)]
            for field in array_names:
                array_path = cache / f"{field}.npy"
                array = np.asarray(c.pop(field), dtype=np.float32)
                def save_array(temporary):
                    with Path(temporary).open("wb") as f:
                        np.save(f, array, allow_pickle=False)
                atomic_write(array_path, save_array)
            write_json(cache / "binding.json", binding)
            c["cache_array_names"] = array_names
            write_json(info_path, c)
            gc.collect()
        # Copy-on-write maps remain file-backed and protect immutable cache files
        # while presenting writable NumPy storage to torch.as_tensor.
        c.update({field: np.load(cache / f"{field}.npy", mmap_mode="c", allow_pickle=False) for field in c.pop("cache_array_names", list(FIELDS))})
        c.update(preprocessing_cache_key=key, tensor_cache_directory=str(cache / "tensors"), wall_stress_model="sst_spalding")
        cases.append(c)
        if output is not None:
            write_json(Path(output)/'status.json',{'state':'running','phase_detail':f'CFD周期标签预处理 {len(cases)}/{len(records)}，最近 {r["case_id"]}',
                'preprocessing_cases_loaded':len(cases),'preprocessing_case_count':len(records),'resource_snapshot':resource_snapshot(),
                'test_used_for_selection':False})
        print(f"Loaded {r['case_id']} grid={n}^3 float32 memory-mapped cache={key[:12]}", flush=True)
    return cases


def attach_pressure_moment_supervision(cases, records):
    """Attach TR labels solely to the optimizer's differentiable surface loss."""
    import numpy as np
    from SurrogateModeling import BladeFlowDataset
    from training_hydraulics import pressure_moment_supervision
    for case, record in zip(cases, records):
        if record["split"] != "train":
            raise ValueError("Pressure-moment development supervision accepts TR records only")
        sample = BladeFlowDataset([case], input_mode="both", pressure_reference="absolute", sample_cache_size=1)[0]
        mask = sample["blade_mask"].numpy() > .5
        supervision = pressure_moment_supervision(record, case, mask)
        case["wall_pressure_moment_weights"] = np.asarray(supervision["weights_pa_to_nm"], dtype=np.float32)
        case["wall_pressure_moment_offset_nm"] = np.asarray(supervision["gauge_offset_torque_nm"], dtype=np.float32)
        case["wall_pressure_moment_target_nm"] = np.asarray(supervision["target_pressure_torque_nm"], dtype=np.float32)
        scale = max(float(np.sum(np.abs(case["wall_pressure_moment_target_nm"]))), .01)
        case["wall_pressure_moment_scale_nm"] = np.full_like(case["wall_pressure_moment_target_nm"], scale)
        case["pressure_moment_supervision_cache_key"] = supervision["cache_key"]
        print(f"Attached training-only native blade/hub pressure-moment labels: {record['case_id']}", flush=True)


def internal_split(records, seed, val_count):
    ids = sorted(r["case_id"] for r in records if r["split"] == "train")
    # Prefer the four deliberately interior training designs. This preserves
    # the 16 factorial vertices for fitting and keeps development interpolation.
    interior = []
    for r in records:
        v = r.get("design_vector", r.get("latent", r.get("generation_parameters", {}).get("latent")))
        if r["split"] == "train" and isinstance(v, list) and v and all(abs(float(x)) < 1 - 1e-8 for x in v):
            interior.append(r["case_id"])
    if len(interior) >= val_count:
        val = set(sorted(interior)[:val_count])
    else:
        random.Random(seed).shuffle(ids)
        val = set(ids[:val_count])
    return ([r for r in records if r["split"] == "train" and r["case_id"] not in val],
            [r for r in records if r["case_id"] in val])


def make_trainer(cases, val_cases, params, device):
    from SurrogateModeling import SurrogateModeling
    config = dict(input_mode="both", batch_size=1, lr=1e-3, operator_variant="hf_cfno", z_padding=8,
                  fourier_feature_bands=(1, 2, 4, 8), hf_use_local_highpass=True,
                  pressure_supervision_mode="value", pressure_reference_mode="none", pressure_data_reference="absolute",
                  physics_discretization="fvm_rhie_chow", rhie_chow_strength=.35, convection_interpolation="upwind2",
                  data_weight=1., physics_weight=.1, warmup_epochs=20, ramp_epochs=30,
                  learn_ibm_params=True, ibm_c_range=(.3, 3.), ibm_epsilon_range=(.001, .05),
                  use_kkt_projection=False, wall_boundary_mode="fluent_absolute_rotating_hub_static_shroud",
                  micro_batch_size=1, slice_batch_size=2, sample_cache_size=2,
                  auto_cuda_batching=True, cuda_memory_fraction=.75, use_activation_checkpointing=True,
                  gradient_clip_norm=1.)
    config["input_parameter_transform"] = "log_re"
    config["energy_flux_covariance_output"] = True
    config.update(params)
    return SurrogateModeling(cases, val_cases=val_cases, test_cases=[], device=device, **config)


def cfd_reports(cases, records, d):
    import numpy as np
    from SurrogateModeling import BladeFlowDataset
    from SurrogateHydraulics import compute_reports
    from training_hydraulics import load_boundary_geometry
    result = []
    audited_native = native_audit(records)
    source_sha = object_digest({"hydraulics": digest(ROOT / "SurrogateHydraulics.py"),
                                "torque": digest(ROOT / "FluentWallTorque.py"),
                                "adapter": digest(CAMPAIGN / "training_hydraulics.py")})
    for c, r, native_row in zip(cases, records, audited_native):
        folder = Path(r["dataset_folder"])
        binding = {"source_sha": source_sha, "case_preprocessing_cache_key": c.get("preprocessing_cache_key"), "n": c["n"], "d": d,
                   "geometry_sha256": r["geometry_sha256"], "wall_faces_sha256": digest(folder / "wall_faces.npz"),
                   "metadata_sha256": digest(folder / "operating_conditions.json"), "native_report_sha256": digest(folder / "fluent_performance.json"),
                   "wall_stress_model": c.get("wall_stress_model"), "split": r["split"]}
        cache = CAMPAIGN / "training" / "cache" / "hydraulic_truth" / (object_digest(binding) + ".json")
        if cache.is_file():
            row = read_json(cache)
            if row.get("cache_binding") != binding:
                raise ValueError("Hydraulic truth cache binding changed")
            result.append(row)
            continue
        sample = BladeFlowDataset([c], input_mode="both", pressure_reference="absolute", sample_cache_size=1)[0]
        mask = sample["blade_mask"].numpy() > .5
        fields = {k: np.asarray(c[k]) for k in FIELDS}
        if c.get("periodic_energy_flux_covariance_pa_m_s") is not None:
            fields["ENERGY_FLUX_COVARIANCE_Z"] = np.asarray(c["periodic_energy_flux_covariance_pa_m_s"])
        report, *_ = compute_reports(fields, c, mask, d,
                                     wall_faces=wall_geometry(r), boundary_faces=load_boundary_geometry(r, allow_final_test=r["split"] == "test"))
        row = {"case_id": r["case_id"], "report": clean(report), "native_audit": native_row, "cache_binding": binding}
        write_json(cache, row)
        result.append(row)
        del sample
    return result


def wall_geometry(record):
    """Read only wall geometry/constants; keep CFD pressure/shear labels sealed."""
    import numpy as np
    path=Path(record['dataset_folder'])/'wall_faces.npz'
    meta=read_json(Path(record['dataset_folder'])/'operating_conditions.json')
    if not path.is_file() or digest(path)!=meta.get('wall_faces_sha256') or meta.get('wall_torque_native_verified') is not True:
        raise ValueError(f"{record['case_id']}: verified rotating-wall geometry is required")
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k].copy() for k in ('centers_m','area_vectors_m2','zone_names','operating_pressure_pa')}


def scales_from_training(rows):
    import numpy as np
    scales = {}
    for key, setting in METRICS.items():
        values = []
        for row in rows:
            native = canonical_native(row.get("native_audit", {}).get("native_report"))
            value = native.get(key, row["report"].get(key))
            if value is not None:
                values.append(abs(value))
        scale = float(np.median(values)) if values else 0.
        scales[key] = {"reference_scale": max(scale, setting["floor"]), "relative_floor": max(setting["floor"], .01 * scale), **setting}
    return scales


def canonical_native(raw):
    if not raw:
        return {}
    aliases = {"total_head_m": "head_m", "hydraulic_efficiency": "eta_h", "driving_torque_n_m": "torque_drive_nm",
               "shaft_input_power_w": "p_shaft_w", "hydraulic_output_power_w": "p_hydraulic_w",
               "prescribed_flow_rate_m3_s": "qv_m3_s"}
    return {name: raw.get(key) for name, key in aliases.items()}


def native_blade_only(raw):
    """Same native H/Q with only native blade torque, a diagnostic proxy."""
    if not raw or "blade" not in raw.get("native_wall_moments", {}):
        return {}
    out = canonical_native(raw)
    drive = -float(raw["native_wall_moments"]["blade"]["total"])
    power = float(raw["omega_rad_s"]) * drive
    out.update(driving_torque_n_m=drive, shaft_input_power_w=power,
               hydraulic_efficiency=float(raw["p_hydraulic_w"]) / power if power > 1e-12 else None)
    return clean(out)


def relation_report(rows, reference_key, prediction_key, scales):
    result = {}
    for metric in METRICS:
        if not any(row.get(reference_key, {}).get(metric) is not None for row in rows):
            continue
        reference = [row.get(reference_key, {}).get(metric) for row in rows]
        predicted = [row.get(prediction_key, {}).get(metric) for row in rows]
        result[metric] = trend_statistics([float("nan") if v is None else v for v in reference],
                                          [float("nan") if v is None else v for v in predicted], scales[metric]["relative_floor"])
    return {"reference": reference_key, "prediction": prediction_key, "metrics": result}


def pair_comparisons(reference, predicted, scales):
    out = {}
    for metric in METRICS:
        y, p = reference.get(metric), predicted.get(metric)
        floor = scales[metric]["relative_floor"]
        finite = y is not None and p is not None
        err = p - y if finite else None
        out[metric] = {"reference": y, "predicted": p, "signed_error": err,
                       "absolute_error": abs(err) if finite else None,
                       "relative_error_percent": err / abs(y) * 100 if finite and abs(y) >= floor else None,
                       "near_zero_reference": bool(y is not None and abs(y) < floor)}
    return clean(out)


def trend_statistics(reference, predicted, floor):
    import numpy as np
    from scipy.stats import kendalltau, spearmanr
    ref, pred = np.asarray(reference, float), np.asarray(predicted, float)
    valid = np.isfinite(ref) & np.isfinite(pred)
    r, p = ref[valid], pred[valid]
    count = len(r)
    enough = count >= 2 and np.ptp(r) > 0 and np.ptp(p) > 0
    comparable = correct = ties = 0
    for i in range(count):
        for j in range(i + 1, count):
            rd, pd = r[i] - r[j], p[i] - p[j]
            if abs(rd) <= floor * .1:
                continue
            comparable += 1
            if abs(pd) <= floor * .1:
                correct += .5
                ties += 1
            elif rd * pd > 0:
                correct += 1
    absolute = np.abs(p - r)
    relative_valid = np.abs(r) >= floor
    return clean({"valid_case_count": count, "excluded_case_count": len(ref) - count,
                  "spearman": float(spearmanr(r, p).statistic) if enough else None,
                  "kendall_tau_b": float(kendalltau(r, p, variant="b").statistic) if enough else None,
                  "pairwise_accuracy": correct / comparable if comparable else None,
                  "pair_count": comparable, "prediction_tie_count": ties, "truth_tie_tolerance": floor * .1,
                  "mae": float(absolute.mean()) if count else None,
                  "rmse": float(np.sqrt(np.mean((p-r)**2))) if count else None,
                  "mape_percent": float(np.mean(absolute[relative_valid] / np.abs(r[relative_valid])) * 100) if relative_valid.any() else None,
                  "mape_case_count": int(relative_valid.sum()), "near_zero_case_count": int(count - relative_valid.sum()),
                  "stabilized_relative_mae_percent": float(np.mean(absolute / np.maximum(np.abs(r), floor)) * 100) if count else None})


def selection_key(report):
    """Hydraulic trend first; absolute/relative error breaks remaining ties."""
    # Native CFD design ranking is the engineering target. Shared-grid ranking
    # alone cannot establish the final hydraulic trend.
    engineering = report.get("comparison_relations", {}).get("native_to_model", {}).get("metrics", {})
    metrics = engineering if "total_head_m" in engineering else report["metrics"]
    def mean(keys, field, default=-1.):
        values = [metrics.get(k, {}).get(field) for k in keys]
        finite = [float(v) for v in values if v is not None and math.isfinite(v)]
        return sum(finite) / len(finite) if finite else default
    main = ["total_head_m", "hydraulic_efficiency"]
    all_keys = main
    # Penalize undefined efficiency/invalid flow before ranking the usable fields.
    valid = sum(metrics.get(k, {}).get("valid_case_count", 0) for k in main)
    valid_flow = sum(not row["prediction_quality_flags"] for row in report["cases"])
    near_pair = report["metrics"].get("feature_velocity_m_s", {}).get("pairwise_accuracy")
    return [valid_flow, valid, mean(["total_head_m"], "pairwise_accuracy"), mean(["total_head_m"], "spearman"),
            mean(["hydraulic_efficiency"], "pairwise_accuracy"), -1. if near_pair is None else near_pair,
            -mean(all_keys, "stabilized_relative_mae_percent", default=1e9)]


def evaluate(trainer, cases, records, truth, scales, d, scope):
    import numpy as np
    from SurrogateHydraulics import VERSION, compute_reports
    from training_hydraulics import load_boundary_geometry
    rows = []
    for c, r, truth_row in zip(cases, records, truth):
        t0 = time.perf_counter()
        bundle = trainer._predict_case_bundle(case=c)
        mask = bundle["sample"]["blade_mask"].numpy() > .5
        pred = {k: value.numpy().copy() for k, value in bundle["pred_phy"].items()}
        inference_seconds = time.perf_counter() - t0
        # Match the production deployment's exact solid-region velocity projection.
        radii = np.linspace(c["rh"], c["rs"], mask.shape[0])
        pred["UR"][mask] = 0.
        pred["UZ"][mask] = 0.
        pred["UT"][mask] = np.broadcast_to(c["omega"] * radii[:, None, None], mask.shape)[mask]
        report, *_ = compute_reports(pred, c, mask, d, wall_faces=wall_geometry(r),
                                     boundary_faces=load_boundary_geometry(r, allow_final_test=r["split"] == "test"))
        report = clean(report)
        comparisons = {}
        for k in METRICS:
            y, p = truth_row["report"].get(k), report.get(k)
            floor = scales[k]["relative_floor"]
            finite = y is not None and p is not None
            err = p - y if finite else None
            comparisons[k] = {"cfd": y, "predicted": p, "signed_error": err,
                              "absolute_error": abs(err) if finite else None,
                              "relative_error_percent": err / abs(y) * 100 if finite and abs(y) >= floor else None,
                              "near_zero_reference": bool(y is not None and abs(y) < floor),
                              "stabilized_absolute_relative_error_percent": abs(err) / max(abs(y), floor) * 100 if finite else None}
        field_errors = {}
        weights = np.broadcast_to(radii[:, None, None], mask.shape)[~mask]
        for k in FIELDS:
            y, p = np.asarray(c[k])[~mask], pred[k][~mask]
            mse = float(np.average((p-y)**2, weights=weights))
            norm = float(np.average(y**2, weights=weights))
            field_errors[k] = {"rmse": math.sqrt(mse), "relative_l2": math.sqrt(mse / norm) if norm > 1e-20 else None,
                               "pressure_contrast_relative_l2": math.sqrt(mse / float(np.average((y-np.average(y, weights=weights))**2, weights=weights))) if k == "P" and np.ptp(y) > 1e-10 else None}
        reference = c.get("_field_metric_reference")
        if reference is None:
            reference = field_reference_statistics({key: np.asarray(c[key]) for key in FIELDS}, c, mask)
            c["_field_metric_reference"] = reference
        p95_errors = evaluate_fields(pred, {key: np.asarray(c[key]) for key in FIELDS}, c, mask, reference=reference)
        for field in FIELDS:
            field_errors[field]["legacy_rmse"] = field_errors[field]["rmse"]
            field_errors[field].update(p95_errors["field_errors"][field])
        flags = [label for label, condition in (
            ("mass_imbalance_over_5pct", report.get("mass_imbalance_ratio", 1) > .05),
            ("outlet_flow_error_over_10pct", report.get("flow_mismatch_ratio", 1) > .1),
            ("efficiency_undefined_or_out_of_range", report.get("hydraulic_efficiency") is None or not 0 <= report["hydraulic_efficiency"] <= 1)) if condition]
        rows.append({"case_id": r["case_id"], "geometry_sha256": r["geometry_sha256"], "scope": scope,
                     "cfd": truth_row["report"], "predicted": report, "comparisons": comparisons,
                     "field_errors": field_errors, "prediction_quality_flags": flags,
                     "native": canonical_native(truth_row.get("native_audit", {}).get("native_report")),
                     "native_blade_only": native_blade_only(truth_row.get("native_audit", {}).get("native_report")),
                     "native_binding_status": truth_row.get("native_audit", {}).get("binding_status"),
                     "inference_with_case_encoding_seconds": inference_seconds})
        del bundle, pred
    summary = {k: trend_statistics([row["comparisons"][k]["cfd"] if row["comparisons"][k]["cfd"] is not None else float("nan") for row in rows],
                                  [row["comparisons"][k]["predicted"] if row["comparisons"][k]["predicted"] is not None else float("nan") for row in rows], scales[k]["relative_floor"]) for k in METRICS}
    result = {"scope": scope, "case_count": len(rows), "metric_definition_version": VERSION,
              "comparison_scope": "same_periodic_field_reconstruction_on_native_blade_and_rotating_hub_faces",
              "units": {k: v["unit"] for k, v in METRICS.items()}, "relative_error_scales_from_training_only": scales,
              "near_wall_distance_m": d, "metrics": summary, "cases": rows,
              "tie_interpretation": "Numerical ordering tolerance only; engineering tie/uncertainty requires solver and mesh evidence."}
    result.update(aggregate_case_field_errors(rows))
    result["comparison_relations"] = {
        "native_to_shared": relation_report(rows, "native", "cfd", scales),
        "shared_to_model": {"reference": "cfd", "prediction": "predicted", "metrics": summary},
        "native_to_model": relation_report(rows, "native", "predicted", scales),
    }
    for name in ("native_to_shared", "native_to_model"):
        result["comparison_relations"][name]["wall_integration"] = "Same blade+rotating hub face geometry, pressure/viscous moment sum and signed shaft power. Native uses saved Fluent wall forces; B/C reconstruct wall stress from their respective fields."
    result["engineering_primary_relation"] = "native_to_model"
    engineering=result['comparison_relations']['native_to_model']['metrics']
    complete=all(engineering.get(k,{}).get('valid_case_count')==len(rows) for k in ('total_head_m','hydraulic_efficiency'))
    trends_match=complete and all(engineering[k].get('pairwise_accuracy')==1. for k in ('total_head_m','hydraulic_efficiency'))
    result['engineering_validation_status']='trends_match' if trends_match and not any(r['prediction_quality_flags'] for r in rows) else 'needs_improvement'
    result['rotor_scope']={k:'blade_and_rotating_hub' for k in ('native','cfd','predicted')}
    result["flow_power_definition"] = "A uses native measured Qout; B/C use the prescribed operating-point Qset for hydraulic power. B/C field-integrated Q is an independent diagnostic."
    result["periodic_label_definition"] = "All annular sectors are phase-averaged into a periodic passage. The fifth learned energy-flux covariance channel restores the nonlinear energy transport of the sector ensemble."
    result["covariance_prediction_scope"] = "B uses its explicit averaged CFD covariance label; C uses only the network fifth-channel prediction."
    for row in rows:
        row["relation_comparisons"] = {name: pair_comparisons(row[rel["reference"]], row[rel["prediction"]], scales)
                                       for name, rel in result["comparison_relations"].items()}
    result["selection_key"] = selection_key(result)
    return clean(result)


def save_evaluation(path, report):
    path = Path(path)
    rows = []
    for case in report["cases"]:
        row = {"case_id": case["case_id"], "scope": report["scope"]}
        row["field_relative_l2_percent"] = case.get("field_relative_l2_percent")
        for field, errors in case.get("field_errors", {}).items():
            row.update({f"field.{field}.{key}": value for key, value in errors.items()})
        for metric, comparison in case["comparisons"].items():
            row.update({f"{metric}.{key}": value for key, value in comparison.items()})
        for metric, value in case.get("native", {}).items():
            row[f"native.{metric}"] = value
        for name, comparisons in case.get("relation_comparisons", {}).items():
            for metric, values in comparisons.items():
                row.update({f"{name}.{metric}.{key}": value for key, value in values.items()})
        rows.append(row)
    if rows:
        with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    # Publish JSON last; downstream orchestration uses it as a complete report.
    write_json(path, report)


def native_audit(records):
    """Keep full-annulus native reports as separate discretization references."""
    rows = []
    for r in records:
        folder = r["dataset_folder"]
        metadata = read_json(folder / "operating_conditions.json")
        native = None
        binding = "native_report_unavailable"
        report_path = folder / "fluent_performance.json"
        # SOP names its verified exporter native_fluent; legacy imports use
        # native_fluent_2020R2. Bind both without changing shared source code.
        if report_path.is_file() and metadata.get("source") in {"native_fluent", "native_fluent_2020R2"}:
            if not metadata.get("csv_sha256") or digest(folder / "flow_field.csv") != metadata["csv_sha256"]:
                raise ValueError(f"Native report CSV binding failed: {r['case_id']}")
            native = read_json(report_path)
            for key in ("rho_kg_m3", "mu_pa_s", "omega_rad_s", "qv_m3_s", "g_m_s2"):
                if key not in native or not math.isclose(float(native[key]), float(metadata[key]), rel_tol=1e-8, abs_tol=1e-11):
                    raise ValueError(f"Native report condition binding failed: {r['case_id']} {key}")
            binding = "verified_csv_sha256_and_recorded_conditions"
        rows.append({"case_id": r["case_id"], "native_report": native,
                     "binding_status": binding, "scope": "independent_full_annulus_native_fluent_audit"})
    return rows


def final_access_identity(args, output, fingerprint):
    lock = Path(args.manifest).resolve().parent / "final_test_access.json"
    identity = {"campaign_fingerprint": fingerprint, "checkpoint_sha256": digest(output / "last_checkpoint.pt"),
                "selection_sha256": digest(args.selection), "output": str(output)}
    existing = read_json(lock) if lock.is_file() else None
    if existing:
        for key, value in identity.items():
            if existing.get(key) != value:
                raise ValueError(f"Final evaluation retry changed frozen identity: {key}")
    paths = [output / name for name in ("final_test_report.json", "final_test_report.csv", "test_input_audit.json", "test_native_audit.json")]
    complete = bool(existing and existing.get("state") == "complete" and all(p.is_file() for p in paths))
    if complete:
        report = read_json(paths[0])
        complete = report.get("campaign_fingerprint") == fingerprint and report.get("checkpoint_sha256") == identity["checkpoint_sha256"]
        if existing.get("report_sha256") and digest(paths[0]) != existing["report_sha256"]:
            raise ValueError("Completed final report changed after publication")
    return lock, identity, existing, complete


def complete_final_evaluation(args, trainer, records, scales, d, n, fingerprint, output):
    """Retry only the identical frozen checkpoint, never reselect model/epoch."""
    lock, identity, existing, complete = final_access_identity(args, output, fingerprint)
    if complete:
        print("Final report already complete for the same frozen checkpoint and selection.", flush=True)
        return
    if existing is None:
        existing = {**identity, "state": "evaluation_started", "unix_time": time.time(), "attempts": 1}
        with lock.open("x", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
    else:
        existing.update(state="evaluation_started", attempts=int(existing.get("attempts", 1)) + 1, retry_unix_time=time.time())
        write_json(lock, existing)
    test_records = [r for r in records if r["split"] == "test"]
    test_checks = [data_check(r) for r in test_records]
    doc = read_json(args.manifest)
    check_locked_conditions(test_checks, doc.get("operating_point", {}))
    test_cases = load_cases(test_records, n, allow_final_test=True)
    truth_test = cfd_reports(test_cases, test_records, d)
    report = evaluate(trainer, test_cases, test_records, truth_test, scales, d, "final_interpolation_test")
    report.update(campaign_fingerprint=fingerprint, checkpoint_sha256=identity["checkpoint_sha256"],
                  selection_sha256=identity["selection_sha256"], outer_train_count=20, outer_test_count=5,
                  selected_without_test=True, evaluation_attempt=int(existing["attempts"]),
                  uncertainty_note="Five held-out geometries give ten pairs; retries use the identical frozen checkpoint and configuration.")
    # Audits precede the report publication and the access-complete marker.
    write_json(output / "test_input_audit.json", test_checks)
    write_json(output / "test_native_audit.json", native_audit(test_records))
    save_evaluation(output / "final_test_report.json", report)
    existing.update(state="complete", report=str(output / "final_test_report.json"),
                    report_sha256=digest(output / "final_test_report.json"), completed_unix_time=time.time())
    write_json(lock, existing)


def split_record(records, train, val):
    train_ids, val_ids = {r["case_id"] for r in train}, {r["case_id"] for r in val}
    return {"version": 1, "mode": "manual", "group_by": "blade", "outer_counts": {"train": 20, "test": 5},
            "counts": {"train": len(train), "val": len(val), "test": 5},
            "records": [{"case_id": r["case_id"], "folder": str(r["dataset_folder"]), "geometry_sha256": r["geometry_sha256"],
                         "split": "train" if r["case_id"] in train_ids else "val" if r["case_id"] in val_ids else "test"} for r in records]}


def run_train(args, final=False):
    import numpy as np
    import torch
    run_started = time.perf_counter()
    doc, records, fingerprint = load_manifest(args.manifest)
    proof = interpolation_audit(records)
    if proof["status"] != "verified":
        raise ValueError("All five test geometry-parameter vectors must be in the convex hull of the 20 trains.")
    output = Path(args.output).resolve()
    selected = read_json(args.selection) if final else None
    if selected and selected["campaign_fingerprint"] != fingerprint:
        raise ValueError("Frozen selection belongs to a different geometry/operating manifest.")
    sources = physical_source_binding()
    if selected and selected.get("physical_source_binding") != sources:
        raise ValueError("Frozen physical importer/postprocessor sources changed after model selection")
    if final:
        qualification_path = CAMPAIGN / "training" / "hydraulic_qualification.json"
        qualification = read_json(qualification_path) if qualification_path.is_file() else {}
        supervised_route = float(selected.get("trainer_parameters", {}).get("pressure_moment_loss_weight", 0.0)) > 0
        raw_grid_passed = qualification.get("raw_grid_passed", qualification.get("passed") if int(qualification.get("schema_version", 0)) <= 2 else False)
        qualified_route = qualification.get("supervision_qualified") is True if supervised_route else raw_grid_passed is True
        if qualification.get("final_evaluation_allowed") is not True or not qualification.get("full_training_coverage") or not qualified_route:
            raise ValueError("Final refit/test requires completed 20-TR hydraulic postprocessing qualification")
        if int(selected["grid_size"]) != int(qualification.get("recommended_grid") or -1):
            raise ValueError("Frozen model resolution differs from qualified hydraulic grid")
        if any(qualification.get("source_sha256", {}).get(name) != value for name, value in sources.items() if name != "FluentWallTorque.py"):
            raise ValueError("Hydraulic qualification source bindings differ from selected physical postprocessor")
    access_lock = Path(args.manifest).resolve().parent / "final_test_access.json"
    if final and access_lock.is_file():
        _, _, _, complete = final_access_identity(args, output, fingerprint)
        if complete:
            print("Final report already complete for the identical frozen checkpoint and selection.", flush=True)
            summary_path = output / "run_summary.json"
            summary = read_json(summary_path) if summary_path.is_file() else {}
            write_json(summary_path, {**summary, "state": "complete", "test_evaluation_complete": True})
            return
        if not args.resume_from:
            args.resume_from = str(output / "last_checkpoint.pt")
    previous_run = read_json(output / "run_summary.json") if (output / "run_summary.json").is_file() else {}
    args.resume_from, resume_reason = resolve_resume_checkpoint(output, args.resume_from)
    setup_names = {"environment.json", "trial_config.json", "specification.json", "console.log"}
    substantial = output.exists() and any(p.name not in setup_names for p in output.iterdir())
    history_path=output/'history.jsonl'
    untrained_reentry=(not (output/'last_checkpoint.pt').exists() and not (output/'best_checkpoint.pt').exists()
        and not (output/'selection.json').exists() and int(previous_run.get('completed_epochs',0))==0
        and not (history_path.exists() and history_path.stat().st_size))
    if substantial and not args.resume_from and not untrained_reentry:
        raise FileExistsError(f"Use a new run output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    override, options = ({}, dict(selected.get("training_options", {}))) if final else load_trial_config(args.config)
    params = selected["trainer_parameters"] if final else {**PROFILES[args.profile], "slice_batch_size": args.slice_batch_size, **override}
    epochs = int(selected["selected_epoch"] if final else args.epochs)
    n = int(selected["grid_size"] if final else args.grid_size)
    d = float(selected["near_wall_distance_m"] if final else args.near_wall_distance)
    seed = int(selected["seed"] if final else args.seed)
    split_seed = int(selected.get("split_seed", 42) if final else args.split_seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(max(1, args.cpu_threads))
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = options.get("precision", "fp32") == "tf32"
        torch.backends.cudnn.allow_tf32 = options.get("precision", "fp32") == "tf32"
    train_records, val_records = ([r for r in records if r["split"] == "train"], []) if final else internal_split(records, split_seed, args.val_count)
    write_json(output / "status.json", {"state": "running", "phase": "final_refit" if final else "development", "phase_detail": "checking_training_inputs",
                                        "seed": seed, "split_seed": split_seed, "test_used_for_selection": False,
                                        "train_case_ids": [r["case_id"] for r in train_records], "val_case_ids": [r["case_id"] for r in val_records],
                                        "resource_snapshot": resource_snapshot()})
    # Test CSVs and acceptance/metric labels remain unopened during development.
    checks = [data_check(r) for r in train_records + val_records]
    check_locked_conditions(checks, doc.get("operating_point", {}))
    checked_sha = {check["case_id"]: check["csv_sha256"] for check in checks}
    for record in train_records + val_records:
        record["_verified_csv_sha256"] = checked_sha[record["case_id"]]
    env = environment()
    write_json(output / "environment.json", env)
    if args.device == "cuda" and not env["gpu"]:
        raise RuntimeError("CUDA was requested; use the verified Torch/CUDA Python or explicitly select --device cpu.")
    # Only 2 train + 2 validation tensor samples are resident; raw fields use
    # float32 memory maps. Reserve separately for one CSV/Delaunay interpolation.
    env.update(memory_admission_plan(train_records + val_records, n, params, bool(val_records)))
    write_json(output / "environment.json", env)
    available = env["ram"].get("available_bytes")
    if available is not None and available < env["minimum_available_ram_before_interpolation_bytes"]:
        raise MemoryError(f"Available RAM {available/1024**3:.2f} GiB; sample cache plus interpolation reserve {env['minimum_available_ram_before_interpolation_bytes']/1024**3:.2f} GiB.")
    train_cases = load_cases(train_records, n, output=output)
    val_cases = load_cases(val_records, n, output=output)
    if float(params.get("pressure_moment_loss_weight", 0.0)) > 0:
        attach_pressure_moment_supervision(train_cases, train_records)
        attach_pressure_moment_supervision(val_cases, val_records)
    if not final:
        from training_hydraulics import qualification_from_cached_cases
        write_json(output / "status.json", {"state": "running", "phase_detail": "training_pool_hydraulic_qualification", "test_used_for_selection": False,
                                            "resource_snapshot": resource_snapshot()})
        qualification = qualification_from_cached_cases(train_cases + val_cases, train_records + val_records)
        write_json(output / "hydraulic_qualification_reference.json", {"path": str(CAMPAIGN / "training/hydraulic_qualification.json"),
                "qualification_identity": qualification.get("qualification_identity"), "passed": qualification.get("passed"),
                "final_evaluation_allowed": qualification.get("final_evaluation_allowed"), "test_accessed": False})
    truth_train = cfd_reports(train_cases, train_records, d)
    truth_val = cfd_reports(val_cases, val_records, d)
    scales = scales_from_training(truth_train)
    trainer = make_trainer(train_cases, val_cases, params, args.device)
    split = split_record(records, train_records, val_records)
    trainer.dataset_split = split
    write_json(output / "dataset_split.json", split)
    if args.resume_from:
        previous = read_json(output / "input_audit.json")
        old_hashes = {r["case_id"]: r["csv_sha256"] for r in previous["cases"]}
        if previous["campaign_fingerprint"] != fingerprint or old_hashes != {r["case_id"]: r["csv_sha256"] for r in checks}:
            raise ValueError("Resume requires unchanged geometry membership and CFD CSV hashes.")
    write_json(output / "input_audit.json", {"campaign_fingerprint": fingerprint, "cases": checks, "interpolation": proof})
    write_json(output / "native_audit.json", native_audit(train_records + val_records))
    parameter_count = sum(p.numel() * (2 if p.is_complex() else 1) for p in trainer.model.parameters())
    run = {"campaign_fingerprint": fingerprint, "state": "running", "phase": "final_refit" if final else "development", "profile": selected.get("profile") if final else args.profile,
           "grid_size": n, "seed": seed, "split_seed": split_seed, "planned_epochs": epochs, "completed_epochs": 0,
           "trainer_parameters": params, "real_parameter_equivalent": parameter_count,
           "training_options": options, "trial_id": output.name,
           "training_input_sha256": {check["case_id"]: check["csv_sha256"] for check in checks},
           "resume_checkpoint": args.resume_from, "resume_reason": resume_reason,
           "physical_source_binding": sources,
           "field_metric_version": FIELD_METRIC_VERSION, "field_metric_definition": FIELD_METRIC_DEFINITION,
           "pressure_moment_training_relation": "native blade/hub pressure moments supervise the model pressure field through the same geometry-only linear surface functional" if float(params.get("pressure_moment_loss_weight", 0.)) > 0 else "field-supervision baseline",
           "near_wall_distance_m": d, "test_used_for_selection": False, "selection_priority": "valid_flow_then_native_head_rank_then_efficiency_proxy_then_nearwall_then_error",
           "preprocessing_seconds_this_invocation": time.perf_counter() - run_started,
           "wall_seconds_scope": "training_epoch_loop_plus_internal_validation_and_periodic_checkpointing"}
    history, best_key, best_epoch = [], None, None
    warm_parent = selected.get("warm_start_parent") if final else (
        {"checkpoint_path": args.warm_start_from, "checkpoint_sha256": args.warm_start_sha256} if args.warm_start_from else None)
    if warm_parent and not args.resume_from:
        run["warm_start_parent"] = initialize_from_parent(trainer, warm_parent["checkpoint_path"], warm_parent["checkpoint_sha256"],
            run, params, split, checks, final=final, parent_identity=warm_parent)
    if args.resume_from:
        payload = trainer.load_checkpoint(args.resume_from, load_optimizer=True)
        validate_resume_metadata(payload, run, params, split)
        parent = payload.get("extra_metadata", {}).get("warm_start_parent")
        if parent:
            if warm_parent and parent["checkpoint_sha256"] != warm_parent["checkpoint_sha256"]:
                raise ValueError("Resume parent identity differs from the existing trial")
            run["warm_start_parent"] = parent
        history = reconcile_epoch_records(output, list(payload.get("history") or []))
        if (output / "selection.json").is_file():
            previous = read_json(output / "selection.json")
            if int(previous["selected_epoch"]) <= len(history):
                best_key, best_epoch = tuple(previous["selection_key"]), int(previous["selected_epoch"])
            else:
                write_json(output / f"selection.beyond_resume_epoch_{int(previous['selected_epoch'])}.json", previous)
        if len(history) > epochs:
            raise ValueError("Checkpoint exceeds the frozen epoch budget.")
        if final and access_lock.is_file() and len(history) != epochs:
            raise ValueError("A final evaluation retry requires the already completed frozen epoch budget.")
        if len(history) == epochs and not final:
            run.update(completed_epochs=epochs, state="complete", wall_seconds=previous_run.get("wall_seconds"))
            write_json(output / "run_summary.json", run)
            print("Development checkpoint already completed its epoch budget.", flush=True)
            return
    t0 = time.perf_counter()
    elapsed_previous = float(previous_run.get("wall_seconds", 0)) if args.resume_from else 0.
    run.update(completed_epochs=len(history), wall_seconds=elapsed_previous)
    write_json(output / "run_summary.json", run)
    write_json(output / "status.json", run)
    def publish_status(**extra):
        run.update(**extra)
        write_json(output / "run_summary.json", run)
        write_json(output / "status.json", {**run, "resource_snapshot": resource_snapshot(), "updated_unix_time": time.time()})
    def stopping():
        return any(p.is_file() for p in stop_paths(output, args.manifest))
    if stopping():
        publish_status(state="stopped_at_checkpoint")
        return
    if not args.resume_from:
        trainer.save_checkpoint(output / "last_checkpoint.pt", history=history, extra_metadata=run)
    base_lr = float(params.get("lr", 1e-3))
    lr_floor = float(options.get("min_lr", 1e-6))
    lr_horizon = max(1, int(options.get("lr_decay_epochs", 2000)))
    scheduler = None
    if options.get("lr_schedule") == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizer, mode="min", factor=float(options.get("lr_decay_factor", .5)),
                                                             patience=int(options.get("lr_patience", 25)), min_lr=lr_floor)
        if args.resume_from and payload.get("extra_metadata", {}).get("scheduler_state"):
            scheduler.load_state_dict(payload["extra_metadata"]["scheduler_state"])
    patience = int(options.get("early_stopping_patience", 0))
    min_epochs = int(options.get("min_epochs", 0))
    last_improved_epoch = int(best_epoch or len(history))
    early_stopped = False
    last_native_eval_epoch = max((int(row.get("epoch", 0)) for row in history if row.get("head_mape_percent") is not None), default=None)
    for epoch in range(len(history), epochs):
        if stopping():
            trainer.save_checkpoint(output / "last_checkpoint.pt", history=history, extra_metadata={**run, "scheduler_state": scheduler.state_dict() if scheduler else None})
            publish_status(state="stopped_at_checkpoint")
            return
        tick = time.perf_counter()
        if options.get("lr_schedule") == "cosine":
            # The fixed horizon is independent of successive-halving budgets,
            # keeping epochs 1..100 identical when a trial is promoted to 400.
            lr = lr_floor + .5 * (base_lr - lr_floor) * (1 + math.cos(math.pi * min(epoch, lr_horizon) / lr_horizon))
            for group in trainer.optimizer.param_groups:
                group["lr"] = lr
        publish_status(active_epoch=epoch + 1, phase_detail="training_epoch", learning_rate=trainer.optimizer.param_groups[0]["lr"])
        train_log = trainer.run_epoch(trainer.train_loader, epoch, True)
        val_log = trainer.run_epoch(trainer.val_loader, epoch, False) if val_cases else {}
        row = {"epoch": epoch + 1, **{f"train_{k}": v for k, v in train_log.items()}, **{f"val_{k}": v for k, v in val_log.items()},
               "train_loss": train_log["loss_total"], "validation_loss": val_log.get("loss_total"),
               "train_field_relative_l2_percent": field_metric(train_log), "field_relative_l2_percent": field_metric(val_log),
               "head_mape_percent": None, "efficiency_mape_percent": None,
               "head_pairwise_accuracy": None, "efficiency_pairwise_accuracy": None,
               "learning_rate": trainer.optimizer.param_groups[0]["lr"], "resource_snapshot": resource_snapshot(),
               "last_native_eval_epoch": last_native_eval_epoch, "seconds": time.perf_counter() - tick}
        row["field_metric_version"] = FIELD_METRIC_VERSION
        row["legacy_field_relative_l2_percent"] = field_metric({key.removeprefix("legacy_"): value for key, value in val_log.items() if key.startswith("legacy_")})
        row["train_legacy_field_relative_l2_percent"] = field_metric({key.removeprefix("legacy_"): value for key, value in train_log.items() if key.startswith("legacy_")})
        row["softphi_field_relative_l2_percent"] = field_metric({key.removeprefix("softphi_"): value for key, value in val_log.items() if key.startswith("softphi_")})
        row["train_softphi_field_relative_l2_percent"] = field_metric({key.removeprefix("softphi_"): value for key, value in train_log.items() if key.startswith("softphi_")})
        if any(not math.isfinite(float(v)) for log in (train_log, val_log) for key, v in log.items()
               if key.startswith("loss_") or key.startswith("field_")):
            raise FloatingPointError(f"Non-finite epoch metrics at epoch {epoch + 1}; previous complete checkpoint retained")
        assess = val_cases and ((epoch + 1) % args.eval_interval == 0 or epoch + 1 == epochs)
        if assess:
            publish_status(phase_detail="internal_native_hydraulic_validation")
            report = evaluate(trainer, val_cases, val_records, truth_val, scales, d, "internal_validation")
            report.update(epoch=epoch + 1, epoch_softphi_field_relative_l2_percent=row.get("softphi_field_relative_l2_percent"))
            row["field_relative_l2_percent"] = report["field_relative_l2_percent"]
            row["field_metric_version"] = report["field_metric_version"]
            row.update(hydraulic_metric_scalars(report), last_native_eval_epoch=epoch + 1)
            last_native_eval_epoch = epoch + 1
            save_evaluation(output / f"validation_epoch_{epoch+1:05d}.json", report)
            key = tuple(report["selection_key"])
            if best_key is None or key > best_key:
                best_key, best_epoch = key, epoch + 1
                last_improved_epoch = epoch + 1
                selection = {**run, "completed_epochs": epoch + 1, "selected_epoch": best_epoch, "selection_key": list(best_key), "internal_validation_case_ids": [r["case_id"] for r in val_records],
                             "development_run": str(output), "selection_scope": "20_train_geometry_pool_only", "scales": scales}
                trainer.save_checkpoint(output / "best_checkpoint.pt", history=[*history, row], extra_metadata={**selection, "completed_epochs": epoch + 1})
                write_json(output / "selection.json", selection)
                save_evaluation(output / "best_validation.json", report)
            if patience > 0 and epoch + 1 >= min_epochs and epoch + 1 - last_improved_epoch >= patience:
                early_stopped = True
        if scheduler and val_log:
            scheduler.step(val_log["loss_total"])
        row["seconds"] = time.perf_counter() - tick
        history.append(row)
        append_jsonl(output / "history.jsonl", row)
        append_jsonl(output / "metrics.jsonl", row)
        if (epoch + 1) % args.checkpoint_interval == 0 or epoch + 1 == epochs:
            trainer.save_checkpoint(output / "last_checkpoint.pt", history=history, extra_metadata={**run, "completed_epochs": epoch + 1, "scheduler_state": scheduler.state_dict() if scheduler else None})
        run.update(completed_epochs=epoch + 1, wall_seconds=elapsed_previous + time.perf_counter() - t0, best_epoch=best_epoch)
        publish_status(phase_detail="epoch_complete", latest_metrics=row)
        print(f"epoch={epoch+1}/{epochs} loss={train_log['loss_total']:.6g} seconds={row['seconds']:.2f} best={best_epoch}", flush=True)
        if stopping():
            trainer.save_checkpoint(output / "last_checkpoint.pt", history=history, extra_metadata={**run, "scheduler_state": scheduler.state_dict() if scheduler else None})
            publish_status(state="stopped_at_checkpoint")
            print("Campaign stop.flag observed; saved a complete epoch checkpoint.", flush=True)
            return
        if early_stopped:
            trainer.save_checkpoint(output / "last_checkpoint.pt", history=history, extra_metadata={**run, "scheduler_state": scheduler.state_dict() if scheduler else None})
            break
    if options.get("training_fit_diagnostic", final):
        save_evaluation(output / "train_fit_diagnostic.json", evaluate(trainer, train_cases, train_records, truth_train, scales, d, "training_fit_only"))
    if final:
        if stopping():
            publish_status(state="stopped_at_checkpoint")
            return
        run["state"] = "final_evaluation_pending"
        write_json(output / "run_summary.json", run)
        complete_final_evaluation(args, trainer, records, scales, d, n, fingerprint, output)
        run["test_evaluation_complete"] = True
    run["state"] = "early_stopped" if early_stopped else "complete"
    run["invocation_total_seconds"] = time.perf_counter() - run_started
    publish_status(phase_detail="finished")
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Inspect geometry membership/interpolation and environment without loading CFD labels")
    plan.add_argument("--manifest", default=str(CAMPAIGN / "manifest.json"))
    plan.add_argument("--output")
    for name in ("develop", "final"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", default=str(CAMPAIGN / "manifest.json"))
        p.add_argument("--output", required=True)
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--cpu-threads", type=int, default=4)
        p.add_argument("--checkpoint-interval", type=int, default=25)
        p.add_argument("--eval-interval", type=int, default=25)
        p.add_argument("--resume-from", help="Resume a matching last_checkpoint.pt in the same output directory")
        if name == "develop":
            p.add_argument("--profile", choices=PROFILES, default="baseline")
            p.add_argument("--epochs", type=int, default=500)
            p.add_argument("--grid-size", type=int, default=64)
            p.add_argument("--slice-batch-size", type=int, default=4)
            p.add_argument("--val-count", type=int, default=4)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--split-seed", type=int, default=42, help="Fixed geometry split seed; independent of model seed search")
            p.add_argument("--config", help="JSON whitelist of trainer_parameters and training controls")
            p.add_argument("--warm-start-from", help="Pinned compatible parent weights for a new P95-objective trial; optimizer and epoch counter reset")
            p.add_argument("--warm-start-sha256", help="Required SHA256 identity of --warm-start-from")
            p.add_argument("--near-wall-distance", type=float, default=.003)
        else:
            p.add_argument("--selection", required=True, help="Frozen development selection.json; final epoch/config are read from this file")
    select = sub.add_parser("select", help="Freeze the best development run using internal validation only")
    select.add_argument("--runs", nargs="+", required=True)
    select.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        doc, records, fingerprint = load_manifest(args.manifest)
        report = {"campaign_fingerprint": fingerprint, "outer_counts": {"train": 20, "test": 5}, "environment": environment(),
                  "interpolation": interpolation_audit(records), "construction_proof": doc.get("interpolation_proof"),
                  "profiles": PROFILES, "cfds_loaded": False, "test_labels_opened": False,
                  "cases": [{k: str(r[k]) for k in ("case_id", "split", "geometry_sha256", "dataset_folder")} for r in records]}
        if args.output:
            write_json(args.output, report)
        print(json.dumps(clean(report), ensure_ascii=False, indent=2))
    elif args.command == "select":
        candidates = [read_json(Path(p) / "selection.json") for p in args.runs]
        if len({c["campaign_fingerprint"] for c in candidates}) != 1 or len({tuple(c["internal_validation_case_ids"]) for c in candidates}) != 1:
            raise ValueError("Candidates must share the same campaign and internal validation geometries.")
        if Path(args.output).exists():
            raise FileExistsError("Frozen selection already exists; use a new campaign/version for a revised protocol.")
        chosen = max(candidates, key=lambda c: tuple(c["selection_key"]))
        write_json(args.output, {**chosen, "compared_development_runs": args.runs, "frozen_unix_time": time.time()})
        print(json.dumps(clean(chosen), ensure_ascii=False, indent=2))
    else:
        if args.checkpoint_interval < 1 or args.eval_interval < 1:
            parser.error("Intervals must be positive")
        if args.command == "develop" and (args.epochs < 1 or not 2 <= args.val_count <= 10 or args.grid_size < 16):
            parser.error("Use epochs>=1, 2<=val-count<=10, grid-size>=16")
        if args.command == "develop" and bool(args.warm_start_from) != bool(args.warm_start_sha256):
            parser.error("Warm start requires both --warm-start-from and --warm-start-sha256")
        try:
            run_train(args, final=args.command == "final")
        except BaseException as error:
            output = Path(args.output).resolve()
            summary = read_json(output / "run_summary.json") if (output / "run_summary.json").is_file() else {}
            state = "stopped_at_checkpoint" if isinstance(error, TrainingStopped) else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            fault = {**summary, "state": state, "error_type": type(error).__name__, "error": str(error),
                     "traceback": traceback.format_exc(), "failed_unix_time": time.time(),
                     "checkpoint_semantics": "last_checkpoint.pt contains only complete epochs; partial failing epoch is discarded"}
            write_json(output / "run_summary.json", fault)
            write_json(output / "status.json", fault)
            if isinstance(error, TrainingStopped):
                print(str(error), flush=True)
                return
            raise


if __name__ == "__main__":
    main()
