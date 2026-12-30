"""Shared new-run defaults; recorded CFD conditions take precedence on import."""
import json
import math
from pathlib import Path

RATED_QV_M3_S = 0.00616069352112676
RATED_DATASET_NAMES = (
    "CQ_20260514_115826_SIMULATION_210rpm_RATED_20260912",
    "CQ_20260519_160122_S01_210rpm_RATED_20260912",
    "CQ_20260711_155234_S02_210rpm_RATED_20260912",
)


def recorded_case_physics(folder, fallback):
    """Keep actual measured conditions separate from the shared rated target."""
    path = Path(folder) / "operating_conditions.json"
    result = dict(fallback)
    if not path.is_file():
        return result
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    keys = {"qv": "qv_m3_s", "mu": "mu_pa_s", "rho": "rho_kg_m3",
            "omega": "omega_rad_s", "g": "g_m_s2"}
    for name, source in keys.items():
        if source not in metadata:
            continue
        value = float(metadata[source])
        if not math.isfinite(value) or (name != "omega" and value <= 0):
            raise ValueError(f"Invalid recorded {source} in {path}: {value}")
        result[name] = value
    return result
