"""Shared, cached physical-amplitude normalization for four CFD/model fields.

The reference is immutable geometry and known operating scales.  Quantiles are
computed once from target labels on CPU; training only evaluates weighted sums.
"""
from __future__ import annotations

from typing import Mapping
import numpy as np

FIELD_ORDER = ("UR", "UT", "UZ", "P")
VERSION = "hard_fluid_cylindrical_p95_four_field_v2"
DEFINITION = ("Equal case mean of the equal four-field mean of 100 * physical weighted RMSE / "
              "max(volume-weighted P95 reference amplitude, fixed physical floor). UR/UT/UZ amplitudes use absolute target values; "
              "P amplitude uses target pressure minus its volume-weighted mean, while the numerator retains absolute pressure error. "
              "Immutable hard fluid mask; cylindrical r times trapezoidal node weights; periodic seam endpoints count once. "
              "Floors: 0.001 * known blade-tip speed for velocity and 0.001 * known P0 for pressure. "
              "P95 uses the weighted inverted cumulative distribution; reference statistics are detached target-only constants.")


def _trapezoid(length):
    weights = np.ones(int(length), dtype=np.float64)
    if length > 1:
        weights[[0, -1]] = .5
    return weights


def volume_weights(case, blade_mask):
    mask = np.asarray(blade_mask, dtype=bool)
    if mask.ndim != 3 or min(mask.shape) < 2:
        raise ValueError("Four-field metrics require a 3-D hard mask with at least two nodes per axis")
    radii = np.linspace(float(case["rh"]), float(case["rs"]), mask.shape[0])
    if np.any(radii <= 0):
        raise ValueError("Physical cylindrical radii must be positive")
    weights = (radii[:, None, None] * _trapezoid(mask.shape[0])[:, None, None]
               * _trapezoid(mask.shape[1])[None, :, None] * _trapezoid(mask.shape[2])[None, None, :])
    weights = np.broadcast_to(weights, mask.shape).copy()
    weights[mask] = 0.
    if not np.any(weights > 0):
        raise ValueError("The immutable geometry has no fluid nodes")
    return weights


def weighted_p95(values, weights):
    values, weights = np.asarray(values, dtype=np.float64).ravel(), np.asarray(weights, dtype=np.float64).ravel()
    if values.shape != weights.shape or np.any(weights < 0):
        raise ValueError("Quantile values and nonnegative weights must share a shape")
    active = weights > 0
    values, weights = values[active], weights[active]
    if not len(values) or not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise ValueError("P95 needs finite values and positive total volume weight")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    index = min(int(np.searchsorted(cumulative, .95 * cumulative[-1], side="left")), len(values) - 1)
    return float(values[order[index]])


def _pressure_scale(case, supplied):
    if supplied is not None:
        value = float(supplied)
    elif "P0" in case:
        value = float(case["P0"])
    else:
        from SurrogateModelingConfig import FlowCaseConfig
        value = float(FlowCaseConfig.from_mapping(case).P0)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Known pressure scale P0 must be finite and positive")
    return value


def reference_statistics(target_fields: Mapping, case, blade_mask, *, pressure_scale_pa=None):
    weights = volume_weights(case, blade_mask)
    active, total = weights > 0, float(weights.sum())
    tip_speed = abs(float(case["omega"])) * float(case["rs"])
    if not np.isfinite(tip_speed):
        raise ValueError("Known blade-tip speed must be finite")
    p0 = _pressure_scale(case, pressure_scale_pa)
    floors = np.array([max(1e-12, tip_speed * .001)] * 3 + [p0 * .001], dtype=np.float64)
    raw, pressure_mean = [], None
    for field in FIELD_ORDER:
        target = np.asarray(target_fields[field], dtype=np.float64)
        if target.shape != weights.shape or not np.isfinite(target[active]).all():
            raise ValueError(f"{field} target is incomplete/non-finite in the immutable fluid region")
        values = target[active]
        if field == "P":
            pressure_mean = float(np.dot(values, weights[active]) / total)
            values = values - pressure_mean
        raw.append(weighted_p95(np.abs(values), weights[active]))
    raw = np.asarray(raw, dtype=np.float64)
    return {"weights": weights, "weight_sum": total, "amplitude": np.maximum(raw, floors),
            "raw_amplitude": raw, "floors": floors, "pressure_reference_mean_pa": pressure_mean,
            "version": VERSION, "definition": DEFINITION}


def evaluate_fields(pred_fields: Mapping, target_fields: Mapping, case, blade_mask, *, pressure_scale_pa=None, reference=None):
    stats = reference if reference is not None else reference_statistics(target_fields, case, blade_mask, pressure_scale_pa=pressure_scale_pa)
    weights = np.asarray(stats["weights"], dtype=np.float64)
    active = weights > 0
    errors, percentages = {}, []
    for index, field in enumerate(FIELD_ORDER):
        pred, target = np.asarray(pred_fields[field], dtype=np.float64), np.asarray(target_fields[field], dtype=np.float64)
        if pred.shape != weights.shape or target.shape != weights.shape or not np.isfinite(pred[active]).all():
            raise ValueError(f"{field} prediction is incomplete/non-finite in the immutable fluid region")
        rmse = float(np.sqrt(np.dot((pred[active] - target[active]) ** 2, weights[active]) / stats["weight_sum"]))
        percentage = 100. * rmse / float(stats["amplitude"][index])
        errors[field] = {"rmse": rmse, "p95_amplitude_magnitude": float(stats["amplitude"][index]),
                         "raw_p95_amplitude_magnitude": float(stats["raw_amplitude"][index]),
                         "reference_floor": float(stats["floors"][index]),
                         "reference_floor_active": bool(stats["raw_amplitude"][index] < stats["floors"][index]),
                         "p95_normalized_l2_percent": percentage}
        percentages.append(percentage)
    return {"field_errors": errors, "field_relative_l2_percent": float(np.mean(percentages)),
            "field_metric_version": VERSION, "field_metric_definition": DEFINITION}


def torch_p95_squared_errors(pred, batch):
    """Return [case, field] normalized squared errors; no sort or target gradient."""
    import torch
    predicted = torch.stack([pred[key] for key in FIELD_ORDER], dim=1)
    scales = batch["metric_field_scales"].detach()[:, :, None, None, None]
    weights = batch["metric_volume_weights"].detach()[:, None]
    difference = torch.where(weights > 0, (predicted - batch["y"][:, :len(FIELD_ORDER)]) * scales, torch.zeros_like(predicted))
    sums = weights.sum(dim=(-3, -2, -1)).clamp_min(1e-30)
    mean_squared = (weights * difference.square()).sum(dim=(-3, -2, -1)) / sums
    amplitude = batch["metric_p95_amplitude"].detach().clamp_min(1e-30)
    return mean_squared / amplitude.square()
