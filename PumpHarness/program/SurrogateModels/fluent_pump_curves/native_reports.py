"""Parse Fluent's own integral tables without replacing solver calculations."""
from __future__ import annotations

import math
import re

NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def surface_values(text: str, title: str) -> dict[str, float]:
    matches = list(re.finditer(r"^\s*" + re.escape(title) + r"\s+\([^\n]+\)\s*$", text, re.M))
    if not matches:
        raise ValueError(f"Fluent table not found: {title}")
    tail = text[matches[-1].end():]
    result = {}
    for name in ("inlet", "outlet"):
        m = re.search(r"^\s*" + name + r"\s+(" + NUMBER + r")\s*$", tail, re.M)
        if m is None:
            raise ValueError(f"Missing {name} in {title}")
        result[name] = float(m.group(1))
    return result


def moment_values(text: str) -> dict[str, dict[str, float]]:
    titles = list(re.finditer(r"Moments - Moment Center \([^\n]+\) Moment Axis \(0 0 1\)", text))
    if not titles:
        raise ValueError("Native z-axis wall-moment report is missing")
    tail = text[titles[-1].end():]
    result = {}
    pattern = r"^\s*(\S+)\s+" + r"\s+".join(["(" + NUMBER + ")"] * 6) + r"\s*$"
    for m in re.finditer(pattern, tail, re.M):
        result[m.group(1)] = dict(zip(("pressure", "viscous", "total"), map(float, m.groups()[1:4])))
    if not {"blade", "hub"}.issubset(result):
        raise ValueError("Native moment report must include blade and hub")
    return result


def scalar_flux_values(text: str, title: str) -> dict[str, float] | None:
    """Read signed transport, separate from Fluent's absolute-mass averages."""
    match = list(re.finditer(r"^\s*Flow Rate\s*\n\s*" + re.escape(title)
                            + r"\s+\([^\n]+\)\s*$", text, re.M))
    if not match:
        return None
    tail = text[match[-1].end():]
    values = {}
    for name in ('inlet', 'outlet'):
        row = re.search(r"^\s*" + name + r"\s+(" + NUMBER + r")\s*$", tail, re.M)
        if row is None:
            raise ValueError(f'Missing {name} in signed flux {title}')
        values[name] = float(row.group(1))
    return values


def parse_point(text: str, *, case: str, rpm: float, q_set: float,
                rho: float = 10650, mu: float = .0016, g: float = 9.8,
                operating_density: float = 0,
                rotating_zones: tuple[str, ...] = ("blade", "hub")) -> dict:
    mass = surface_values(text, "Mass Flow Rate")
    pt = surface_values(text, "Total Pressure")
    z = surface_values(text, "Z-Coordinate")
    moments = moment_values(text)
    if any(name not in moments for name in rotating_zones):
        raise ValueError("A requested rotating wall is absent from the native report")
    omega = -rpm * 2 * math.pi / 60
    dz = z["outlet"] - z["inlet"]
    # Fluent pressure removes rho_operating*g*z. Restore physical pressure
    # before adding elevation energy. The new production cases specify rho_op=0.
    head = (pt["outlet"] - pt["inlet"]) / (rho * g) + (1 - operating_density / rho) * dz
    head_mass_abs = head
    pt_flux = scalar_flux_values(text, 'Total Pressure')
    z_flux = scalar_flux_values(text, 'Z-Coordinate')
    pt_signed, z_signed = pt, z
    if pt_flux is not None and z_flux is not None:
        if mass['inlet'] <= 0 or mass['outlet'] >= 0:
            raise ValueError('Net boundary flow must enter inlet and leave outlet')
        pt_signed = {name: pt_flux[name] / mass[name] for name in mass}
        z_signed = {name: z_flux[name] / mass[name] for name in mass}
        head = ((pt_signed['outlet'] - pt_signed['inlet']) / (rho * g)
                + (1 - operating_density / rho) * (z_signed['outlet'] - z_signed['inlet']))
    dp_native = pt_signed['outlet'] - pt_signed['inlet']
    dz_signed = z_signed['outlet'] - z_signed['inlet']
    dp_physical = dp_native - operating_density * g * dz_signed
    q_out = -mass["outlet"] / rho  # Fluent boundary flux is positive INTO domain.
    torque_p = sum(moments[name]["pressure"] for name in rotating_zones)
    torque_v = sum(moments[name]["viscous"] for name in rotating_zones)
    torque_drive = -(torque_p + torque_v)
    shaft = omega * torque_drive
    hydraulic = rho * g * q_out * head
    eta = hydraulic / shaft if shaft > 0 else None
    residuals = list(re.finditer(r"^\s*(\d+)\s+" + r"\s+".join(["(" + NUMBER + ")"] * 6)
                                + r"\s+\d+:\d+:\d+\s+\d+\s*$", text, re.M))
    last = residuals[-1].groups() if residuals else None
    return {
        "case": case, "rpm": rpm, "omega_rad_s": omega,
        "q_set_m3_s": q_set, "qv_m3_s": q_out,
        "rho_kg_m3": rho, "mu_pa_s": mu, "g_m_s2": g,
        "operating_density_kg_m3": operating_density,
        "head_m": head, "eta_h": eta,
        "head_method": "signed_boundary_energy_flux" if pt_flux is not None and z_flux is not None else "absolute_mass_weighted_average",
        "head_absolute_mass_average_m": head_mass_abs,
        "native_total_pressure_flux": pt_flux, "native_elevation_flux": z_flux,
        "delta_total_pressure_pa": dp_native,
        "delta_total_pressure_basis": "native_operating_density_pressure",
        "delta_physical_total_pressure_pa": dp_physical,
        "elevation_difference_m": dz_signed,
        "delta_total_pressure_absolute_mass_average_pa": pt["outlet"] - pt["inlet"],
        "elevation_difference_absolute_mass_average_m": dz,
        "torque_pressure_fluid_on_rotor_nm": torque_p,
        "torque_viscous_fluid_on_rotor_nm": torque_v,
        "torque_drive_nm": torque_drive,
        "p_shaft_w": shaft, "p_hydraulic_w": hydraulic,
        "mass_flow_in_kg_s": mass["inlet"], "mass_flow_out_kg_s": -mass["outlet"],
        "mass_imbalance_rel": abs(sum(mass.values())) / max(abs(mass["outlet"]), 1e-12),
        "outlet_flow_error_rel": abs(q_out - q_set) / max(abs(q_set), 1e-12),
        "native_wall_moments": moments, "native_total_pressure": pt,
        "iteration": int(last[0]) if last else None,
        "residuals": dict(zip(("continuity", "x_velocity", "y_velocity", "z_velocity", "k", "omega"),
                              map(float, last[1:]))) if last else {},
        "converged": False,
    }


CONVERGENCE_POLICY = {
    'version': 'fluent_global_engineering_v3_user_head_and_eta',
    'residual_scaling': 'global_scaled_not_normalized',
    'residual_limit': 1e-3,
    'residual_samples': 3,
    'monitor_samples': 6,
    'minimum_monitor_iteration_span': 500,
    'head_range_rel': .055,
    # The user accepted the previously reported ~5.5% example (raw 5.5415%).
    # Compare using that same one-decimal-percent reporting precision and keep
    # the unrounded range in the audit, rather than silently excluding it.
    'head_comparison_percent_decimals': 1,
    'torque_range_rel': .01,
    'outlet_flow_range_rel': .002,
    'mass_imbalance_rel': .002,
    'efficiency_tolerance_method': 'multiplicative_Q_H_over_T_budget',
}


def convergence_check(history: list[dict], min_samples: int = 6) -> tuple[bool, dict]:
    """Application acceptance, not a claim of mesh/discretization independence.

    Residual limits follow Fluent's global-scaled default for this isothermal
    six-equation model. Integral tolerances are explicit project choices.
    Six 100-step samples span 500 iterations, guarding against a brief plateau.
    """
    policy = dict(CONVERGENCE_POLICY)
    policy['efficiency_range_relative'] = ((1 + policy['head_range_rel'])
                                           * (1 + policy['outlet_flow_range_rel'])
                                           / (1 - policy['torque_range_rel']) - 1)
    min_samples = max(min_samples, policy['monitor_samples'])
    if len(history) < min_samples:
        return False, {'reason': 'insufficient_monitor_samples', 'policy': policy}
    recent = history[-min_samples:]
    required = ('head_m', 'torque_drive_nm', 'qv_m3_s', 'mass_imbalance_rel', 'iteration')
    if any(not isinstance(p.get(k), (int, float)) or not math.isfinite(p[k])
           for p in recent for k in required):
        return False, {'reason': 'missing_or_nonfinite_monitor', 'policy': policy}
    iterations = [p['iteration'] for p in recent]
    if (any(b <= a for a, b in zip(iterations, iterations[1:]))
            or iterations[-1] - iterations[0] < policy['minimum_monitor_iteration_span']):
        return False, {'reason': 'insufficient_distinct_iteration_span', 'policy': policy}
    signatures = {(p.get('case'), p.get('rpm'), p.get('q_set_m3_s'),
                   p.get('operating_density_kg_m3')) for p in recent}
    if len(signatures) != 1:
        return False, {'reason': 'mixed_operating_points', 'policy': policy}
    stability = {}
    for key, floor in (("head_m", 0.01), ("torque_drive_nm", 0.1), ("qv_m3_s", 1e-6)):
        values = [p[key] for p in recent]
        stability[key] = (max(values) - min(values)) / max(abs(sum(values) / len(values)), floor)
    last = recent[-1]
    residual_keys = ('continuity', 'x_velocity', 'y_velocity', 'z_velocity', 'k', 'omega')
    residual_ok = all(isinstance(p.get('residuals', {}).get(k), (int, float))
                      and math.isfinite(p['residuals'][k])
                      and 0 <= p['residuals'][k] <= policy['residual_limit']
                      for p in recent[-policy['residual_samples']:] for k in residual_keys)
    eta_values = [p.get('eta_h') for p in recent]
    eta_defined = all(isinstance(v, (int, float)) and math.isfinite(v) for v in eta_values)
    eta_range = max(eta_values) - min(eta_values) if eta_defined else None
    eta_scale = max(abs(sum(eta_values) / len(eta_values)), .001) if eta_defined else None
    eta_range_rel = eta_range / eta_scale if eta_defined else None
    eta_not_applicable = all(p.get('p_shaft_w', 1) <= 0 and p.get('eta_h') is None for p in recent)
    efficiency_ok = eta_not_applicable or (eta_defined and eta_range_rel <= policy['efficiency_range_relative'])
    checks = {"policy": policy, "stability": stability, "residual_ok": residual_ok,
              "monitor_iteration_span": iterations[-1] - iterations[0],
              "mass_balance_ok": all(p['mass_imbalance_rel'] <= policy['mass_imbalance_rel'] for p in recent),
              "head_stability_ok": round(100 * stability['head_m'], policy['head_comparison_percent_decimals'])
                                   <= 100 * policy['head_range_rel'],
              "torque_stability_ok": stability['torque_drive_nm'] <= policy['torque_range_rel'],
              "efficiency_stability_ok": efficiency_ok,
              "efficiency_range_absolute": eta_range,
              "efficiency_range_relative": eta_range_rel,
              "efficiency_absolute_limit_for_this_window": eta_scale * policy['efficiency_range_relative'] if eta_defined else None,
              "outlet_flow_stability_ok": stability['qv_m3_s'] <= policy['outlet_flow_range_rel'],
              "commanded_flow_error_rel": last["outlet_flow_error_rel"],
              "flow_axis": "measured_outlet_volume_flow"}
    accepted = all(checks[k] for k in ('residual_ok', 'mass_balance_ok', 'head_stability_ok',
                                     'torque_stability_ok', 'efficiency_stability_ok',
                                     'outlet_flow_stability_ok'))
    return accepted, checks
