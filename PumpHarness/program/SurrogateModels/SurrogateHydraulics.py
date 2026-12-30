"""SI, absolute-frame surface/flux reports shared by CFD and surrogate results.

The pump axis is z, gravity is -g e_z, omega retains its supplied (clockwise
negative) sign, and qv is the prescribed OUTLET flow. No volumetric-efficiency
factor, empirical torque multiplier, head sign correction, or field rescaling
is applied here. Normals on blades point from solid into fluid.
"""
from __future__ import annotations

import json
import math
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from BladeImport import BladeImporter, PassageGeometry
from FluentWallTorque import integrate_rotating_walls

VERSION = "fluent_surface_flux_v5_boundary_faces_rotor_blade_hub"
FIELDS = ("UR", "UT", "UZ", "P")
_WALL_RECONSTRUCTION_CACHE = OrderedDict()
_WALL_RECONSTRUCTION_CACHE_BYTES = 384 * 1024 * 1024


def clear_wall_reconstruction_cache():
    _WALL_RECONSTRUCTION_CACHE.clear()


def _wall_reconstruction_key(mask, case, centers, areas):
    identity = hashlib.sha256()
    for value in (np.ascontiguousarray(mask, dtype=np.uint8), np.ascontiguousarray(centers, dtype=float), np.ascontiguousarray(areas, dtype=float)):
        identity.update(value.tobytes())
    identity.update(json.dumps({k: case.get(k) for k in ('rh', 'rs', 'h', 'n_blade', 'z0', 'blade_params', 'surface_resolution')}, sort_keys=True, default=str).encode())
    identity.update(str(mask.shape).encode())
    if isinstance(case.get('blade_params'), (str, Path)):
        identity.update(Path(case['blade_params']).read_bytes())
    return identity.hexdigest()


def _cache_wall_stencil(key, value):
    value['bytes'] = sum(array.nbytes for batch in value['batches'] for array in batch.values() if isinstance(array, np.ndarray))
    if value['bytes'] > _WALL_RECONSTRUCTION_CACHE_BYTES:
        return
    _WALL_RECONSTRUCTION_CACHE[key] = value
    _WALL_RECONSTRUCTION_CACHE.move_to_end(key)
    while len(_WALL_RECONSTRUCTION_CACHE) > 4 or sum(v['bytes'] for v in _WALL_RECONSTRUCTION_CACHE.values()) > _WALL_RECONSTRUCTION_CACHE_BYTES:
        _WALL_RECONSTRUCTION_CACHE.popitem(last=False)


def _apply_wall_stencil(stencil, pressure, velocity, case):
    p_face = np.empty(stencil['face_count'], dtype=float)
    viscous = np.empty((stencil['face_count'], 3), dtype=float)
    offset = 0
    for batch in stencil['batches']:
        ids = batch['ids']
        count = len(ids)
        p_face[offset:offset + count] = np.sum(batch['pressure_weights'] * pressure[ids], axis=1)
        mean_velocity = np.einsum('bk,bkj->bj', batch['shear_weights'], velocity[ids])
        normals = batch['normals']
        tangent = mean_velocity - np.sum(mean_velocity * normals, axis=-1)[:, None] * normals
        shear = spalding_wall_shear(tangent, batch['distance'], float(case['rho']), float(case['mu']))
        viscous[offset:offset + count] = shear * batch['wet_area'][:, None]
        offset += count
    return p_face, viscous


def trapezoid_weights(n: int) -> np.ndarray:
    w = np.ones(n, dtype=float)
    w[[0, -1]] = 0.5
    return w


def grid(case: Mapping[str, Any], shape: tuple[int, ...]):
    r = np.linspace(float(case["rh"]), float(case["rs"]), shape[0])
    t = np.linspace(0, 2 * np.pi / int(case["n_blade"]), shape[1])
    z = np.linspace(float(case.get("z0", 0)), float(case.get("z0", 0)) + float(case["h"]), shape[2])
    rr, tt, zz = np.meshgrid(r, t, z, indexing="ij")
    xyz = np.stack((rr * np.cos(tt), rr * np.sin(tt), zz), axis=-1)
    return r, t, z, xyz


def absolute_fields(fields: Mapping[str, np.ndarray], case: Mapping[str, Any]):
    arrays = {k: np.array(fields[k], dtype=np.float64, copy=True) for k in FIELDS}
    if not bool(case.get("absolute_frame", True)):
        r = np.linspace(float(case["rh"]), float(case["rs"]), arrays["UT"].shape[0])
        arrays["UT"] += float(case["omega"]) * r[:, None, None]
    return arrays


def _rotate(x: np.ndarray, angle: float) -> np.ndarray:
    out = x.copy()
    c, s = math.cos(angle), math.sin(angle)
    out[..., 0] = c * x[..., 0] - s * x[..., 1]
    out[..., 1] = s * x[..., 0] + c * x[..., 1]
    return out


@dataclass
class Surface:
    triangles: np.ndarray
    shear_faces: np.ndarray
    method: str
    sector: float
    radii: np.ndarray | None = None
    xi: np.ndarray | None = None
    theta_le: np.ndarray | None = None
    span: float = 0.0
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    @property
    def centers(self):
        return self.triangles.mean(axis=1)

    @property
    def area_vectors(self):
        return 0.5 * np.cross(self.triangles[:, 1] - self.triangles[:, 0], self.triangles[:, 2] - self.triangles[:, 0])

    def contains(self, xyz: np.ndarray) -> np.ndarray:
        """Analytic-surface interior, including periodic copies; no voxel padding."""
        if self.radii is None:
            return np.zeros(xyz.shape[:-1], dtype=bool)
        shape = xyz.shape[:-1]
        p = xyz.reshape(-1, 3)
        r = np.hypot(p[:, 0], p[:, 1])
        lead = np.interp(r, self.radii, self.theta_le)
        xi = np.mod(np.arctan2(p[:, 1], p[:, 0]) - lead, self.sector) / self.span
        query = np.column_stack((r, xi))
        lo = RegularGridInterpolator((self.radii, self.xi), self.lower, bounds_error=False, fill_value=np.nan)(query)
        hi = RegularGridInterpolator((self.radii, self.xi), self.upper, bounds_error=False, fill_value=np.nan)(query)
        return ((p[:, 2] > lo + 1e-10) & (p[:, 2] < hi - 1e-10)).reshape(shape)


def _quads(points: np.ndarray, reverse: bool = False) -> np.ndarray:
    a, b = points[:-1, :-1], points[1:, :-1]
    c, d = points[1:, 1:], points[:-1, 1:]
    tri = np.concatenate((np.stack((a, b, c), axis=-2).reshape(-1, 3, 3),
                          np.stack((a, c, d), axis=-2).reshape(-1, 3, 3)))
    return tri[:, ::-1] if reverse else tri


@lru_cache(maxsize=4)
def _analytic_surface(parameters_json: str, geometry: tuple, resolution: tuple[int, int]) -> Surface:
    rh, rs, h, blades, z0, n = geometry
    importer = BladeImporter(json.loads(parameters_json), PassageGeometry(rh, rs, h, blades, n, z0))
    r = np.linspace(max(rh, importer.radius_min), min(rs, importer.radius_max), resolution[0])
    xi = np.linspace(0, 1, resolution[1])
    lower, upper, leads = [], [], []
    for radius in r:
        s = float(importer._span_from_radius(radius))
        lo, hi = importer._surface_curves(s, xi)
        lower.append(lo)
        upper.append(hi)
        leads.append(importer.theta_offset + float(importer._theta0_s(s)))
    lower, upper, leads = np.asarray(lower), np.asarray(upper), np.asarray(leads)
    theta = leads[:, None] + importer.blade_theta_span * xi[None, :]
    xy = np.stack((r[:, None] * np.cos(theta), r[:, None] * np.sin(theta)), axis=-1)
    lo, hi = np.dstack((xy, lower)), np.dstack((xy, upper))
    parts = [_quads(hi), _quads(lo, True)]
    shear = [np.ones(len(p), bool) for p in parts]
    # Close all edges so a uniform pressure has exactly zero axial moment.
    for edge, is_shear in ((np.stack((lo[:, 0], hi[:, 0]), axis=1), True),
                           (np.stack((hi[:, -1], lo[:, -1]), axis=1), True),
                           (np.stack((hi[0], lo[0]), axis=1), r[0] > rh + 1e-9),
                           (np.stack((lo[-1], hi[-1]), axis=1), r[-1] < rs - 1e-9)):
        p = _quads(edge)
        parts.append(p)
        shear.append(np.full(len(p), is_shear))
    triangles = np.concatenate(parts)
    shear_faces = np.concatenate(shear)
    good = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) > 1e-18
    return Surface(triangles[good], shear_faces[good], "analytic_blade_surface", 2 * np.pi / blades,
                   r, xi, leads, importer.blade_theta_span, lower, upper)


def _mask_surface(mask: np.ndarray, case: Mapping[str, Any]) -> Surface:
    """Fallback for archives that contain only an IBM mask, with honest labeling."""
    r, t, z, _ = grid(case, mask.shape)
    rb = np.r_[r[0], (r[:-1] + r[1:]) / 2, r[-1]]
    zb = np.r_[z[0], (z[:-1] + z[1:]) / 2, z[-1]]
    # The two theta endpoints are one periodic node, not two distinct cells.
    m = mask[:, :-1].copy()
    m[:, 0] |= mask[:, -1]
    dt = t[1] - t[0]
    faces, shear = [], []
    def point(rv, tv, zv):
        return np.array((rv * math.cos(tv), rv * math.sin(tv), zv))
    for axis in range(3):
        for sign in (-1, 1):
            neighbor = np.roll(m, -sign, axis=axis)
            if axis != 1:
                sl = [slice(None)] * 3
                sl[axis] = -1 if sign > 0 else 0
                neighbor[tuple(sl)] = False
            for i, j, k in np.argwhere(m & ~neighbor):
                ra, rbv, ta, tb, za, zbv = rb[i], rb[i+1], t[j]-dt/2, t[j]+dt/2, zb[k], zb[k+1]
                if axis == 0:
                    rv = rbv if sign > 0 else ra
                    quad = [point(rv, ta, za), point(rv, tb, za), point(rv, tb, zbv), point(rv, ta, zbv)]
                elif axis == 1:
                    tv = tb if sign > 0 else ta
                    quad = [point(ra, tv, za), point(ra, tv, zbv), point(rbv, tv, zbv), point(rbv, tv, za)]
                else:
                    zv = zbv if sign > 0 else za
                    quad = [point(ra, ta, zv), point(rbv, ta, zv), point(rbv, tb, zv), point(ra, tb, zv)]
                if sign < 0:
                    quad.reverse()
                faces.extend(([quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]))
                cap = axis == 0 and ((i == 0 and sign < 0) or (i == len(r)-1 and sign > 0))
                shear.extend([not cap] * 2)
    return Surface(np.asarray(faces), np.asarray(shear, bool), "ibm_mask_surface", 2 * np.pi / int(case["n_blade"]))


def blade_surface(mask: np.ndarray, case: Mapping[str, Any]) -> Surface:
    parameters = case.get("blade_params")
    if parameters is None:
        if not mask.any():
            raise ValueError("Blade mask is empty.")
        return _mask_surface(mask, case)
    if not isinstance(parameters, Mapping):
        parameters = json.loads(Path(parameters).read_text(encoding="utf-8"))
    n = mask.shape[0]
    resolution = tuple(case.get("surface_resolution", (max(17, n), max(65, 2 * n + 1))))
    geometry = (float(case["rh"]), float(case["rs"]), float(case["h"]), int(case["n_blade"]), float(case.get("z0", 0)), n)
    return _analytic_surface(json.dumps(parameters, sort_keys=True), geometry, resolution)


def _triangle_distance(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Vectorized exact point-to-triangle distance for corresponding pairs."""
    a, b, c = triangles[..., 0, :], triangles[..., 1, :], triangles[..., 2, :]
    ab, ac, ap = b-a, c-a, points-a
    normal = np.cross(ab, ac)
    norm2 = np.sum(normal * normal, axis=-1)
    signed = np.sum(ap * normal, axis=-1)
    projected = points - normal * (signed / np.maximum(norm2, 1e-30))[..., None]
    v0, v1, v2 = ab, ac, projected-a
    d00, d01, d11 = np.sum(v0*v0, -1), np.sum(v0*v1, -1), np.sum(v1*v1, -1)
    d20, d21 = np.sum(v2*v0, -1), np.sum(v2*v1, -1)
    den = np.maximum(d00*d11-d01*d01, 1e-30)
    u, v = (d11*d20-d01*d21)/den, (d00*d21-d01*d20)/den
    inside = (u >= 0) & (v >= 0) & (u+v <= 1) & (norm2 > 1e-30)
    dist2 = np.where(inside, signed*signed/np.maximum(norm2, 1e-30), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end-start
        f = np.clip(np.sum((points-start)*edge, -1)/np.maximum(np.sum(edge*edge, -1), 1e-30), 0, 1)
        d = points-(start+f[..., None]*edge)
        dist2 = np.minimum(dist2, np.sum(d*d, -1))
    return np.sqrt(dist2)


def wall_distance(mask: np.ndarray, case: Mapping[str, Any], surface: Surface, d: float) -> np.ndarray:
    """Exact triangle distance in the requested d band; nearest-face upper bound outside."""
    _, _, _, xyz = grid(case, mask.shape)
    # Root/shroud closing caps are only for a closed pressure integral; they
    # are not exposed blade surfaces and must not define a near-wall band.
    wet = surface.triangles[surface.shear_faces]
    triangles = np.concatenate([_rotate(wet, a) for a in (-surface.sector, 0, surface.sector)])
    centers = triangles.mean(1)
    tree = cKDTree(centers)
    radius = float(np.linalg.norm(triangles-centers[:, None], axis=-1).max())
    points = xyz.reshape(-1, 3)
    solid = (mask | surface.contains(xyz)).ravel()
    center_distance, nearest = tree.query(points, k=1, workers=1)
    # Outside the requested band, a nearest-face upper bound is sufficient for
    # export; inside the band, evaluate every potentially intersecting face.
    # Bound temporary point/triangle arrays without changing the exact formula.
    distances = np.empty(len(points), dtype=float)
    for start in range(0, len(points), 8192):
        stop = min(start+8192, len(points))
        distances[start:stop] = _triangle_distance(points[start:stop], triangles[nearest[start:stop]])
    candidates = np.flatnonzero(~solid & (center_distance <= d+radius))
    for start in range(0, len(candidates), 256):
        selected = candidates[start:start+256]
        p = points[selected]
        neighbors = tree.query_ball_point(p, d+radius, workers=1)
        counts = np.fromiter((len(x) for x in neighbors), int, count=len(p))
        if counts.sum():
            rows = np.repeat(np.arange(len(p)), counts)
            ids = np.concatenate([x for x in neighbors if len(x)])
            exact = _triangle_distance(p[rows], triangles[ids])
            best = distances[selected].copy()
            np.minimum.at(best, rows, exact)
            distances[selected] = best
    distance = distances.reshape(mask.shape)
    distance.ravel()[solid] = 0
    return distance


def _surface_samples(fields, mask, case, surface, scatter=None):
    if scatter is None:
        _, theta, _, xyz = grid(case, mask.shape)
        good = ~mask & ~surface.contains(xyz)
        for k in FIELDS:
            good &= np.isfinite(fields[k])
        points = xyz[good]
        angle = np.broadcast_to(theta[None, :, None], mask.shape)[good]
        ur, ut, uz = (fields[k][good] for k in ("UR", "UT", "UZ"))
        pressure = fields["P"][good]
    else:
        points = np.asarray(scatter["xyz_m"], float)
        pressure = np.asarray(scatter["P"], float)
        ur, ut, uz = (np.asarray(scatter[k], float) for k in ("UR", "UT", "UZ"))
        angle = np.arctan2(points[:, 1], points[:, 0])
        good = ~surface.contains(points) & np.isfinite(points).all(1)
        for value in (pressure, ur, ut, uz):
            good &= np.isfinite(value)
        points, pressure, angle, ur, ut, uz = (v[good] for v in (points, pressure, angle, ur, ut, uz))
    velocity = np.column_stack((ur*np.cos(angle)-ut*np.sin(angle), ur*np.sin(angle)+ut*np.cos(angle), uz))
    # Fit relative velocity with the exact no-slip surface value as intercept.
    omega = float(case.get("omega", 0))
    velocity -= np.column_stack((-omega*points[:, 1], omega*points[:, 0], np.zeros(len(points))))
    return (np.concatenate([_rotate(points, a) for a in (-surface.sector, 0, surface.sector)]),
            np.tile(pressure, 3),
            np.concatenate([_rotate(velocity, a) for a in (-surface.sector, 0, surface.sector)]))


def spalding_wall_shear(tangential_velocity, wall_distance_m, rho, mu, *, kappa=.41, log_intercept=5.2):
    """Smooth-wall equilibrium shear from Spalding's all-y+ relation.

    This is a resolved-field wall-model closure for an SST reference, with
    fixed physical constants.  It does not claim to reconstruct the saved SST
    turbulence state from four mean fields.  Laminar sublayer and log layer
    are joined continuously and the zero-velocity limit is exact.
    """
    velocity = np.asarray(tangential_velocity, dtype=float)
    distance = np.asarray(wall_distance_m, dtype=float)
    if velocity.shape[-1] != 3 or distance.shape != velocity.shape[:-1] or rho <= 0 or mu <= 0 or np.any(distance <= 0):
        raise ValueError('Wall model requires finite tangent velocities, positive distances, density and viscosity')
    speed = np.linalg.norm(velocity, axis=-1)
    nu = float(mu) / float(rho)
    # Solve for u+; Reynolds_y = u+ * y+(u+), a monotone scalar equation.
    reynolds = speed * distance / nu
    lower = np.zeros_like(speed)
    upper = np.maximum(np.sqrt(reynolds), 1.)
    upper = np.minimum(upper, 150.)
    factor = math.exp(-kappa * log_intercept)
    for _ in range(56):
        uplus = .5 * (lower + upper)
        ku = kappa * uplus
        yplus = uplus + factor * (np.expm1(ku) - ku - .5 * ku ** 2 - ku ** 3 / 6.)
        below = uplus * yplus < reynolds
        lower = np.where(below, uplus, lower)
        upper = np.where(below, upper, uplus)
    uplus = .5 * (lower + upper)
    utau = np.divide(speed, uplus, out=np.zeros_like(speed), where=speed > 1e-14)
    magnitude = float(rho) * utau ** 2
    return velocity * np.divide(magnitude, speed, out=np.zeros_like(speed), where=speed > 1e-14)[..., None]


def _wall_face_loads(fields, mask, case, surface=None, scatter=None, *,
                     centers=None, area_vectors=None, shear_faces=None):
    surface = surface or blade_surface(mask, case)
    points, pressure, velocity = _surface_samples(fields, mask, case, surface, scatter)
    if len(points) < 4:
        raise ValueError("Not enough finite fluid-side samples for blade integration.")
    centers = surface.centers if centers is None else np.asarray(centers, float)
    av = surface.area_vectors if area_vectors is None else np.asarray(area_vectors, float)
    wet = surface.shear_faces if shear_faces is None else np.asarray(shear_faces, bool)
    area = np.linalg.norm(av, axis=1)
    normals = av / np.maximum(area[:, None], 1e-30)
    cache_key = None
    cached = None
    if scatter is None and case.get('wall_stress_model') == 'sst_spalding':
        cache_key = _wall_reconstruction_key(mask, case, centers, av)
        cached = _WALL_RECONSTRUCTION_CACHE.get(cache_key)
        if cached is not None:
            _WALL_RECONSTRUCTION_CACHE.move_to_end(cache_key)
            p_face, viscous_force = _apply_wall_stencil(cached, pressure, velocity, case)
            return centers, av, p_face, viscous_force, cached['fallback_count'], surface.method
    tree = cKDTree(points)
    p_face, viscous_force = np.empty(len(centers)), np.zeros_like(centers)
    fallback_count = 0
    cached_batches = []
    for start in range(0, len(centers), 512):
        q, normals_b = centers[start:start+512], normals[start:start+512]
        dist, ids = tree.query(q, k=min(64, len(points)), workers=-1)
        dx = points[ids]-q[:, None]
        outward = np.sum(dx*normals_b[:, None], axis=-1) >= -1e-10
        # Reject stencils whose connecting segment crosses the analytic blade.
        for fraction in (0.25, 0.5, 0.75):
            outward &= ~surface.contains(q[:, None] + fraction*dx)
        # Root/shroud closing caps are not wetted blade faces. Their axial
        # pressure moment is zero; extrapolate from the passage side there.
        closing = ~wet[start:start+len(q)]
        outward[closing] = True
        valid_count = outward.sum(1)
        if np.any(valid_count == 0):
            raise ValueError("No fluid-side interpolation points at a blade face; increase field resolution.")
        scale = np.maximum(np.min(np.where(outward, dist, np.inf), axis=1), 1e-6)
        w = outward / (1 + (dist/scale[:, None])**2)
        design = np.concatenate((np.ones((*dx.shape[:2], 1)), dx/scale[:, None, None]), axis=-1)
        gram = np.einsum("bki,bk,bkj->bij", design, w, design)
        rhs = np.einsum("bki,bk,bk->bi", design, w, pressure[ids])
        inverse_gram = np.linalg.pinv(gram, rcond=1e-10)
        coef = np.einsum("bij,bj->bi", inverse_gram, rhs)
        rank_ok = np.linalg.matrix_rank(gram, tol=1e-9) == 4
        mean_p = np.sum(w*pressure[ids], 1)/np.sum(w, 1)
        p_face[start:start+len(q)] = np.where(rank_ok, coef[:, 0], mean_p)
        fallback_count += int((~rank_ok).sum())
        # Cartesian velocity gradient, relative-frame strain equals absolute strain.
        x = dx/scale[:, None, None]
        g = np.einsum("bki,bk,bkj->bij", x, w, x)
        b = np.einsum("bki,bk,bkj->bij", x, w, velocity[ids])
        gradient = np.einsum("bij,bjk->bik", np.linalg.pinv(g, rcond=1e-10), b).transpose(0, 2, 1)/scale[:, None, None]
        strain = gradient+gradient.transpose(0, 2, 1)
        strain -= (2.0/3.0)*np.trace(gradient, axis1=1, axis2=2)[:, None, None]*np.eye(3)
        stress = float(case.get("mu", 0))*strain
        force = np.einsum("bij,bj->bi", stress, av[start:start+len(q)])
        wall_model = str(case.get('wall_stress_model', 'molecular_gradient'))
        if wall_model == 'sst_spalding':
            # Use same-side fluid samples at their actual normal wall distance.
            normal_distance = np.sum(dx * normals_b[:, None], axis=-1)
            shear_w = w * (normal_distance > 1e-8)
            sums = np.maximum(shear_w.sum(1), 1e-30)
            tangent = velocity[ids] - np.sum(velocity[ids] * normals_b[:, None], axis=-1)[..., None] * normals_b[:, None]
            effective_velocity = np.einsum('bk,bkj->bj', shear_w, tangent) / sums[:, None]
            effective_distance = np.maximum(np.sum(shear_w * np.maximum(normal_distance, 0), 1) / sums, 1e-8)
            shear = spalding_wall_shear(effective_velocity, effective_distance, float(case['rho']), float(case['mu']))
            force = shear * area[start:start+len(q), None]
            if cache_key is not None:
                pressure_weights = np.einsum('bi,bki->bk', inverse_gram[:, 0, :], design) * w
                pressure_weights[~rank_ok] = w[~rank_ok] / np.sum(w[~rank_ok], axis=1)[:, None]
                cached_batches.append(dict(ids=ids.astype(np.int32), pressure_weights=pressure_weights,
                                           shear_weights=shear_w / sums[:, None], normals=normals_b.copy(),
                                           distance=effective_distance, wet_area=area[start:start+len(q)] * wet[start:start+len(q)]))
        elif wall_model != 'molecular_gradient':
            raise ValueError('wall_stress_model must be molecular_gradient or sst_spalding')
        force *= wet[start:start+len(q), None]
        viscous_force[start:start+len(q)] = force
    if cache_key is not None:
        _cache_wall_stencil(cache_key, dict(batches=cached_batches, face_count=len(centers), fallback_count=fallback_count,
                                          sample_count=len(points)))
    return centers, av, p_face, viscous_force, fallback_count, surface.method


def surface_torques(fields, mask, case, surface=None, scatter=None):
    """Blade-only components retained for diagnostics and source compatibility."""
    centers, av, p_face, viscous_force, fallback_count, method = _wall_face_loads(fields,mask,case,surface,scatter)
    pressure_force = -p_face[:, None]*av
    blades = int(case["n_blade"])
    tp = blades*float(np.cross(centers, pressure_force)[:, 2].sum())
    tv = blades*float(np.cross(centers, viscous_force)[:, 2].sum())
    return tp, tv, len(centers), fallback_count, method


def _hub_quadrature(case, surface, n):
    """One periodic sector of the wetted rotating cylindrical hub, excluding roots."""
    nt, nz = tuple(case.get('hub_surface_resolution',(max(65,2*n+1),max(65,2*n+1))))
    theta = np.linspace(0,surface.sector,nt)
    z = np.linspace(float(case.get('z0',0)),float(case.get('z0',0))+float(case['h']),nz)
    tt,zz=np.meshgrid(.5*(theta[:-1]+theta[1:]),.5*(z[:-1]+z[1:]),indexing='ij')
    rh=float(case['rh'])
    normal=np.stack((np.cos(tt),np.sin(tt),np.zeros_like(tt)),axis=-1).reshape(-1,3)
    centers=np.stack((rh*np.cos(tt),rh*np.sin(tt),zz),axis=-1).reshape(-1,3)
    # Evaluate the root on the fluid side of the cylindrical wall.
    keep=~surface.contains(centers+1e-10*normal)
    av=normal*rh*(theta[1]-theta[0])*(z[1]-z[0])
    return centers[keep],av[keep]


def rotating_wall_torques(fields, mask, case, surface=None, scatter=None, *, wall_faces=None, wall_loads=None):
    """Shared Fluent face expression for blade plus rotating hub.

    Native face geometry can be supplied without exposing its CFD labels to
    predictions. Native/predicted traction is used only through the explicit
    wall_loads argument; otherwise pressure and no-slip stress are reconstructed
    from the supplied flow fields on both rotating surfaces.
    """
    surface=surface or blade_surface(mask,case)
    blades=int(case['n_blade'])
    origin=case.get('rotation_origin_xyz_m',(0,0,0))
    if wall_faces is not None:
        names=np.asarray(wall_faces['zone_names'],str)
        take=np.isin(names,('blade','hub'))
        names=names[take]
        centers=np.asarray(wall_faces['centers_m'],float)[take]
        av=np.asarray(wall_faces['area_vectors_m2'],float)[take]
        fallback=0
        if wall_loads is not None:
            p=np.asarray(wall_loads['pressure_pa'],float)[take]
            force=np.asarray(wall_loads['viscous_force_on_solid_n'],float)[take]
            stress_method=str(wall_loads.get('source','supplied_wall_pressure_and_traction'))
        else:
            # Fold full-annulus geometry into the model's periodic sector, then
            # rotate the reconstructed force back to the original wall face.
            angle=np.arctan2(centers[:,1],centers[:,0])
            shifts=np.floor(angle/surface.sector)*surface.sector
            c,s=np.cos(shifts),np.sin(shifts)
            def fold(a):
                return np.column_stack((c*a[:,0]+s*a[:,1],-s*a[:,0]+c*a[:,1],a[:,2]))
            folded,areas=fold(centers),fold(av)
            _,_,p,local_force,fallback,_=_wall_face_loads(fields,mask,case,surface,scatter,
                         centers=folded,area_vectors=areas,shear_faces=np.ones(len(folded),bool))
            force=np.column_stack((c*local_force[:,0]-s*local_force[:,1],s*local_force[:,0]+c*local_force[:,1],local_force[:,2]))
            p-=float(np.asarray(wall_faces.get('operating_pressure_pa',case.get('operating_pressure_pa',0.))))
            stress_method=('equilibrium_spalding_sst_reference_wall_model' if case.get('wall_stress_model') == 'sst_spalding' else 'fluid_side_no_slip_velocity_gradient')
        method='native_rotating_wall_faces'
    else:
        if wall_loads is not None:
            raise ValueError('Explicit wall loads require their matching wall face geometry')
        bcent,bav,bp,bforce,bfallback,method=_wall_face_loads(fields,mask,case,surface,scatter)
        hcent,hav=_hub_quadrature(case,surface,mask.shape[0])
        _,_,hp,hforce,hfallback,_=_wall_face_loads(fields,mask,case,surface,scatter,
                       centers=hcent,area_vectors=hav,shear_faces=np.ones(len(hcent),bool))
        # A periodic-sector integral is multiplied by blade count exactly once.
        centers=np.concatenate((bcent,hcent))
        av=blades*np.concatenate((bav,hav))
        p=np.concatenate((bp,hp))
        force=blades*np.concatenate((bforce,hforce))
        names=np.r_[np.full(len(bcent),'blade'),np.full(len(hcent),'hub')]
        fallback=bfallback+hfallback
        stress_method=('equilibrium_spalding_sst_reference_wall_model' if case.get('wall_stress_model') == 'sst_spalding' else 'fluid_side_no_slip_velocity_gradient')
    result=integrate_rotating_walls(centers,av,p,force,names,omega_rad_s=float(case['omega']),origin_xyz_m=origin)
    result.update(pressure_fit_fallback_faces=fallback,torque_method=method+'_blade_hub_pressure_viscous',
                  wall_stress_method=stress_method,wall_integration_scope='blade+rotating_hub')
    return result


def wall_pressure_moment_weights(case, mask, wall_faces):
    """Exact differentiable pressure functional for the cached face operator.

    ``sum(weights * P_absolute) + gauge_offset`` equals the pressure moment
    returned by :func:`rotating_wall_torques`.  The weights contain geometry
    and interpolation coefficients only.  A caller may supervise the resulting
    moment on its training subset without injecting CFD loads into inference.
    """
    mask = np.asarray(mask, bool)
    local_case = dict(case, wall_stress_model='sst_spalding')
    surface = blade_surface(mask, local_case)
    names0 = np.asarray(wall_faces['zone_names'], str)
    take = np.isin(names0, ('blade', 'hub'))
    names = names0[take]
    centers = np.asarray(wall_faces['centers_m'], float)[take]
    areas = np.asarray(wall_faces['area_vectors_m2'], float)[take]
    angle = np.arctan2(centers[:, 1], centers[:, 0])
    shifts = np.floor(angle / surface.sector) * surface.sector
    c, s = np.cos(shifts), np.sin(shifts)
    fold = lambda a: np.column_stack((c * a[:, 0] + s * a[:, 1], -s * a[:, 0] + c * a[:, 1], a[:, 2]))
    folded, folded_areas = fold(centers), fold(areas)
    key = _wall_reconstruction_key(mask, local_case, folded, folded_areas)
    if key not in _WALL_RECONSTRUCTION_CACHE:
        zeros = {k: np.zeros(mask.shape) for k in FIELDS}
        _wall_face_loads(zeros, mask, local_case, surface, centers=folded,
                         area_vectors=folded_areas, shear_faces=np.ones(len(folded), bool))
    stencil = _WALL_RECONSTRUCTION_CACHE[key]
    _, _, _, xyz = grid(local_case, mask.shape)
    good_ids = np.flatnonzero(~mask & ~surface.contains(xyz))
    origin = np.asarray(case.get('rotation_origin_xyz_m', (0., 0., 0.)))
    pressure_coefficient = -np.cross(centers - origin, areas)[:, 2]
    operating_pressure = float(np.asarray(wall_faces.get('operating_pressure_pa', 0.)))
    result = {}
    for zone in ('blade', 'hub'):
        vector = np.zeros(mask.size, dtype=float)
        start = 0
        for batch in stencil['batches']:
            count = len(batch['ids'])
            coefficient = pressure_coefficient[start:start + count] * (names[start:start + count] == zone)
            ids = good_ids[batch['ids'] % len(good_ids)]
            np.add.at(vector, ids.ravel(), (batch['pressure_weights'] * coefficient[:, None]).ravel())
            start += count
        result[zone] = dict(pressure_weights=vector.reshape(mask.shape),
                             gauge_offset_torque_nm=-operating_pressure * float(pressure_coefficient[names == zone].sum()))
    result['rotor'] = dict(pressure_weights=result['blade']['pressure_weights'] + result['hub']['pressure_weights'],
                           gauge_offset_torque_nm=result['blade']['gauge_offset_torque_nm'] + result['hub']['gauge_offset_torque_nm'])
    return result


def weighted_quantile(values, weights, fraction):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    return float(np.interp(fraction*np.sum(w), np.cumsum(w)-0.5*w, v))


def boundary_face_reports(fields, case, boundary_faces):
    """Conservative signed energy/volume sums on real inlet/outlet faces.

    ``boundary_faces`` contains geometry only.  No CFD pressure, velocity or
    flux labels are accepted here.  Prediction is interpolated on the same
    physical face centers; its own signed normal velocity defines all fluxes.
    Native full-annulus faces are folded into the model's periodic sector.
    """
    forbidden = {'pressure_absolute_pa', 'pressure_gauge_pa', 'velocity_absolute_m_s', 'mass_flux_kg_s',
                 'energy_pressure_absolute_pa', 'energy_velocity_absolute_m_s'}
    if forbidden.intersection(boundary_faces):
        raise ValueError('Prediction boundary integration accepts geometry only; CFD labels must remain separate')
    arrays = absolute_fields(fields, case)
    centers = np.asarray(boundary_faces['centers_m'], dtype=float)
    areas = np.asarray(boundary_faces['area_vectors_m2'], dtype=float)
    names = np.asarray(boundary_faces['zone_names'], str)
    if centers.ndim != 2 or centers.shape[1] != 3 or areas.shape != centers.shape or len(names) != len(centers):
        raise ValueError('Boundary geometry must contain aligned face centers, area vectors and zone names')
    r, theta, z, _ = grid(case, arrays['P'].shape)
    radius = np.hypot(centers[:, 0], centers[:, 1])
    physical_angle = np.arctan2(centers[:, 1], centers[:, 0])
    angle = np.mod(physical_angle, 2 * np.pi / int(case['n_blade']))
    query = np.column_stack((radius, angle, centers[:, 2]))
    interpolate = lambda a, points: RegularGridInterpolator((r, theta, z), a, bounds_error=False, fill_value=None)(points)
    values = {k: interpolate(a, query) for k, a in arrays.items()}
    energy_centers = np.asarray(boundary_faces.get('energy_sample_centers_m', centers), dtype=float)
    energy_angle = np.arctan2(energy_centers[:, 1], energy_centers[:, 0])
    energy_query = np.column_stack((np.hypot(energy_centers[:, 0], energy_centers[:, 1]),
                                    np.mod(energy_angle, 2 * np.pi / int(case['n_blade'])), energy_centers[:, 2]))
    energy_values = {k: interpolate(a, energy_query) for k, a in arrays.items()}
    energy_covariance = None
    if 'ENERGY_FLUX_COVARIANCE_Z' in fields:
        covariance = np.asarray(fields['ENERGY_FLUX_COVARIANCE_Z'], dtype=float)
        if covariance.shape != arrays['P'].shape or not np.isfinite(covariance).all():
            raise ValueError('Energy flux covariance must be a finite field on the prediction grid')
        energy_covariance = interpolate(covariance, energy_query)
    c, s = np.cos(physical_angle), np.sin(physical_angle)
    velocity = np.column_stack((values['UR'] * c - values['UT'] * s,
                                values['UR'] * s + values['UT'] * c, values['UZ']))
    qface = np.sum(velocity * areas, axis=1)
    rho = float(case['rho'])
    result = {}
    direction = 1 if float(case['qv']) >= 0 else -1
    for logical, name in (('inlet', 'inlet' if direction > 0 else 'outlet'),
                          ('outlet', 'outlet' if direction > 0 else 'inlet')):
        take = names == name
        if not take.any():
            raise ValueError('Both inlet and outlet geometry are required')
        # Inlet throughput is positive into the passage; outlet is positive out.
        flux = qface[take] * (-1 if logical == 'inlet' else 1)
        q = float(flux.sum())
        throughput = float(np.abs(flux).sum())
        if abs(q) <= 1e-14 or throughput <= 1e-14:
            raise ValueError('Predicted boundary net flux must be nonzero')
        p = energy_values['P'][take]
        v2 = sum(energy_values[k][take] ** 2 for k in ('UR', 'UT', 'UZ'))
        area = np.linalg.norm(areas[take], axis=1)
        energy_avg = lambda a: float(np.sum(a * flux) / q)
        mass_avg = lambda a: float(np.sum(a * np.abs(flux)) / throughput)
        result[logical] = dict(q=q, p_area=float(np.average(p, weights=area)), p_mass=mass_avg(p),
                               p_energy=energy_avg(p), v2_energy=energy_avg(v2), v2_mass=mass_avg(v2),
                               z_energy=energy_avg(np.asarray(boundary_faces.get('elevation_sample_centers_m', centers))[take, 2]),
                               energy_covariance_pa=(float(direction * np.sum(energy_covariance[take] * np.abs(areas[take, 2])) / q) if energy_covariance is not None else 0.),
                               backflow=float(-np.minimum(flux, 0).sum() / throughput),
                               angular=rho * float(np.sum(radius[take] * values['UT'][take] * flux)),
                               face_count=int(take.sum()))
    return result


def fluent_report_tables(metrics):
    """Presentation only: values are the exact same ones stored in exports."""
    m = metrics
    return {
        "截面报告": [
            {"截面": name, "外法向流量 [m³/s]": q, "外法向质量流量 [kg/s]": mass,
             "面积平均静压 [Pa]": ps, "质量通量平均总压 [Pa]": pt, "回流比例": back}
            for name, q, mass, ps, pt, back in (
                ("入口", -m.inlet_flow_rate_m3_s, -m.inlet_mass_flow_kg_s, m.inlet_static_pressure_pa, m.inlet_total_pressure_pa, m.inlet_backflow_ratio),
                ("出口", m.outlet_flow_rate_m3_s, m.outlet_mass_flow_kg_s, m.outlet_static_pressure_pa, m.outlet_total_pressure_pa, m.outlet_backflow_ratio),
            )
        ],
        "力矩报告（绕 z 轴）": [
            {"对象": "流体作用于叶片", "压力矩 [N·m]": m.blade_pressure_torque_n_m,
             "黏性矩 [N·m]": m.blade_viscous_torque_n_m, "总矩 [N·m]": m.blade_pressure_torque_n_m+m.blade_viscous_torque_n_m},
            {"对象": "流体作用于旋转轮毂", "压力矩 [N·m]": m.hub_pressure_torque_n_m,
             "黏性矩 [N·m]": m.hub_viscous_torque_n_m, "总矩 [N·m]": m.hub_fluid_torque_n_m},
            {"对象": "流体作用于整转子", "压力矩 [N·m]": m.rotor_pressure_torque_n_m,
             "黏性矩 [N·m]": m.rotor_viscous_torque_n_m, "总矩 [N·m]": m.signed_fluid_torque_n_m},
            {"对象": "整转子驱动（反作用）", "压力矩 [N·m]": -m.rotor_pressure_torque_n_m,
             "黏性矩 [N·m]": -m.rotor_viscous_torque_n_m, "总矩 [N·m]": m.driving_torque_n_m},
        ],
    }


def compute_reports(fields, case, mask, d, *, surface_samples=None, wall_faces=None, wall_loads=None, boundary_faces=None):
    if d <= 0:
        raise ValueError("Near-wall distance d must be positive.")
    arrays = absolute_fields(fields, case)
    shape = arrays["P"].shape
    mask = np.asarray(mask, bool)
    if len(shape) != 3 or min(shape) < 2 or mask.shape != shape or any(a.shape != shape for a in arrays.values()):
        raise ValueError("All fields and the blade mask must share a 3-D grid.")
    for k, a in arrays.items():
        if not np.isfinite(a[~mask]).all():
            raise ValueError(f"{k} contains non-finite fluid values; solid NaNs are permitted.")
    rho, g, omega = float(case["rho"]), float(case.get("g", 9.8)), float(case["omega"])
    if rho <= 0 or g <= 0:
        raise ValueError("rho and g must be positive.")
    r, theta, z, xyz = grid(case, shape)
    blades = int(case["n_blade"])
    surface = blade_surface(mask, case)
    distance = wall_distance(mask, case, surface, d)
    fluid = ~mask & ~surface.contains(xyz)
    rel_speed = np.sqrt(arrays["UR"]**2+(arrays["UT"]-omega*r[:, None, None])**2+arrays["UZ"]**2)
    near = fluid & (distance > 0) & (distance <= d)
    weights = r[:, None, None]*trapezoid_weights(shape[0])[:, None, None]*trapezoid_weights(shape[1])[None, :, None]*trapezoid_weights(shape[2])[None, None, :]
    v, w = rel_speed[near], np.broadcast_to(weights, shape)[near]
    if len(v):
        mean = float(np.average(v, weights=w))
        maximum = float(v.max())
        p95 = weighted_quantile(v, w, 0.95)
        rms = float(np.sqrt(np.average(v*v, weights=w)))
    else:
        mean = maximum = p95 = rms = float("nan")
    area_w = r[:, None]*trapezoid_weights(shape[0])[:, None]*trapezoid_weights(shape[1])[None, :]*(r[1]-r[0])*(theta[1]-theta[0])
    # qv is outlet flow, not inferred from noisy prediction and not linked to omega.
    direction = 1 if float(case["qv"]) >= 0 else -1
    ii, oi = (0, -1) if direction > 0 else (-1, 0)
    def plane(index):
        active = fluid[:, :, index]
        area = area_w[active]
        p = arrays["P"][:, :, index][active]
        uz = direction*arrays["UZ"][:, :, index][active]
        v2 = sum(arrays[k][:, :, index][active]**2 for k in ("UR", "UT", "UZ"))
        flux = uz*area
        q = float(flux.sum())
        # Fluent Surface Integrals / Mass-Weighted Average uses |rho V.n|.
        # Keep signed flux independently for mass and angular-momentum balance.
        # https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/flu_th/flu_th_sec_compute_surfint.html
        throughput = float(np.abs(flux).sum())
        avg = lambda a: float(np.sum(a*np.abs(flux))/throughput) if throughput > 1e-14 else float("nan")
        energy_avg = lambda a: float(np.sum(a*flux)/q) if abs(q) > 1e-14 else float("nan")
        return dict(q=q*blades, p_area=float(np.average(p, weights=area)), p_mass=avg(p),
                    p_energy=energy_avg(p), v2_energy=energy_avg(v2),
                    v2_mass=avg(v2), backflow=float(-np.minimum(flux, 0).sum()/max(np.abs(flux).sum(), 1e-14)),
                    angular=rho*blades*float(np.sum(np.broadcast_to(r[:, None], active.shape)[active]*arrays["UT"][:, :, index][active]*flux)))
    inlet, outlet = plane(ii), plane(oi)
    if boundary_faces is not None:
        face_reports = boundary_face_reports(fields, case, boundary_faces)
        inlet, outlet = face_reports['inlet'], face_reports['outlet']
    # Energy transported through a boundary retains backflow's sign. The
    # absolute-mass surface averages below remain separate display statistics.
    hp = (outlet["p_energy"]-inlet["p_energy"])/(rho*g)
    if boundary_faces is not None:
        hp += (outlet['energy_covariance_pa'] - inlet['energy_covariance_pa']) / (rho * g)
    hv = (outlet["v2_energy"]-inlet["v2_energy"])/(2*g)
    hz = (outlet['z_energy'] - inlet['z_energy']) if boundary_faces is not None else float(z[oi]-z[ii])
    head = hp+hv+hz
    qref = abs(float(case["qv"]))
    rotor=rotating_wall_torques(arrays,mask,case,surface,surface_samples,wall_faces=wall_faces,wall_loads=wall_loads)
    parts=rotor['native_wall_moments']
    tp,tv=parts['blade']['pressure'],parts['blade']['viscous']
    count=parts['blade']['face_count']
    fallback=rotor['pressure_fit_fallback_faces']
    method=rotor['torque_method']
    fluid_torque=rotor['torque_fluid_on_rotor_nm']
    drive=rotor['torque_drive_nm']
    power=rotor['p_shaft_w']
    hydraulic = rho*g*qref*head
    imbalance = abs(outlet["q"]-inlet["q"])/max(0.5*(abs(outlet["q"])+abs(inlet["q"])), 1e-14)
    mismatch = abs(outlet["q"]-qref)/max(qref, 1e-14)
    notes = ["固定出口流量用于水力输出功率；不计容积效率。",
             "截面总压显示值使用绝对质量通量平均；扬程及总压升采用有符号能量通量，两者在回流时不等价；重力沿 -z。",
             "轴功率按叶片与旋转轮毂的压力矩、黏性矩合计，再由反作用驱动矩乘有符号转速计算。",
             "壁面应力来源："+rotor['wall_stress_method']+"；其精度单独对照原生 Fluent 壁面力验证。"]
    if method == "ibm_mask_surface":
        notes.append("源文件只有 IBM mask，采用物理空间阶梯面；有叶型 JSON 时使用解析叶面。")
    if fallback:
        notes.append(f"{fallback} 个叶面局部压力拟合秩不足，采用同侧加权常量拟合。")
    if power <= 1e-12:
        notes.append("当前有符号轴输入功率非正，泵输入效率不定义；未对功率或扬程取绝对值。")
    report = dict(near_wall_distance_m=float(d), near_wall_cell_count=len(v), relative_velocity_mean_m_s=mean,
                  relative_velocity_max_m_s=maximum, relative_velocity_p95_m_s=p95, relative_velocity_rms_m_s=rms,
                  feature_velocity_m_s=0.45*mean+0.35*p95+0.20*maximum,
                  static_pressure_rise_pa=outlet["p_area"]-inlet["p_area"], pressure_head_m=hp,
                  velocity_head_m=hv, elevation_head_m=hz, total_head_m=head,
                  predicted_flow_rate_m3_s=outlet["q"], prescribed_flow_rate_m3_s=qref,
                  flow_mismatch_ratio=mismatch, mass_imbalance_ratio=imbalance,
                  driving_torque_n_m=drive, signed_fluid_torque_n_m=fluid_torque,
                  shaft_input_power_w=power, hydraulic_output_power_w=hydraulic,
                  hydraulic_efficiency=hydraulic/power if power > 1e-12 else float("nan"),
                  flow_direction=direction, blade_pressure_torque_n_m=tp, blade_viscous_torque_n_m=tv,
                  hub_pressure_torque_n_m=parts['hub']['pressure'],hub_viscous_torque_n_m=parts['hub']['viscous'],
                  hub_fluid_torque_n_m=parts['hub']['total'],rotor_pressure_torque_n_m=rotor['torque_pressure_fluid_on_rotor_nm'],
                  rotor_viscous_torque_n_m=rotor['torque_viscous_fluid_on_rotor_nm'],rotor_fluid_torque_n_m=fluid_torque,
                  rotor_surface_face_count=sum(p['face_count'] for p in parts.values()),hub_surface_face_count=parts['hub']['face_count'],
                  wall_stress_method=rotor['wall_stress_method'],wall_integration_scope=rotor['wall_integration_scope'],
                  angular_momentum_torque_n_m=outlet["angular"]-inlet["angular"], blade_pressure_face_count=count,
                  torque_method=method, wall_speed_convention="signed_omega_r",
                  inlet_flow_rate_m3_s=inlet["q"], outlet_flow_rate_m3_s=outlet["q"],
                  inlet_mass_flow_kg_s=rho*inlet["q"], outlet_mass_flow_kg_s=rho*outlet["q"],
                  inlet_static_pressure_pa=inlet["p_area"], outlet_static_pressure_pa=outlet["p_area"],
                  inlet_total_pressure_pa=inlet["p_mass"]+0.5*rho*inlet["v2_mass"],
                  outlet_total_pressure_pa=outlet["p_mass"]+0.5*rho*outlet["v2_mass"],
                  total_pressure_rise_pa=rho*g*(hp+hv), inlet_backflow_ratio=inlet["backflow"],
                  outlet_backflow_ratio=outlet["backflow"], surface_pressure_fallback_faces=fallback,
                  postprocess_version=VERSION, notes=tuple(notes))
    rel_speed[~fluid] = np.nan
    return report, distance.astype(np.float32), near, rel_speed.astype(np.float32)
