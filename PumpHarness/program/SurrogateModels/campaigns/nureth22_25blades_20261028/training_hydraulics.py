"""Train-only qualification of CFD -> model-grid -> engineering reports.

Native face labels are kept in explicitly named supervision dictionaries.  The
geometry-only mapping returned by ``boundary_geometry`` never includes labels.
This module never opens a TE dataset during qualification or calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
from scipy.interpolate import interp1d

CAMPAIGN = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def training_records(manifest=CAMPAIGN / 'manifest.json', case_ids=None):
    manifest = Path(manifest)
    doc = read_json(manifest)
    requested = set(case_ids or [])
    if any(not x.startswith('TR') for x in requested):
        raise ValueError('Hydraulic development accepts TR training cases only; TE remains sealed.')
    records = []
    for raw in doc['cases']:
        if raw.get('split') != 'train' or requested and raw['case_id'] not in requested:
            continue
        if not raw['case_id'].startswith('TR'):
            raise ValueError('Training case identity mismatch')
        record = dict(raw)
        for key in ('folder', 'dataset_folder'):
            record[key] = Path(raw[key])
            if not record[key].is_absolute():
                record[key] = manifest.parent / record[key]
        from SurrogateModelingSplit import geometry_digest
        record['geometry_sha256'] = geometry_digest(record['dataset_folder'])
        records.append(record)
    if requested != {x['case_id'] for x in records} and requested:
        raise ValueError('Requested case is absent from the training split')
    return records


def make_periodic_supervised_case(record, n=64, *, allow_final_test=False, interpolation_chunk_size=50000, **kwargs):
    """Phase-average all six annular sectors rather than copy sector zero.

    The four ordinary outputs retain mean physical static pressure and mean
    absolute cylindrical velocity.  The separately named energy-flux covariance
    is essential: mean energy flux is nonlinear in mean pressure/velocity.
    Its labels are available for an auxiliary learned channel, never silently
    injected into prediction.  TE access requires the final evaluator's
    explicit flag and must follow a frozen model/configuration.
    """
    if record.get('split') != 'train' and not allow_final_test:
        raise ValueError('TE loader access requires the frozen final-evaluation flag')
    from SurrogateModelingData import make_supervised_simulation_case
    folder = Path(record['dataset_folder'])
    op = read_json(folder / 'operating_conditions.json')
    gp = read_json(folder / 'blade_params.json')['global_parameters']
    count = int(gp['blade_count_N'])
    physical_z0 = float(gp.get('z0', 0.))
    physical_height = float(gp['passage_height_H1'])
    physical_z = np.linspace(physical_z0, physical_z0 + physical_height, int(n))
    mean = {}
    second = None
    energy_flux = None
    template = None
    heights = []
    for sector in range(count):
        case = make_supervised_simulation_case(folder, n=n, csv_path=folder / 'flow_field.csv',
                                              theta_sector_index=sector,
                                              interpolation_chunk_size=interpolation_chunk_size,
                                              verbose_geometry_check=sector == 0, **kwargs)
        if template is None:
            template = {k: v for k, v in case.items() if k not in ('UR', 'UT', 'UZ', 'P')}
        heights.append((case['csv_z_min'], case['csv_z_max']))
        # The legacy importer maps the observed cell-center min/max to [0,1].
        # Undo that local normalization, then sample every sector at the same
        # actual physical z positions.  Linear boundary extrapolation is small
        # and explicit; blade/rotating-wall geometry keeps JSON's exact z0.
        source_z = np.linspace(float(case['csv_z_min']), float(case['csv_z_max']), int(n))
        fields = {k: interp1d(source_z, np.asarray(case[k], dtype=np.float64), axis=2,
                             bounds_error=False, fill_value='extrapolate', assume_sorted=True)(physical_z)
                  for k in ('UR', 'UT', 'UZ', 'P')}
        v2 = sum(fields[k] ** 2 for k in ('UR', 'UT', 'UZ'))
        ef = (fields['P'] + .5 * float(case['rho']) * v2) * fields['UZ']
        for k, value in fields.items():
            if k not in mean:
                mean[k] = value / count
            else:
                mean[k] += value / count
        second = v2 / count if second is None else second + v2 / count
        energy_flux = ef / count if energy_flux is None else energy_flux + ef / count
        del case, fields
    template.update(z0=physical_z0, h=physical_height)
    template['qv'] = float(op.get('rated_qv_m3_s', op.get('q_set_m3_s', op['qv_m3_s'])))
    template['prescribed_qv_m3_s'] = template['qv']
    template.update({k: value.astype(np.float32) for k, value in mean.items()})
    template['periodic_resolved_velocity_variance_m2_s2'] = np.maximum(second - sum(mean[k] ** 2 for k in ('UR', 'UT', 'UZ')), 0).astype(np.float32)
    template['periodic_energy_flux_covariance_pa_m_s'] = (energy_flux - (mean['P'] + .5 * float(template['rho']) * sum(mean[k] ** 2 for k in ('UR', 'UT', 'UZ'))) * mean['UZ']).astype(np.float32)
    template['label_version'] = 'full_annulus_periodic_mean_energy_covariance_physical_z_v2'
    template['wall_stress_model'] = 'sst_spalding'
    template['periodic_projection'] = dict(sectors=count, source_csv_sha256=op['csv_sha256'],
                                           source_case_sha256=op['source_case_sha256'], source_data_sha256=op['source_data_sha256'],
                                           sector_axial_bounds_m=heights, physical_grid_bounds_m=[physical_z0, physical_z0 + physical_height],
                                           axial_sampling='per-sector legacy cell-center coordinates restored; linear interpolation and explicit boundary extrapolation to true JSON passage z',
                                           definition='equal phase mean of absolute cylindrical fields; energy covariance separately supervised',
                                           test_accessed=record.get('split') != 'train')
    return template


def verified_wall_geometry(record):
    """Public geometry-only view, suitable for prediction without label access."""
    folder = Path(record['dataset_folder'])
    op = read_json(folder / 'operating_conditions.json')
    path = folder / 'wall_faces.npz'
    if not op.get('wall_torque_native_verified') or digest(path) != op['wall_faces_sha256']:
        raise ValueError('Rotating wall geometry checkpoint binding failed')
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in ('centers_m', 'area_vectors_m2', 'zone_names', 'operating_pressure_pa')}


def native_boundary_supervision(record, verify_sources=True, *, geometry_only=False):
    """Read checkpoint inlet/outlet faces and LABELS for audited TR supervision.

    This function is intentionally separate from model evaluation.  The
    finite-volume ``SV_FLUX`` is authoritative for native conservation.
    """
    if not geometry_only and (record['split'] != 'train' or not record['case_id'].startswith('TR')):
        raise ValueError('Native boundary development supervision is restricted to TR cases')
    from FluentWallTorque import _section_values
    op = read_json(Path(record['dataset_folder']) / 'operating_conditions.json')
    sources = {kind: Path(op['source_' + kind]) for kind in ('case', 'data')}
    if verify_sources:
        for kind, path in sources.items():
            if geometry_only and kind == 'data':
                continue
            if digest(path) != op['source_' + kind + '_sha256']:
                raise ValueError('Native ' + kind + ' checkpoint digest mismatch')
    with h5py.File(sources['case'], 'r') as f:
        mesh = f['meshes/1']
        topology = mesh['faces/zoneTopology']
        names = bytes(topology['name'][0]).decode('utf-8').split(';')
        selected = [(name, int(lo), int(hi)) for name, lo, hi in zip(names, topology['minId'][...], topology['maxId'][...]) if name in ('inlet', 'outlet')]
        if {x[0] for x in selected} != {'inlet', 'outlet'}:
            raise ValueError('Native inlet and outlet zones required')
        ids = np.concatenate([np.arange(lo, hi + 1, dtype=np.int64) for _, lo, hi in selected])
        zones = np.concatenate([np.full(hi - lo + 1, name) for name, lo, hi in selected])
        coords = _section_values(mesh['nodes/coords'], np.arange(1, max(int(ds.attrs['maxId'][0]) for ds in mesh['nodes/coords'].values()) + 1))
        triangles = np.empty((len(ids), 3, 3), dtype=float)
        covered = np.zeros(len(ids), dtype=bool)
        for section in mesh['faces/nodes'].values():
            first, last = int(section.attrs['minId'][0]), int(section.attrs['maxId'][0])
            take = (ids >= first) & (ids <= last)
            if not take.any():
                continue
            local = ids[take] - first
            counts = section['nnodes'][...]
            if not np.all(counts[local] == 3):
                raise ValueError('Native boundary extractor requires triangular faces')
            starts = np.r_[0, np.cumsum(counts, dtype=np.int64)]
            raw = section['nodes'][...]
            nodeids = np.column_stack([raw[starts[local] + k] for k in range(3)])
            triangles[take] = coords[nodeids - 1]
            covered[take] = True
        if not covered.all():
            raise ValueError('Native boundary connectivity incomplete')
        owner_ids = _section_values(mesh['faces/c0'], ids).astype(np.int64)
        owners, owner_inverse = np.unique(owner_ids, return_inverse=True)
        owner_sums = np.zeros((len(owners), 3), dtype=float)
        owner_counts = np.zeros(len(owners), dtype=int)
        # This production mesh is tetrahedral: the average of its four face
        # centroids is exactly its volume centroid.  Match Fluent's derived
        # surface-field sampling rather than substitute boundary coordinates.
        adjacent = []
        for side in ('c0', 'c1'):
            for section in mesh['faces/' + side].values():
                cell_ids = section[...].astype(np.int64)
                selected_cells = np.isin(cell_ids, owners)
                face_ids = np.flatnonzero(selected_cells) + int(section.attrs['minId'][0])
                adjacent.append((face_ids, cell_ids[selected_cells]))
        for face_ids, cell_ids in adjacent:
            face_centers = np.empty((len(face_ids), 3), dtype=float)
            done = np.zeros(len(face_ids), bool)
            for section in mesh['faces/nodes'].values():
                first, last = int(section.attrs['minId'][0]), int(section.attrs['maxId'][0])
                take = (face_ids >= first) & (face_ids <= last)
                if not take.any():
                    continue
                local = face_ids[take] - first
                counts = section['nnodes'][...]
                if not np.all(counts[local] == 3):
                    raise ValueError('Derived field centroid reconstruction requires tetrahedra')
                starts = np.r_[0, np.cumsum(counts, dtype=np.int64)]
                raw = section['nodes'][...]
                node_ids = np.column_stack([raw[starts[local] + k] for k in range(3)])
                face_centers[take] = coords[node_ids - 1].mean(1)
                done[take] = True
            if not done.all():
                raise ValueError('Owner cell centroid connectivity incomplete')
            positions = np.searchsorted(owners, cell_ids)
            np.add.at(owner_sums, positions, face_centers)
            np.add.at(owner_counts, positions, 1)
        if not np.all(owner_counts == 4):
            raise ValueError('Native surface derived-field reconstruction requires four-face tetrahedra')
        owner_centers = (owner_sums / owner_counts[:, None])[owner_inverse]
    centers = triangles.mean(1)
    av = .5 * np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    # Native polygon orientation is normalized to outward from fluid.
    for zone, sign in (('inlet', -1.), ('outlet', 1.)):
        take = zones == zone
        flip = take & (av[:, 2] * sign < 0)
        av[flip] *= -1
    energy_centers = centers.copy()
    energy_centers[zones == 'outlet'] = owner_centers[zones == 'outlet']
    if geometry_only:
        return dict(centers_m=centers, area_vectors_m2=av, zone_names=zones,
                    energy_sample_centers_m=energy_centers, elevation_sample_centers_m=owner_centers)
    with h5py.File(sources['data'], 'r') as f:
        faces = f['results/1/phase-1/faces']
        values = {k: _section_values(faces['SV_' + k], ids) for k in ('P', 'U', 'V', 'W', 'FLUX')}
        cells = f['results/1/phase-1/cells']
        owner_values = {k: _section_values(cells['SV_' + k], owners)[owner_inverse] for k in ('P', 'U', 'V', 'W')}
    # Fluent's pressure-inlet total pressure is a boundary value; its outflow
    # derived total pressure is evaluated from the adjacent interior state.
    energy_pressure = values['P'].copy()
    energy_velocity = np.column_stack([values[k] for k in ('U', 'V', 'W')])
    out = zones == 'outlet'
    energy_pressure[out] = owner_values['P'][out]
    energy_velocity[out] = np.column_stack([owner_values[k] for k in ('U', 'V', 'W')])[out]
    return dict(face_id=ids, centers_m=centers, area_vectors_m2=av, zone_names=zones,
                energy_sample_centers_m=energy_centers, elevation_sample_centers_m=owner_centers,
                pressure_absolute_pa=values['P'] + float(op['operating_pressure_pa']),
                velocity_absolute_m_s=np.column_stack([values[k] for k in ('U', 'V', 'W')]),
                energy_pressure_absolute_pa=energy_pressure + float(op['operating_pressure_pa']),
                energy_velocity_absolute_m_s=energy_velocity,
                mass_flux_kg_s=values['FLUX'], operating_conditions=op,
                source_case_sha256=op['source_case_sha256'], source_data_sha256=op['source_data_sha256'])


def boundary_geometry(supervision):
    return {k: supervision[k] for k in ('centers_m', 'area_vectors_m2', 'zone_names', 'energy_sample_centers_m', 'elevation_sample_centers_m')}


def load_boundary_geometry(record, *, allow_final_test=False, cache_dir=None):
    """Cached checkpoint-bound geometry; no native solution field is opened.

    Development accepts TR only.  A frozen final evaluator may explicitly
    permit TE geometry using exactly the same unchanged extraction algorithm.
    """
    if record.get('split') != 'train' and not allow_final_test:
        raise ValueError('TE geometry requires the frozen final-evaluation flag')
    op = read_json(Path(record['dataset_folder']) / 'operating_conditions.json')
    cache_dir = Path(cache_dir or CAMPAIGN / 'training/boundary_geometry')
    path = cache_dir / (record['case_id'] + '_' + op['source_case_sha256'][:16] + '_v2.npz')
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k].copy() for k in data.files}
    geometry = native_boundary_supervision(record, geometry_only=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f, **geometry)
    os.replace(temporary, path)
    return geometry


def geometry_pressure_moment_weights(record, case, mask=None, *, allow_final_test=False):
    """Deployable geometry-only pressure functional; no native load is read."""
    if record.get('split') != 'train' and not allow_final_test:
        raise ValueError('TE geometry weights require frozen final evaluation')
    if mask is None:
        from SurrogateModeling import BladeFlowDataset
        mask = BladeFlowDataset([case], input_mode='both', pressure_reference='absolute')[0]['blade_mask'].numpy() > .5
    from SurrogateHydraulics import wall_pressure_moment_weights
    functionals = wall_pressure_moment_weights(case, np.asarray(mask, bool), verified_wall_geometry(record))
    return dict(weights_pa_to_nm=np.stack([functionals[name]['pressure_weights'] for name in ('blade', 'hub')]).astype(np.float32),
                gauge_offset_torque_nm=np.asarray([functionals[name]['gauge_offset_torque_nm'] for name in ('blade', 'hub')], dtype=np.float64),
                zone_names=['blade', 'rotating_hub'])


def pressure_moment_supervision(record, case, mask=None):
    """Training-only native pressure moments plus deployable pressure weights.

    The native targets are supplied only to this explicit supervision method.
    Prediction calls ``geometry_pressure_moment_weights`` and its own pressure.
    """
    if record.get('split') != 'train' or not record['case_id'].startswith('TR'):
        raise ValueError('Native pressure-moment supervision is restricted to TR training cases')
    folder = Path(record['dataset_folder'])
    op = read_json(folder / 'operating_conditions.json')
    audit_path = folder / 'wall_torque_verification.json'
    if not op.get('wall_torque_native_verified') or digest(audit_path) != op['wall_torque_verification_sha256']:
        raise ValueError('Native pressure moment supervision audit binding failed')
    audit = read_json(audit_path)
    if not audit.get('native_comparison', {}).get('passed'):
        raise ValueError('Native pressure moments failed saved-checkpoint verification')
    binding = dict(case_id=record['case_id'], n=int(case['n']), source_case_sha256=op['source_case_sha256'],
                    source_data_sha256=op['source_data_sha256'], wall_faces_sha256=op['wall_faces_sha256'],
                    wall_verification_sha256=op['wall_torque_verification_sha256'],
                    hydraulic_source_sha256=digest(ROOT / 'SurrogateHydraulics.py'),
                    grid_geometry={name:float(case[name]) for name in ('z0','h','rh','rs')},
                    label_version=case.get('label_version'))
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    cache = CAMPAIGN / 'training/wall_pressure_moment_supervision' / (record['case_id'] + '_' + key[:16] + '.npz')
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            result = {k: data[k].copy() for k in data.files}
        result['zone_names'] = result['zone_names'].tolist()
    else:
        result = geometry_pressure_moment_weights(record, case, mask)
        moments = audit['integration']['native_wall_moments']
        result['target_pressure_torque_nm'] = np.asarray([moments[name]['pressure'] for name in ('blade', 'hub')], dtype=np.float64)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix('.npz.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f, **result)
        os.replace(temporary, cache)
    result.update(source_binding=binding, cache_key=key)
    return result


def native_boundary_report(supervision):
    rho = float(supervision['operating_conditions']['rho_kg_m3'])
    g = float(supervision['operating_conditions']['g_m_s2'])
    p = supervision['energy_pressure_absolute_pa']
    v = supervision['energy_velocity_absolute_m_s']
    z = supervision['elevation_sample_centers_m'][:, 2]
    qface = supervision['mass_flux_kg_s'] / rho
    specific = p / (rho * g) + np.sum(v * v, 1) / (2 * g) + z
    zones = {}
    for name in ('inlet', 'outlet'):
        take = supervision['zone_names'] == name
        q = qface[take]
        zones[name] = dict(q_m3_s=float(q.sum()), energy_head_m=float(np.sum(q * specific[take]) / q.sum()),
                           area_m2=float(np.linalg.norm(supervision['area_vectors_m2'][take], axis=1).sum()))
    return dict(total_head_m=zones['outlet']['energy_head_m'] - zones['inlet']['energy_head_m'],
                zones=zones, mass_imbalance_ratio=abs(zones['inlet']['q_m3_s'] + zones['outlet']['q_m3_s']) / abs(zones['outlet']['q_m3_s']))


def evaluate_shared_grid(case, record, d=.003, boundary_faces=None, compute_wall=True):
    """Evaluate only the supplied fields; native labels are an isolated reference."""
    if record['split'] != 'train' or not record['case_id'].startswith('TR'):
        raise ValueError('Hydraulic development evaluation accepts TR cases only')
    from SurrogateHydraulics import FIELDS, boundary_face_reports
    fields = {k: np.asarray(case[k]) for k in FIELDS}
    if 'periodic_energy_flux_covariance_pa_m_s' in case:
        fields['ENERGY_FLUX_COVARIANCE_Z'] = np.asarray(case['periodic_energy_flux_covariance_pa_m_s'])
    if boundary_faces is None:
        boundary_faces = boundary_geometry(native_boundary_supervision(record))
    planes = boundary_face_reports(fields, case, boundary_faces)
    rho, g = float(case['rho']), float(case['g'])
    inlet, outlet = planes['inlet'], planes['outlet']
    h = (outlet['p_energy'] - inlet['p_energy'] + outlet['energy_covariance_pa'] - inlet['energy_covariance_pa']) / (rho * g) + (outlet['v2_energy'] - inlet['v2_energy']) / (2 * g) + outlet['z_energy'] - inlet['z_energy']
    result = dict(grid_n=int(case['n']), total_head_m=h, planes=planes,
                  flow_mismatch_ratio=abs(outlet['q'] / abs(float(case['qv'])) - 1),
                  mass_imbalance_ratio=abs(outlet['q'] - inlet['q']) / max(abs(outlet['q']), 1e-14))
    if compute_wall:
        from SurrogateHydraulics import rotating_wall_torques
        from SurrogateModeling import BladeFlowDataset
        mask = BladeFlowDataset([case], input_mode='both', pressure_reference='absolute')[0]['blade_mask'].numpy() > .5
        wall = rotating_wall_torques(fields, mask, case, wall_faces=verified_wall_geometry(record))
        result.update(wall=wall, driving_torque_n_m=wall['torque_drive_nm'], shaft_input_power_w=wall['p_shaft_w'],
                      hydraulic_efficiency=rho * g * abs(float(case['qv'])) * h / wall['p_shaft_w'] if wall['p_shaft_w'] > 0 else None)
    return result


def qualify_training_hydraulics(records, grids=(32, 64), *, output=None, compute_wall=True, cases_by_id=None):
    """Persist a train-only, resumable qualification with a sealed final gate."""
    from train_evaluate import load_cases
    output = Path(output or CAMPAIGN / 'training/hydraulic_qualification.json')
    for record in records:
        if record.get('split') != 'train' or not record['case_id'].startswith('TR'):
            raise ValueError('Qualification may open only the 20 TR training cases')
    source_identity = {name: digest(ROOT / name) for name in ('SurrogateHydraulics.py', 'SurrogateModelingData.py','FluentWallTorque.py')}
    source_identity['training_hydraulics.py'] = digest(__file__)
    inputs = {}
    for record in records:
        folder = Path(record['dataset_folder'])
        op = read_json(folder / 'operating_conditions.json')
        if digest(folder / 'flow_field.csv') != op['csv_sha256'] or digest(folder / 'wall_faces.npz') != op['wall_faces_sha256']:
            raise ValueError('Qualification CSV or wall geometry SHA binding changed')
        inputs[record['case_id']] = dict(csv_sha256=op['csv_sha256'], wall_faces_sha256=op['wall_faces_sha256'],
                                         source_case_sha256=op['source_case_sha256'], source_data_sha256=op['source_data_sha256'],
                                         geometry_sha256=record['geometry_sha256'])
    identity = hashlib.sha256(json.dumps(dict(cases=inputs, grids=list(grids), source=source_identity), sort_keys=True).encode()).hexdigest()
    previous = read_json(output) if output.is_file() else {}
    rows = previous.get('cases', []) if previous.get('qualification_identity') == identity else []
    document = dict(schema_version=3, state='running', qualification_identity=identity,
                    protocol='native_pressure_moment_supervision_v3',
                    test_accessed=False, source_sha256=source_identity, input_sha256=inputs,
                    definition='A native full-annulus signed energy and rotor wall report; B phase-mean fields plus separately supervised energy-flux covariance, conservative face sums and fixed Spalding wall closure; C must supply its own predicted fields and covariance',
                    thresholds=dict(head_relative=.05, rotor_torque_relative=.05, efficiency_relative=.05, flow_relative=.05, mass_imbalance=.05, native_face_head_relative=.0001),
                    cases=rows, passed=False, raw_grid_passed=False, supervision_qualified=False, final_evaluation_allowed=False,
                    full_training_coverage=len(records) == 20, recommended_grid=None)
    save_json(output, document)
    for record in records:
        row = next((r for r in rows if r['case_id'] == record['case_id']), None)
        if row is None:
            boundary = native_boundary_supervision(record)
            native_face = native_boundary_report(boundary)
            audit = read_json(Path(record['dataset_folder']) / 'wall_torque_verification.json')['integration']
            op = boundary['operating_conditions']
            native_head = audit['p_hydraulic_w'] / (float(op['rho_kg_m3']) * float(op['g_m_s2']) * float(op['qv_m3_s']))
            row = dict(case_id=record['case_id'], native_head_m=native_head,
                       native_efficiency=audit['eta_h'], native_torque_n_m=audit['torque_drive_nm'],
                       native_face_head_relative_error=abs(native_face['total_head_m'] / native_head - 1),
                       source_case_sha256=op['source_case_sha256'], source_data_sha256=op['source_data_sha256'], grids=[])
            rows.append(row)
            save_json(output, document)
        geometry = load_boundary_geometry(record)
        for n in grids:
            if any(result['grid_n'] == n for result in row['grids']):
                continue
            started = time.perf_counter()
            case = cases_by_id[record['case_id']] if cases_by_id is not None else load_cases([record], n)[0]
            if int(case['n']) != int(n):
                raise ValueError('Cached qualification case resolution differs from requested grid')
            case['wall_stress_model'] = 'sst_spalding'
            report = evaluate_shared_grid(case, record, boundary_faces=geometry, compute_wall=compute_wall)
            report['head_relative_error'] = abs(report['total_head_m'] / row['native_head_m'] - 1)
            if compute_wall:
                report['torque_relative_error'] = abs(report['driving_torque_n_m'] / row['native_torque_n_m'] - 1)
                report['efficiency_relative_error'] = abs(report['hydraulic_efficiency'] / row['native_efficiency'] - 1) if report['hydraulic_efficiency'] is not None else 1e100
                supervision=pressure_moment_supervision(record,case)
                pressure=np.asarray(case['P'],dtype=np.float64)
                linear=np.sum(np.asarray(supervision['weights_pa_to_nm'],dtype=np.float64)*pressure[None],axis=(1,2,3))+supervision['gauge_offset_torque_nm']
                actual=np.asarray([report['wall']['native_wall_moments'][name]['pressure'] for name in ('blade','hub')])
                report['pressure_functional_absolute_error_nm']=float(np.max(np.abs(linear-actual)))
                report['native_pressure_supervision_binding']=supervision['source_binding']
            report['supervised_route_passed']=bool(compute_wall and row['native_face_head_relative_error']<=.0001
                and report.get('pressure_functional_absolute_error_nm',1e100)<=1e-5
                and all(report[key]<=.05 for key in ('head_relative_error','flow_mismatch_ratio','mass_imbalance_ratio')))
            report['passed'] = bool(compute_wall and row['native_face_head_relative_error'] <= .0001
                                    and all(report[key] <= .05 for key in ('head_relative_error', 'torque_relative_error', 'efficiency_relative_error', 'flow_mismatch_ratio', 'mass_imbalance_ratio')))
            report['wall_seconds'] = time.perf_counter() - started
            row['grids'].append(report)
            print(json.dumps(dict(case_id=record['case_id'], grid_n=n, passed=report['passed'], head_relative_error=report['head_relative_error'], torque_relative_error=report.get('torque_relative_error'), efficiency_relative_error=report.get('efficiency_relative_error'), wall_seconds=report['wall_seconds'])), flush=True)
            save_json(output, document)
            del case
    candidates = [n for n in grids if len(rows) == len(records) and all(any(x['grid_n'] == n and x['passed'] for x in r['grids']) for r in rows)]
    supervised=[n for n in grids if len(rows)==len(records) and all(any(x['grid_n']==n and x.get('supervised_route_passed') for x in r['grids']) for r in rows)]
    document.update(state='complete', passed=bool(candidates),raw_grid_passed=bool(candidates),
                    supervision_qualified=bool(supervised),
                    recommended_grid=min(supervised or candidates) if supervised or candidates else None,
                    final_evaluation_allowed=bool(supervised or candidates) and len(records) == 20,
                    training_search_allowed=True,
                    interpretation='Raw B bias is retained. The supervised route qualifies the geometry pressure functional, native pressure labels and energy/flow reconstruction; C must separately meet the frozen native hydraulic validation targets before final test access.')
    save_json(output, document)
    return document


def qualification_from_cached_cases(cases, records, *, output=None):
    """Reuse training's memory-mapped preprocessing, without reinterpolation."""
    if len(cases) != len(records) or not cases:
        raise ValueError('Cases and records must be aligned and nonempty')
    grids = {int(case['n']) for case in cases}
    if len(grids) != 1:
        raise ValueError('One frozen model grid is required per qualification')
    return qualify_training_hydraulics(records, grids=tuple(grids), output=output,
                                       cases_by_id={record['case_id']: case for case, record in zip(cases, records)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', default=['TR01', 'TR08', 'TR17', 'TR20'])
    parser.add_argument('--grids', nargs='+', type=int, default=[32, 64])
    parser.add_argument('--output', type=Path, default=CAMPAIGN / 'training/hydraulic_qualification.json')
    parser.add_argument('--native-only', action='store_true')
    parser.add_argument('--skip-wall', action='store_true')
    parser.add_argument('--periodic', action='store_true', help='Qualify full-annulus phase mean and energy covariance using the shared training cache')
    args = parser.parse_args()
    if args.periodic:
        qualify_training_hydraulics(training_records(case_ids=args.cases), args.grids, output=args.output, compute_wall=not args.skip_wall)
        return
    rows = []
    for record in training_records(case_ids=args.cases):
        boundary = native_boundary_supervision(record)
        result = native_boundary_report(boundary)
        audit = read_json(Path(record['dataset_folder']) / 'wall_torque_verification.json')
        native = audit['integration']
        expected = native['p_hydraulic_w'] / (float(boundary['operating_conditions']['rho_kg_m3']) * float(boundary['operating_conditions']['g_m_s2']) * float(boundary['operating_conditions']['qv_m3_s']))
        row = dict(case_id=record['case_id'], native_head_m=expected, native_face_report=result,
                   native_face_head_relative_error=abs(result['total_head_m'] / expected - 1))
        if not args.native_only:
            from SurrogateModelingData import make_supervised_simulation_case
            row['grids'] = []
            for n in args.grids:
                case = make_supervised_simulation_case(record['dataset_folder'], n=n, csv_path=record['dataset_folder'] / 'flow_field.csv', interpolation_chunk_size=50000)
                report = evaluate_shared_grid(case, record, boundary_faces=boundary_geometry(boundary), compute_wall=not args.skip_wall)
                report['head_relative_error'] = abs(report['total_head_m'] / expected - 1)
                if report.get('hydraulic_efficiency') is not None:
                    report['efficiency_relative_error'] = abs(report['hydraulic_efficiency'] / native['eta_h'] - 1)
                row['grids'].append(report)
                print(json.dumps(dict(case_id=record['case_id'], grid_n=n, shared_head=report['total_head_m'], native_head=expected, head_relative_error=report['head_relative_error'], flow_mismatch=report['flow_mismatch_ratio'])), flush=True)
                del case
        rows.append(row)
        print(json.dumps(row), flush=True)
        save_json(args.output, dict(schema_version=1, state='native_diagnostic', test_accessed=False, cases=rows, passed=False))


if __name__ == '__main__':
    main()
