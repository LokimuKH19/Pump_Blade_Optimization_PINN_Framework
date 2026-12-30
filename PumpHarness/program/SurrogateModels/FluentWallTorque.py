"""Rotating-wall torque and power using Fluent's finite-volume face expression.

Normals point from solid into fluid. Pressure traction on solid is -p*n;
viscous traction on solid is tau_wall. Fluent 2020R2 HDF5 SV_WALL_SHEAR
stores the opposite, already area-integrated force (N), as verified against
its native Moments table. The public integrator accepts force on solid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Mapping

import h5py
import numpy as np

VERSION = 'fluent_rotating_wall_face_integral_v1'
ROTATING_ZONES = ('blade', 'hub')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def integrate_rotating_walls(centers_m, area_vectors_m2, pressure_pa,
                             viscous_force_on_solid_n, zone_names, *,
                             omega_rad_s, origin_xyz_m=(0., 0., 0.),
                             rotating_zones=ROTATING_ZONES,
                             hydraulic_power_w=None):
    """Sum r cross (-p*dA + dF_viscous) on blade AND rotating hub.

    For a surrogate, pass predicted pressure and reconstructed/predicted wall
    traction times face area. For native CFD, pass its saved face quantities.
    A stationary shroud is reported separately and excluded from rotor power.
    """
    centers = np.asarray(centers_m, dtype=np.float64)
    areas = np.asarray(area_vectors_m2, dtype=np.float64)
    p = np.asarray(pressure_pa, dtype=np.float64)
    viscous = np.asarray(viscous_force_on_solid_n, dtype=np.float64)
    names = np.asarray(zone_names, dtype=str)
    count = len(centers)
    if centers.shape != (count, 3) or areas.shape != centers.shape or viscous.shape != centers.shape or p.shape != (count,) or names.shape != (count,):
        raise ValueError('Wall face arrays must be aligned N-by-3 vectors and N scalars')
    if not count or not all(np.all(np.isfinite(x)) for x in (centers, areas, p, viscous)):
        raise ValueError('Wall face arrays must contain finite physical values')
    if not math.isfinite(float(omega_rad_s)):
        raise ValueError('Signed omega must be finite')
    origin = np.asarray(origin_xyz_m, dtype=np.float64)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError('Moment center must be a finite three-vector')
    if np.any(np.linalg.norm(areas, axis=1) <= 0):
        raise ValueError('Wall face areas must be positive')
    missing = set(rotating_zones)-set(names)
    if missing:
        raise ValueError('Missing rotating-wall faces: '+', '.join(sorted(missing)))
    arms = centers-origin
    pressure_force = -p[:, None]*areas
    mp = np.cross(arms, pressure_force)[:, 2]
    mv = np.cross(arms, viscous)[:, 2]
    walls = {}
    for name in dict.fromkeys(names.tolist()):
        take = names == name
        tp, tv = float(mp[take].sum()), float(mv[take].sum())
        walls[name] = dict(pressure=tp, viscous=tv, total=tp+tv,
                           face_count=int(take.sum()), area_m2=float(np.linalg.norm(areas[take], axis=1).sum()),
                           included_in_rotor=name in rotating_zones)
    tp = sum(walls[name]['pressure'] for name in rotating_zones)
    tv = sum(walls[name]['viscous'] for name in rotating_zones)
    drive = -(tp+tv)
    power = float(omega_rad_s)*drive
    eta = None
    if hydraulic_power_w is not None:
        if not math.isfinite(float(hydraulic_power_w)):
            raise ValueError('Hydraulic power must be finite when supplied')
        if power > 0:
            eta = float(hydraulic_power_w)/power
    return dict(version=VERSION, moment_axis_xyz=[0,0,1], moment_center_xyz_m=origin.tolist(),
                rotating_zones=list(rotating_zones), stationary_zones_excluded=[z for z in walls if z not in rotating_zones],
                native_wall_moments=walls, torque_pressure_fluid_on_rotor_nm=tp,
                torque_viscous_fluid_on_rotor_nm=tv, torque_fluid_on_rotor_nm=tp+tv,
                torque_drive_nm=drive, omega_rad_s=float(omega_rad_s), p_shaft_w=power,
                p_hydraulic_w=None if hydraulic_power_w is None else float(hydraulic_power_w), eta_h=eta,
                expression='T_fluid=sum_rotating_faces((x-origin) cross (-p*dA + dF_viscous))_z; T_drive=-T_fluid; P_shaft=omega*T_drive')


def _section_values(group, ids):
    """Read global 1-based entity IDs from Fluent HDF5 section attributes."""
    ids = np.asarray(ids, dtype=np.int64)
    result, covered = None, np.zeros(len(ids), dtype=bool)
    for ds in group.values():
        if not isinstance(ds, h5py.Dataset):
            continue
        first, last = int(ds.attrs['minId'][0]), int(ds.attrs['maxId'][0])
        take = (ids >= first) & (ids <= last)
        if not take.any():
            continue
        if result is None:
            result = np.empty((len(ids), *ds.shape[1:]), dtype=ds.dtype)
        # Entity arrays are small wall sets; sorted fancy indices are supported.
        order = np.flatnonzero(take)
        local = ids[order]-first
        sort = np.argsort(local)
        values = ds[local[sort]]
        result[order[sort]] = values
        covered[take] = True
    if result is None or not covered.all():
        raise ValueError(f'HDF5 field has {int((~covered).sum())} uncovered requested entity IDs')
    return result


def read_native_wall_faces(case_file, data_file, zones=('blade','hub','shroud')):
    """Extract actual triangular boundary faces, pressures and viscous forces."""
    with h5py.File(case_file, 'r') as f:
        mesh = f['meshes/1']
        settings = bytes(f['settings/Rampant Variables'][0]).decode('utf-8')
        pressure_setting = re.search(r'^\(operating-pressure\s+([-+0-9.eE]+)\)',settings,re.M)
        if not pressure_setting:
            raise ValueError('Saved native operating pressure is required to bind absolute/gauge pressure')
        operating_pressure = float(pressure_setting[1])
        topology = mesh['faces/zoneTopology']
        names = bytes(topology['name'][0]).decode('utf-8').split(';')
        tables = list(zip(names, topology['id'][...], topology['minId'][...], topology['maxId'][...]))
        selected = [(name, int(zid), int(lo), int(hi)) for name,zid,lo,hi in tables if name in zones]
        if set(zones)-{t[0] for t in selected}:
            raise ValueError('Requested wall zone missing from native mesh')
        ids = np.concatenate([np.arange(lo, hi+1, dtype=np.int64) for _,_,lo,hi in selected])
        zone_names = np.concatenate([np.full(hi-lo+1, name) for name,_,lo,hi in selected])
        zone_ids = np.concatenate([np.full(hi-lo+1, zid) for _,zid,lo,hi in selected])
        coords = _section_values(mesh['nodes/coords'], np.arange(1, int(max(ds.attrs['maxId'][0] for ds in mesh['nodes/coords'].values()))+1))
        triangles = np.empty((len(ids),3,3), dtype=float)
        done = np.zeros(len(ids), dtype=bool)
        for section in mesh['faces/nodes'].values():
            first, last = int(section.attrs['minId'][0]), int(section.attrs['maxId'][0])
            take = (ids >= first) & (ids <= last)
            if not take.any():
                continue
            local = ids[take]-first
            nnodes = section['nnodes'][...]
            if not np.all(nnodes[local] == 3):
                raise ValueError('Current verified native face integration supports triangular faces')
            starts = np.concatenate(([0],np.cumsum(nnodes, dtype=np.int64)))
            raw = section['nodes'][...]
            nodeids = np.column_stack([raw[starts[local]+k] for k in range(3)])
            triangles[take] = coords[nodeids-1]
            done[take] = True
        if not done.all():
            raise ValueError('Native face connectivity is incomplete')
    centers = triangles.mean(axis=1)
    av = .5*np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    area = np.linalg.norm(av,axis=1)
    with h5py.File(data_file, 'r') as f:
        faces = f['results/1/phase-1/faces']
        pressure = _section_values(faces['SV_P'],ids)
        raw_shear = _section_values(faces['SV_WALL_SHEAR'],ids)
    return dict(face_id=ids, zone_id=zone_ids, zone_names=zone_names,
                centers_m=centers, area_vectors_m2=av,triangles_m=triangles, pressure_gauge_pa=pressure,
                pressure_absolute_pa=pressure+operating_pressure,
                operating_pressure_pa=np.asarray(operating_pressure),
                viscous_force_on_solid_n=-raw_shear,
                wall_shear_on_solid_pa=-raw_shear/area[:,None])


def compare_native(integrated, reference, *, absolute_tolerance_nm=1e-7, relative_tolerance=1e-6):
    """Check every wall contribution, then signed total torque, power and eta."""
    rows = []
    native = reference.get('native_wall_moments',{})
    for name, record in integrated['native_wall_moments'].items():
        for component in ('pressure','viscous','total'):
            if name not in native or component not in native[name]:
                raise ValueError(f'Native moment comparison is missing {name}/{component}')
            actual, expected = record[component], native[name][component]
            error = actual-expected
            limit = max(absolute_tolerance_nm,relative_tolerance*abs(expected))
            rows.append(dict(wall=name, component=component, reconstructed=actual, native=expected,
                             absolute_error=abs(error), comparison_limit=limit, passed=abs(error)<=limit))
    aggregate = {}
    for key in ('torque_drive_nm','p_shaft_w','eta_h'):
        actual, expected = integrated.get(key), reference.get(key)
        if expected is None or actual is None:
            aggregate[key] = dict(reconstructed=actual,native=expected,passed=actual is None and expected is None)
            continue
        limit=max(absolute_tolerance_nm,relative_tolerance*abs(expected))
        aggregate[key]=dict(reconstructed=actual,native=expected,absolute_error=abs(actual-expected),
                            comparison_limit=limit,passed=abs(actual-expected)<=limit)
    return dict(passed=all(r['passed'] for r in rows) and all(r['passed'] for r in aggregate.values()),
                wall_contributions=rows, aggregate=aggregate,
                tolerance=dict(absolute=absolute_tolerance_nm,relative=relative_tolerance),
                scope='Same saved Fluent checkpoint and actual boundary faces; native printed precision determines comparison tolerance')


def export_committed_case(case_folder, output_dir=None, *, include_shroud=True):
    """Export a committed, hash-verified checkpoint without changing Fluent."""
    case_folder = Path(case_folder).resolve()
    state = json.loads((case_folder/'cfd/runner_state.json').read_text(encoding='utf-8'))
    cp, work = state['active_checkpoint'], Path(state['work'])
    source = {kind:work/cp[kind] for kind in ('case','data')}
    for kind,p in source.items():
        if digest(p) != cp[kind+'_sha256']:
            raise ValueError('Committed native source changed before wall extraction: '+kind)
    matching = [r for r in state['history'] if r['iteration']==cp['iteration']]
    if len(matching)!=1:
        raise ValueError('Exactly one native report must match the committed iteration')
    reference = matching[0]
    walls = read_native_wall_faces(source['case'],source['data'],
                                   ('blade','hub','shroud') if include_shroud else ROTATING_ZONES)
    integrated = integrate_rotating_walls(walls['centers_m'],walls['area_vectors_m2'],walls['pressure_gauge_pa'],
                walls['viscous_force_on_solid_n'],walls['zone_names'],omega_rad_s=reference['omega_rad_s'],
                origin_xyz_m=reference.get('rotation_origin_xyz_m',(0,0,0)),hydraulic_power_w=reference['p_hydraulic_w'])
    comparison = compare_native(integrated,reference)
    for kind,p in source.items():
        if digest(p) != cp[kind+'_sha256']:
            raise ValueError('Committed native source changed during wall extraction: '+kind)
    if not comparison['passed']:
        raise ValueError('Independent wall integral did not reproduce native Fluent: '+json.dumps(comparison))
    out = Path(output_dir) if output_dir else case_folder/'dataset'
    out.mkdir(parents=True,exist_ok=True)
    destination=out/'wall_faces.npz'
    tmp=destination.with_name(destination.name+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**walls)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,destination)
    record=dict(version=VERSION, native_iteration=cp['iteration'],source_case=str(source['case']),source_data=str(source['data']),
                source_case_sha256=cp['case_sha256'],source_data_sha256=cp['data_sha256'],
                wall_faces_sha256=digest(destination),geometry_sha256=state['identity']['geometry_sha256'],
                pressure_basis='Fluent saved gauge pressure SV_P',
                operating_pressure_pa=float(walls['operating_pressure_pa']),
                shear_source='-SV_WALL_SHEAR is the area-integrated viscous force on solid in N',
                normal_convention='solid_into_fluid',integration=integrated,native_comparison=comparison,
                wall_face_count=len(walls['face_id']))
    save_json(out/'wall_torque_verification.json',record)
    return record


def self_test():
    # Two rotating zones plus a stationary wall: pressure and viscous moments
    # are independently nonzero; shaft power preserves the clockwise sign.
    x=np.array([[2.,0,0],[0,3.,0],[1.,0,0]])
    a=np.array([[0,2.,0],[1.,0,0],[0,5.,0]])
    p=np.array([3.,7.,11.])
    v=np.array([[0,4.,0],[6.,0,0],[0,100.,0]])
    r=integrate_rotating_walls(x,a,p,v,['blade','hub','shroud'],omega_rad_s=-2.,hydraulic_power_w=5.)
    assert r['torque_pressure_fluid_on_rotor_nm']==9.
    assert r['torque_viscous_fluid_on_rotor_nm']==-10.
    assert r['torque_drive_nm']==1. and r['p_shaft_w']==-2. and r['eta_h'] is None
    translated=integrate_rotating_walls(x+[10,20,30],a,p,v,['blade','hub','shroud'],omega_rad_s=-2.,origin_xyz_m=[10,20,30])
    assert translated['torque_drive_nm']==r['torque_drive_nm']
    r=integrate_rotating_walls(x,a,p,-v,['blade','hub','shroud'],omega_rad_s=-2.,hydraulic_power_w=5.)
    assert r['p_shaft_w']==38. and r['eta_h']==5./38.
    print('Independent rotating-wall integration: sign, zone membership, origin and power tests passed.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test()
    if args.case:
        r=export_committed_case(args.case,args.output_dir)
        print(json.dumps({k:r[k] for k in ('native_iteration','wall_face_count','integration','native_comparison')},ensure_ascii=False,indent=2))
    if not args.self_test and not args.case:
        p.error('Supply --case or --self-test')


if __name__=='__main__':
    main()
