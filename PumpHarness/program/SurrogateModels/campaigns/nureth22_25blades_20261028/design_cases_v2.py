"""Frozen candidate DOE covering original CQ and final MIN_MIXED geometry.

Four physically related factors span 35 blade parameters. Sixteen training
vertices form a multi-affine design box; five test geometries have explicit
strictly positive convex weights in the actual 35-dimensional parameter space.
This script only prepares/checks design_plan_v2.json. It never materializes CFD
inputs, modifies the active manifest or starts CAD, meshing, training or Fluent.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from BladeSOP.config import validate_blade

ORIGINAL = PROJECT.parent/'BladeOptimizerLFR/CQ_20260514_115826_SIMULATION_210rpm_RATED_20260912/blade_params.json'
FINAL = PROJECT.parent/'BladeOptimizerLFR/CQ_MIN_MIXED_20261004/blade_params.json'
OP = dict(rpm=210, outlet_flow_m3_s=0.00616069352112676, rho=10650,
          mu=.0016, gravity=9.8, cad_scale=1000, max_iterations=8000)
AMPLITUDES = dict(thickness_relative=.12, camber_front_back=.065,
                  thickness_profile=[.070, .035, -.050])
PATHS = [f'blade_layers[{i}].{name}' for i in range(5)
         for name in ('h_max', 't_max', 'camber_ctrl[1]', 'camber_ctrl[2]',
                      'thickness_knots.t[1]', 'thickness_knots.t[2]', 'thickness_knots.t[3]')]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def shape_hash(value):
    return hashlib.sha256(canonical({k: value[k] for k in ('global_parameters', 'blade_layers')})).hexdigest()


def vector(document):
    return [v for layer in document['blade_layers']
            for v in (layer['h_max'], layer['t_max'], *layer['camber_ctrl'][1:3],
                      *layer['thickness_knots']['t'][1:4])]


def from_latent(original, final, coordinate):
    a, b, c, d = map(float, coordinate)
    lam = .5+.6*a
    # This form preserves exact original/final values at lambda=0 and 1.
    mix = lambda x, y: (1-lam)*x+lam*y
    result = deepcopy(original)
    result.pop('generation_info', None)
    for dst, first, last in zip(result['blade_layers'], original['blade_layers'], final['blade_layers']):
        dst['h_max'] = mix(first['h_max'], last['h_max'])
        dst['t_max'] = mix(first['t_max'], last['t_max'])*(1+AMPLITUDES['thickness_relative']*b)
        for j, sign in ((1, 1), (2, -1)):
            dst['camber_ctrl'][j] = mix(first['camber_ctrl'][j], last['camber_ctrl'][j])+sign*AMPLITUDES['camber_front_back']*c
        for j, delta in enumerate(AMPLITUDES['thickness_profile'], 1):
            dst['thickness_knots']['t'][j] = mix(first['thickness_knots']['t'][j], last['thickness_knots']['t'][j])+delta*d
    return result


def check_surface(p):
    """Same sampled cylindrical surface formulas as BladeGeneratorCAD.BladeVoid."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator, CubicSpline
    g, layers = p['global_parameters'], p['blade_layers']
    span, xi = np.linspace(0, 1, 81), np.linspace(0, 1, 401)
    stations = np.linspace(0, 1, 5)
    interp = lambda values: PchipInterpolator(stations, values)(span)
    h = interp([r['h_max'] for r in layers])
    t = interp([r['t_max'] for r in layers])
    theta0 = interp([r['theta0'] for r in layers])
    camber = [interp([r['camber_ctrl'][j] for r in layers]) for j in range(4)]
    gamma = sum(math.comb(3, j)*xi[None, :]**j*(1-xi[None, :])**(3-j)*camber[j][:, None] for j in range(4))
    gamma /= np.maximum(gamma.max(axis=1, keepdims=True), 1e-12)
    knots = np.stack([interp([r['thickness_knots']['t'][j] for r in layers]) for j in range(5)], axis=1)
    # The existing implementation uses the root layer's chordwise knot x.
    tau = np.stack([np.maximum(CubicSpline(layers[0]['thickness_knots']['x'], row)(xi), 0) for row in knots])
    tau /= np.maximum(tau.max(axis=1, keepdims=True), 1e-12)
    center = .5*(g['passage_height_H1']-g['blade_height_H'])+xi[None, :]*g['blade_height_H']-h[:, None]*gamma
    lower, upper = center-t[:, None]*tau, center+t[:, None]*tau
    theta_margin = g['sector_angle_rad']-max(theta0)-g['Theta']
    gap = float((2*t[:, None]*tau)[:, 1:-1].min())
    if lower.min() < -1e-10 or upper.max() > g['passage_height_H1']+1e-10 or gap <= 0 or theta_margin <= 0:
        raise ValueError('Sampled blade clearance/thickness check failed')
    return dict(status='passed', span_chord_samples=[81, 401], sampled_z_min_m=float(lower.min()),
                sampled_z_max_m=float(upper.max()), axial_outlet_clearance_m=float(g['passage_height_H1']-upper.max()),
                minimum_sector_angular_clearance_rad=float(theta_margin),
                minimum_interior_full_thickness_m=gap,
                scope='sampled positive thickness and flow-passage clearance; OCCT checks pending')


def weights(coordinate, corners):
    return [math.prod((1+s*t)/2 for s, t in zip(corner, coordinate)) for corner in corners]


def read_sources():
    original, final = [json.loads(p.read_text(encoding='utf-8')) for p in (ORIGINAL, FINAL)]
    for row in (original, final):
        row.pop('generation_info', None)
        _, edits, errors = validate_blade(row, correct=False)
        if edits or errors:
            raise ValueError('A source geometry requires parameter correction')
    if original['global_parameters'] != final['global_parameters']:
        raise ValueError('Source global flow-passage dimensions differ')
    for a, b in zip(original['blade_layers'], final['blade_layers']):
        if a['theta0'] != b['theta0'] or a['thickness_knots']['x'] != b['thickness_knots']['x']:
            raise ValueError('Source fixed theta0/thickness knot positions differ')
    return original, final


def make_plan():
    import numpy as np
    original, final = read_sources()
    corners = [list(v) for v in product((-1., 1.), repeat=4)]
    train = corners+[[-5/6, 0., 0., 0.], [5/6, 0., 0., 0.], [0., 0., 0., 0.], [-5/12, 0., 0., 0.]]
    test = [[-.50, -.45, .35, -.35], [-.25, .45, -.35, .40],
            [.25, -.35, -.40, .30], [.50, .30, .40, -.40], [.10, -.15, .10, .20]]
    cases = []
    for split, coordinates in [('train', train), ('test', test)]:
        for index, latent in enumerate(coordinates, 1):
            cid = ('TR' if split=='train' else 'TE')+f'{index:02d}'
            p = from_latent(original, final, latent)
            _, edits, errors = validate_blade(p, correct=False)
            if edits or errors:
                raise ValueError(f'{cid} needs parameter correction: {edits}, {errors}')
            row = dict(case_id=cid, split=split, latent=latent, morph_lambda=.5+.6*latent[0],
                       blade_params=p, geometry_sha256=shape_hash(p),
                       parameter_vector_35=vector(p), parameter_validation='passed_without_correction',
                       surface_preflight=check_surface(p), cad_mesh_CFD_status='not_started')
            if cid=='TR17':
                row['anchor'] = 'original_CQ_exact_geometry'
                row['potential_reuse_case'] = str(HERE/'cases/TR17')
                row['reuse_conditions'] = 'exact shape/mesh/operating-point binding, final accepted CFD and native-wall verification'
            if cid=='TR18':
                row['anchor'] = 'final_MIN_MIXED_exact_geometry'
                row['prior_evidence'] = str(FINAL.parent/'engineering_estimate_dataset')
                row['prior_evidence_scope'] = 'historical engineering estimate; new campaign requires its own uniform numerical and wall verification'
            if split=='test':
                w = weights(latent, corners)
                row['interpolation_proof'] = dict(training_ids=[f'TR{i:02d}' for i in range(1, 17)],
                                                   convex_weights=w, minimum_weight=min(w), sum_weights=sum(w),
                                                   target_space='all 35 actual shape parameters',
                                                   reason='multi-affine mapping exactly reproduced by tensor-product vertex weights')
            cases.append(row)
    corner_vectors = np.array([r['parameter_vector_35'] for r in cases[:16]])
    ranges = [dict(path=path, original=float(vector(original)[i]), final_MIN_MIXED=float(vector(final)[i]),
                   domain_min=float(corner_vectors[:, i].min()), domain_max=float(corner_vectors[:, i].max()))
              for i, path in enumerate(PATHS)]
    plan = dict(schema_version=2, design_id='nureth22_25blades_20261028_v2',
                lifecycle='prepared_only_not_active_not_materialized',
                purpose='Learn a geometry-to-flow surrogate covering the original and final optimized blade at the fixed new operating point',
                counts=dict(train=20, test=5, total=25), fixed_operating_point=OP,
                source_original=dict(path=str(ORIGINAL), file_sha256=hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), geometry_sha256=shape_hash(original)),
                source_final=dict(path=str(FINAL), file_sha256=hashlib.sha256(FINAL.read_bytes()).hexdigest(), geometry_sha256=shape_hash(final)),
                source_original_blade_params=original, source_final_blade_params=final,
                factor_order=['morph_original_to_final', 'thickness_amplitude', 'camber_front_back', 'thickness_profile'],
                amplitudes=AMPLITUDES,
                mapping=dict(type='multi-affine, polynomial degree <=1 in each of a,b,c,d',
                             A='lambda = 0.5 + 0.6*a, so lambda spans [-0.1,1.1]',
                             B='t_max = interpolated_t_max * (1 + 0.12*b)',
                             C='camber_ctrl[1] += 0.065*c, camber_ctrl[2] -= 0.065*c',
                             D='thickness_knots.t[1:4] += [0.070,0.035,-0.050]*d',
                             other_shape_parameters='35 variables first interpolate between exact source values; remaining geometry parameters fixed',
                             interpolation_identity='p(a,b,c,d) = sum_vertex product_j((1+vertex_j*coordinate_j)/2) * p(vertex)'),
                parameter_paths_35=PATHS, actual_parameter_domain_ranges=ranges,
                split_policy=dict(group_by='geometry_sha256', test_role='final sealed geometry interpolation evaluation',
                                  model_selection='train-only inner validation or fixed-budget selection',
                                  independent_parameter_count=35, intrinsic_design_dimension=4,
                                  affine_hull_dimension_of_vertices=int(np.linalg.matrix_rank(corner_vectors-corner_vectors.mean(axis=0)))),
                case_order=[r['case_id'] for r in cases], cases=cases,
                notes=[
                    'TR17 matches the active original-CQ geometry exactly; its accepted current CFD may be reused after identity checks.',
                    'TR18 matches the final MIN_MIXED geometry exactly, addressing the v1 coverage gap.',
                    'All 16 training vertices, four interior training anchors and five strictly internal test shapes are unique.',
                    'A four-dimensional correlated family changes 35 variables; it does not sample 35 independent dimensions.',
                    'Raw parameter convex-hull containment does not imply linearity of surface interpolation, flow physics or surrogate error.',
                    'No active manifest, input folder, case, FormalDataset, CAD, mesh or CFD has been changed by this preparation.',
                ])
    plan['validation'] = verify_plan(plan)
    return plan


def verify_plan(plan):
    import numpy as np
    rows = plan['cases']
    assert len(rows)==25 and sum(r['split']=='train' for r in rows)==20 and sum(r['split']=='test' for r in rows)==5
    assert len({r['case_id'] for r in rows})==25 and len({shape_hash(r['blade_params']) for r in rows})==25
    by_id = {r['case_id']: r for r in rows}
    original, final = plan['source_original_blade_params'], plan['source_final_blade_params']
    assert by_id['TR17']['blade_params']==original
    assert by_id['TR18']['blade_params']==final
    errors = []
    for row in rows:
        assert row['geometry_sha256']==shape_hash(row['blade_params'])
        assert row['parameter_vector_35']==vector(row['blade_params'])
        _, edits, bad = validate_blade(row['blade_params'], False)
        assert not edits and not bad
        check_surface(row['blade_params'])
        if row['split']=='test':
            proof = row['interpolation_proof']
            w = np.array(proof['convex_weights'])
            vertices = [by_id[c] for c in proof['training_ids']]
            assert w.min()>0 and abs(w.sum()-1)<1e-12
            assert np.allclose(w @ np.array([r['latent'] for r in vertices]), row['latent'], atol=1e-12)
            residual = float(np.max(np.abs(w @ np.array([vector(r['blade_params']) for r in vertices])-vector(row['blade_params']))))
            assert residual < 1e-12
            errors.append(residual)
    changed = np.ptp(np.array([r['parameter_vector_35'] for r in rows[:16]]), axis=0)>0
    assert int(changed.sum())==35
    # A small interior grid supplements vertex checks for nonlinear PCHIP surface
    # interpolation. It is a geometry preflight, separate from the 25 CFD cases.
    extra_surface_checks = 0
    for latent in product((-.5, 0., .5), repeat=4):
        check_surface(from_latent(original, final, latent))
        extra_surface_checks += 1
    return dict(unique_geometries=25, train=20, test=5, actual_varying_parameters=35,
                original_anchor_exact=True, final_anchor_exact=True,
                strictly_internal_test_convex_proofs=5,
                maximum_35_parameter_reconstruction_error=max(errors),
                sampled_surface_case_checks_passed=25,
                additional_interior_surface_checks_passed=extra_surface_checks,
                minimum_case_sampled_z_m=min(r['surface_preflight']['sampled_z_min_m'] for r in rows),
                remaining_validation='per-case OCCT/CAD legality, native mesh, accepted CFD and native wall-torque verification',
                active_campaign_mutated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-plan', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = HERE/'design_plan_v2.json'
    if args.write_plan:
        plan = make_plan()
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=plan:
            raise FileExistsError('A different v2 plan is frozen; preserve and version the design explicitly')
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    else:
        plan = json.loads(path.read_text(encoding='utf-8'))
    print(json.dumps(verify_plan(plan), ensure_ascii=False, indent=2))


if __name__=='__main__':
    main()
