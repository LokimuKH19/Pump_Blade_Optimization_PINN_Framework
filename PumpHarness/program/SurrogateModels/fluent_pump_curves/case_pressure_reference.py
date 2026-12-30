"""Read the pressure representation actually saved in a native Fluent case."""
import re
import h5py


def read_solver_numerics(path):
    with h5py.File(path, 'r') as f:
        text = bytes(f['settings/Rampant Variables'][0]).decode('utf-8', 'strict')
    values = {}
    for key in ('solve-absolute-velocities?', 'mom/scheme', 'flow/scheme'):
        match = re.search(r'^\(' + re.escape(key) + r'\s+([^ ()]+)\)', text, re.M)
        if match is None:
            raise ValueError(f'Missing persisted numerical setting: {key}')
        values[key] = match[1]
    return {'velocity_formulation': 'absolute' if values['solve-absolute-velocities?'] == '#t' else 'relative',
            'momentum_scheme': int(values['mom/scheme']), 'flow_scheme': int(values['flow/scheme'])}


def read_pressure_reference(path):
    with h5py.File(path, 'r') as f:
        text = bytes(f['settings/Rampant Variables'][0]).decode('utf-8', 'replace')
    explicit = re.search(r'\(use-operating-density\?\s+(#t|#f)\)', text)
    density = re.search(r'\(operating-density\s+([-+\d.eE]+)\)', text)
    if not explicit or explicit[1] != '#t' or not density:
        raise ValueError('Native curve cases must specify an explicit operating density')
    gravity = []
    for axis in 'xyz':
        m = re.search(r'\(gravity/' + axis + r'\s+([-+\d.eE]+)\)', text)
        if not m:
            raise ValueError('Missing persisted gravity component')
        gravity.append(float(m[1]))
    if any(abs(a - b) > 1e-10 for a, b in zip(gravity, [0., 0., -9.8])):
        raise ValueError(f'Unexpected physical gravity: {gravity}')
    return {'operating_density_kg_m3': float(density[1]), 'gravity_xyz_m_s2': gravity}
