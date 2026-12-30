import sys,json
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT.parent/'BladeOptimizerLFR'))

def default_size(size=None, *, policy=None):
    """Resolve a manual size or the selected project default without loading Gmsh."""
    if size is not None:
        return float(size)
    if policy is None:
        selected=PROJECT/'mesh_defaults.json'
        policy=json.loads(selected.read_text(encoding='utf-8')) if selected.exists() else {}
    return float(policy.get('maximum_size_m',.003))

def generate(case,size=None):
    import gmsh
    from mesh_min_mixed_validation import export_mesh
    case=Path(case); audit=json.loads((case/'cad_audit.json').read_text(encoding='utf-8'))
    selected=PROJECT/'mesh_defaults.json'
    policy=json.loads(selected.read_text(encoding='utf-8')) if selected.exists() else {}
    size=default_size(size,policy=policy)
    g=json.loads((case/'blade_params.json').read_text(encoding='utf-8'))['global_parameters']
    if not 0<size<g['passage_height_H1']: raise ValueError('Invalid mesh size in metres')
    out=case/'mesh'
    if out.exists(): raise FileExistsError('Mesh already exists; use new case')
    out.mkdir()
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.NumThreads',2)
        gmsh.model.occ.importShapes(str(case/'cad/full_annulus.step'))
        f=audit['cad_coordinate_to_m']; gmsh.model.occ.dilate(gmsh.model.occ.getEntities(3),0,0,0,f,f,f)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber('Mesh.MeshSizeMin',size/10)
        gmsh.option.setNumber('Mesh.MeshSizeMax',size)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',16)
        gmsh.option.setNumber('Mesh.Algorithm3D',1)
        gmsh.model.mesh.generate(3); gmsh.model.mesh.optimize('Netgen')
        export_mesh(out,g['hub_radius'],g['shroud_radius'],g['passage_height_H1'])
        manifest=out/'mesh_manifest.json'
        metadata=json.loads(manifest.read_text(encoding='utf-8'))
        metadata.update(maximum_mesh_size_m=size,minimum_mesh_size_m=size/10,
                        algorithm_3d=1,curvature_points=16,optimization='Netgen',boundary_layer='none',
                        mesh_policy_source=str(selected) if policy else None,
                        mesh_policy_protocol=policy.get('protocol_sha256'))
        manifest.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    finally: gmsh.finalize()
