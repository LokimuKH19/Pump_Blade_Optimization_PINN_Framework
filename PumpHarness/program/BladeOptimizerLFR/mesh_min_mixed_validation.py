"""Mesh the scaled CAD in SI and export a face-based Fluent tetrahedral mesh."""
from pathlib import Path
import json, sys
import numpy as np
import gmsh

ROOT=Path(__file__).resolve().parent/'CQ_MIN_MIXED_20261004'

def main():
    out=ROOT/'cfd_validation'
    out.mkdir(exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber('General.NumThreads',4)
    cache=out/'trial_gmsh.msh'
    if '--reuse-mesh' in sys.argv:
        gmsh.open(str(cache))
    else:
        generate_mesh(cache)
    export_mesh(out)
    gmsh.finalize()

def generate_mesh(cache):
    gmsh.model.occ.importShapes(str(ROOT/'cad_mm_x1000/full_annulus_fluid_mm.step'))
    gmsh.model.occ.dilate(gmsh.model.occ.getEntities(3),0,0,0,.001,.001,.001)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber('Mesh.MeshSizeMin',.0003)
    gmsh.option.setNumber('Mesh.MeshSizeMax',.003)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',16)
    gmsh.option.setNumber('Mesh.Algorithm3D',1)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize('Netgen')
    gmsh.write(str(cache))

def export_mesh(out, hub_radius=.0605, shroud_radius=.08, height=.125, boundary_classifier=None):
    tags,xyz,_=gmsh.model.mesh.getNodes()
    xyz=np.asarray(xyz).reshape(-1,3)
    lookup={int(t):i for i,t in enumerate(tags)}
    _,nt=gmsh.model.mesh.getElementsByType(4)
    tet=np.array([lookup[int(t)] for t in nt],dtype=np.int64).reshape(-1,4)
    if not len(tet): raise ValueError('No tetrahedra')
    boundary={}
    groups={'inlet':[], 'outlet':[], 'hub':[], 'shroud':[], 'blade':[]}
    for _,surf in gmsh.model.getEntities(2):
        _,nn=gmsh.model.mesh.getElementsByType(2,surf)
        tri=np.array([lookup[int(t)] for t in nn],dtype=np.int64).reshape(-1,3)
        points=xyz[np.unique(tri)]
        radii=np.linalg.norm(points[:,:2],axis=1)
        print('SURFACE',surf,'r',radii.min(),radii.max(),'z',points[:,2].min(),points[:,2].max(),flush=True)
        if boundary_classifier is not None: name=boundary_classifier(points)
        elif np.max(abs(points[:,2]))<1e-6: name='inlet'
        elif np.max(abs(points[:,2]-height))<1e-6: name='outlet'
        elif radii.max()<hub_radius+(shroud_radius-hub_radius)*.03 and points[:,2].ptp()>.95*height: name='hub'
        elif radii.min()>shroud_radius-(shroud_radius-hub_radius)*.06 and points[:,2].ptp()>.95*height: name='shroud'
        else: name='blade'
        for face in tri: boundary[tuple(sorted(face))]=name
    faces={}
    for i,t in enumerate(tet,1):
        center=xyz[t].mean(axis=0)
        for inds in ((0,1,2),(0,3,1),(0,2,3),(1,3,2)):
            a,b,c=map(int,t[list(inds)])
            key=tuple(sorted((a,b,c)))
            if key in faces:
                if faces[key][4]:
                    raise ValueError('Non-manifold face: more than two adjacent cells')
                faces[key][4]=i
            else:
                # Fluent legacy file convention: ordered face normal points into c0.
                normal=np.cross(xyz[b]-xyz[a],xyz[c]-xyz[a])
                if np.dot(normal,center-xyz[a])<0: b,c=c,b
                faces[key]=[a+1,b+1,c+1,i,0]
    groups['interior']=[]
    for key,face in faces.items():
        groups['interior' if face[4] else boundary[key]].append(face)
    for name,items in groups.items():
        if not items: raise ValueError('Empty zone '+name)
    path=out/'min_mixed_full_annulus.msh'
    with path.open('w',encoding='ascii') as f:
        f.write('(0 "Optimized blade, scaled CAD imported mm to SI")\n(2 3)\n')
        f.write(f'(10 (0 1 {len(xyz):x} 0 3))\n(10 (1 1 {len(xyz):x} 1 3)(\n')
        np.savetxt(f,xyz,fmt='%.12g')
        f.write('))\n')
        f.write(f'(12 (0 1 {len(tet):x} 0))\n(12 (2 1 {len(tet):x} 1 2))\n')
        f.write(f'(13 (0 1 {len(faces):x} 0))\n(45 (2 fluid fluid)())\n')
        first=1
        for zid,(name,items) in enumerate(groups.items(),3):
            bc=2 if name=='interior' else 3
            f.write(f'(13 ({zid:x} {first:x} {first+len(items)-1:x} {bc:x} 3)(\n')
            for face in items: f.write(' '.join(f'{v:x}' for v in face)+'\n')
            f.write(f'))\n(45 ({zid} {"interior" if bc==2 else "wall"} {name})())\n')
            first+=len(items)
    info={'cells':len(tet),'nodes':len(xyz),'faces':len(faces),
          'boundary_faces':{k:len(v) for k,v in groups.items()},
          'bbox_m':[xyz.min(axis=0).tolist(),xyz.max(axis=0).tolist()],
          'mesh_kind':'initial tetrahedral trial; no prism inflation',
          'fluent_mesh_check':'pending'}
    (out/'mesh_manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(info,flush=True)

if __name__=='__main__': main()
