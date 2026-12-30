"""Build four compatible faces from the existing BladeVoid sampled geometry."""
from pathlib import Path
import json
from BladeGeneratorCAD import BladeVoid, make_annular_sector_prism_simple
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.gp import gp_Pnt, gp_Trsf
from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCC.Core.Approx import Approx_IsoParametric
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Transform
from OCC.Core.BRepFill import brepfill
from OCC.Core.TopoDS import topods
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Extend.DataExchange import write_step_file

ROOT=Path(__file__).resolve().parent/'CQ_MIN_MIXED_20261004'
def main(root=None, scale=1000., output=None):
    root=Path(root) if root is not None else ROOT
    output=Path(output) if output is not None else root/'cad_mm_x1000'
    output.mkdir(parents=True,exist_ok=True)
    p=json.loads((root/'blade_params.json').read_text(encoding='utf-8'))
    g=p['global_parameters']
    blade=BladeVoid(p['blade_layers'],g['Theta'],g['blade_height_H'],g['z0'],g['hub_radius'],g['shroud_radius'])
    blade.generate_surface(chord_pts=121,span_pts=41,passage_z=(0,g['passage_height_H1']),passage_theta=(0,g['sector_angle_rad']))
    surfaces=[]
    for vertices in (blade.vertices_upper,blade.vertices_lower):
        a=TColgp_Array2OfPnt(1,len(vertices),1,len(vertices[0]))
        for i,row in enumerate(vertices,1):
            for j,point in enumerate(row,1): a.SetValue(i,j,gp_Pnt(*point))
        interp=GeomAPI_PointsToBSplineSurface()
        interp.Interpolate(a,Approx_IsoParametric,False)
        surfaces.append(interp.Surface())
    sewing=BRepBuilderAPI_Sewing(1e-7)
    for s in surfaces: sewing.Add(BRepBuilderAPI_MakeFace(s,1e-8).Face())
    for u in surfaces[0].Bounds()[:2]:
        es=[BRepBuilderAPI_MakeEdge(s.UIso(u)).Edge() for s in surfaces]
        sewing.Add(brepfill.Face(*es))
    sewing.Perform()
    solid=BRepBuilderAPI_MakeSolid(topods.Shell(sewing.SewedShape())).Solid()
    fix=ShapeFix_Shape(solid); fix.Perform(); solid=fix.Shape()
    if not BRepCheck_Analyzer(solid).IsValid(): raise ValueError('Reconstructed solid invalid')
    passage=make_annular_sector_prism_simple(g['hub_radius'],g['shroud_radius'],g['passage_height_H1'],g['sector_angle_rad'])
    shapes={'blade_solid':solid,'fluid_solid':BRepAlgoAPI_Cut(passage,solid).Shape(),'passage':passage}
    if scale<=0: raise ValueError('Scale must be positive')
    tr=gp_Trsf(); tr.SetScale(gp_Pnt(0,0,0),scale)
    for name,shape in shapes.items():
        if not BRepCheck_Analyzer(shape).IsValid(): raise ValueError(name)
        write_step_file(BRepBuilderAPI_Transform(shape,tr,True).Shape(),str(output/f'{name}_mm.step'))
    print('FOUR_FACE_REBUILD_VALID',flush=True)

if __name__=='__main__': main()
