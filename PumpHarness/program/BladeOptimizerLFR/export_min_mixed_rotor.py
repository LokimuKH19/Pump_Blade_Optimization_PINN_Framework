"""Complete rotor STEP and full-annulus validation domain; all output in mm."""
from pathlib import Path
import json, math
from OCC.Extend.DataExchange import read_step_file, write_step_file
from OCC.Core.gp import gp_Pnt, gp_Dir, gp_Ax1, gp_Ax2, gp_Trsf
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop

ROOT = Path(__file__).resolve().parent / 'CQ_MIN_MIXED_20261004'
OUT = ROOT / 'rotor_manufacturer_mm'

def cylinder(radius, height, z=0):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0,0,z),gp_Dir(0,0,1)),radius,height).Shape()

def main():
    OUT.mkdir(exist_ok=True)
    blade = read_step_file(str(ROOT / 'cad_mm_x1000/blade_solid_mm.step'))
    parts = {}
    for i in range(6):
        tr = gp_Trsf()
        tr.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)),i*math.pi/3)
        parts[f'blade_{i+1}'] = BRepBuilderAPI_Transform(blade,tr,True).Shape()
    parts['hub'] = cylinder(60.5,120)
    parts['lower_hemisphere'] = BRepPrimAPI_MakeSphere(gp_Pnt(0,0,0),60.5,-math.pi/2,0.,2*math.pi).Shape()
    parts['upper_spherical_fairing'] = BRepPrimAPI_MakeSphere(gp_Pnt(0,0,120),60.5,0.,math.asin(50/60.5),2*math.pi).Shape()
    shaft_radius = math.sqrt(60.5**2-50**2)
    parts['shaft'] = cylinder(shaft_radius,230.5,170)
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for name, shape in parts.items():
        if not BRepCheck_Analyzer(shape).IsValid():
            raise ValueError(name)
        builder.Add(compound,shape)
        write_step_file(shape,str(OUT/f'{name}.step'))
    write_step_file(compound,str(OUT/'complete_rotor_assembly_mm.step'))
    # CFD comparable to training: unchanged 125 mm annular passage, no fairings.
    sector = read_step_file(str(ROOT/'cad_mm_x1000/fluid_solid_mm.step'))
    domain=sector
    sector_props=GProp_GProps(); brepgprop.VolumeProperties(sector,sector_props)
    for i in range(1,6):
        tr=gp_Trsf(); tr.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)),i*math.pi/3)
        rotated=BRepBuilderAPI_Transform(sector,tr,True).Shape()
        operation=BRepAlgoAPI_Fuse(domain,rotated)
        operation.SetFuzzyValue(.0001)
        operation.Build(); domain=operation.Shape()
        props=GProp_GProps(); brepgprop.VolumeProperties(domain,props)
        print('fluid volume after sector',i+1,props.Mass(),flush=True)
        if abs(props.Mass()/((i+1)*sector_props.Mass())-1)>.001:
            raise ValueError('Full annulus volume does not equal sum of sectors')
    if not BRepCheck_Analyzer(domain).IsValid():
        raise ValueError('Full-annulus fluid CAD invalid')
    write_step_file(domain,str(ROOT/'cad_mm_x1000/full_annulus_fluid_mm.step'))
    info = {'units':'mm','assembly_type':'separate named parts, not a fused manufacturing solid',
        'source_workbook':'实验系统尺寸计算-20260528.xlsx','sheet':'缩比一半的计算结果',
        'dimensions':{'hub_radius':{'cell':'B3','mm':60.5},'blade_tip_radius':{'cell':'B4','mm':80},
        'hub_height':{'cell':'B2','mm':120},'lower_radius':{'cell':'B5','mm':60.5},
        'upper_height':{'cell':'B7','mm':50},'shaft_radius':{'cell':'B10','mm':shaft_radius},
        'shaft_extension_length':{'cell':'B8','mm':230.5}},
        'lower_shape':'hemisphere confirmed by user',
        'upper_shape':'spherical segment, radius 60.5, truncated at height 50 to meet shaft',
        'blade_geometry':'unchanged optimized blade; no extra stretch or axial shift',
        'cfd_scope':'125 mm annulus without fairings, matching surrogate training domain',
        'shaft_note':'230.5 mm exposed extension from upper fairing, consistent with workbook discussion of lift-out length',
        'part_names':list(parts)}
    (OUT/'assembly_dimensions.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print('COMPLETE',flush=True)

if __name__=='__main__':
    main()
