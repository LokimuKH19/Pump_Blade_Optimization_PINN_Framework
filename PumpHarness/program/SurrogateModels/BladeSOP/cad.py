"""CAD backend: run in the existing blade_cad Python environment."""
import json, math, sys
from pathlib import Path
from .config import validate_blade, Rotor

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT.parent/'BladeOptimizerLFR'))

def build_blade(document,output,scale=1000,correct=False):
    from repair_min_mixed_surfaces import main
    from OCC.Extend.DataExchange import read_step_file,write_step_file
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common,BRepAlgoAPI_Fuse
    from OCC.Core.gp import gp_Trsf,gp_Pnt,gp_Dir,gp_Ax1
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
    p,edits,errors=validate_blade(document,correct)
    if errors: raise ValueError('; '.join(errors))
    if not math.isfinite(scale) or scale<=0: raise ValueError('scale must be positive')
    out=Path(output)
    if out.exists(): raise FileExistsError('Use a new case directory')
    out.mkdir(parents=True)
    (out/'blade_params.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
    main(out,scale,out/'cad')
    checks={}
    for name in ('blade_solid','fluid_solid','passage'):
        path=out/'cad'/f'{name}_mm.step'
        shape=read_step_file(str(path)); props=GProp_GProps(); brepgprop.VolumeProperties(shape,props)
        if not BRepCheck_Analyzer(shape).IsValid() or props.Mass()<=0: raise ValueError('Invalid or nonpositive '+name)
        # Generic filenames: numeric CAD coordinates are input metres * scale.
        path.rename(path.with_name(name+'.step'))
        checks[name]={'valid':True,'volume_cad_units3':props.Mass()}
    blade=read_step_file(str(out/'cad/blade_solid.step'))
    # Use the original cut's volume balance; recomputing Common after independent
    # STEP round trips is unreliable for coincident hub/shroud boundary faces.
    containment_ratio=(checks['passage']['volume_cad_units3']-checks['fluid_solid']['volume_cad_units3'])/checks['blade_solid']['volume_cad_units3']
    if abs(containment_ratio-1)>.01: raise ValueError('Blade extends outside passage')
    sector=read_step_file(str(out/'cad/fluid_solid.step')); full=sector
    overlaps=[]; n=p['global_parameters']['blade_count_N']
    for i in range(1,n):
        tr=gp_Trsf(); tr.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)),i*2*math.pi/n)
        other=BRepBuilderAPI_Transform(blade,tr,True).Shape()
        common=BRepAlgoAPI_Common(blade,other); common.Build()
        if not common.IsDone(): raise ValueError('Blade collision boolean failed')
        props=GProp_GProps(); brepgprop.VolumeProperties(common.Shape(),props)
        overlaps.append(props.Mass())
        if props.Mass()>checks['blade_solid']['volume_cad_units3']*1e-7: raise ValueError('Rotated blades overlap; reduce Theta/thickness before building')
        rotated=BRepBuilderAPI_Transform(sector,tr,True).Shape()
        union=BRepAlgoAPI_Fuse(full,rotated); union.SetFuzzyValue(scale*1e-7); union.Build()
        if not union.IsDone(): raise ValueError('Full annulus union failed')
        full=union.Shape()
    props=GProp_GProps(); brepgprop.VolumeProperties(full,props)
    expected=n*checks['fluid_solid']['volume_cad_units3']
    if not BRepCheck_Analyzer(full).IsValid() or abs(props.Mass()/expected-1)>.001: raise ValueError('Full annulus validity/volume mismatch')
    write_step_file(full,str(out/'cad/full_annulus.step'))
    audit={'scale':scale,'cad_coordinate_to_m':1/scale,'corrections':edits,'solid_checks':checks,
           'rotated_overlap_volumes':overlaps,'full_volume':props.Mass(),'blade_containment_ratio':containment_ratio,
           'legality_scope':'parameter order, OCCT positive valid solids, all rotated blade intersections, full annulus volume'}
    (out/'cad_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    return audit

def build_rotor(blade_step,output,settings,blade_coordinate_to_mm=1.):
    from OCC.Extend.DataExchange import read_step_file,write_step_file,write_stl_file
    from OCC.Core.gp import gp_Pnt,gp_Trsf,gp_Ax1,gp_Dir
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.TopoDS import TopoDS_Compound
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from export_min_mixed_rotor import cylinder
    from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
    r=settings.validate(); out=Path(output)
    if out.exists(): raise FileExistsError('Use a new rotor output directory')
    if not math.isfinite(blade_coordinate_to_mm) or blade_coordinate_to_mm<=0: raise ValueError('Blade unit scale')
    out.mkdir(parents=True)
    blade=read_step_file(str(blade_step)); tr=gp_Trsf(); tr.SetScale(gp_Pnt(0,0,0),blade_coordinate_to_mm)
    blade=BRepBuilderAPI_Transform(blade,tr,True).Shape()
    parts={'hub':cylinder(r.hub_radius_mm,r.hub_height_mm)}
    distance=BRepExtrema_DistShapeShape(blade,parts['hub']); distance.Perform()
    if not distance.IsDone() or distance.Value()>.01: raise ValueError('Blade is detached from selected hub')
    for i in range(r.blade_count):
        tr=gp_Trsf(); tr.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)),i*2*math.pi/r.blade_count)
        parts[f'blade_{i+1}']=BRepBuilderAPI_Transform(blade,tr,True).Shape()
    if r.lower_shape=='hemisphere': parts['lower']=BRepPrimAPI_MakeSphere(gp_Pnt(0,0,0),r.hub_radius_mm,-math.pi/2,0.,2*math.pi).Shape()
    parts['upper']=BRepPrimAPI_MakeSphere(gp_Pnt(0,0,r.hub_height_mm),r.hub_radius_mm,0.,math.asin(r.upper_height_mm/r.hub_radius_mm),2*math.pi).Shape()
    parts['shaft']=cylinder(math.sqrt(r.hub_radius_mm**2-r.upper_height_mm**2),r.shaft_length_mm,r.hub_height_mm+r.upper_height_mm)
    builder=BRep_Builder(); compound=TopoDS_Compound(); builder.MakeCompound(compound)
    for name,shape in parts.items():
        if not BRepCheck_Analyzer(shape).IsValid(): raise ValueError(name)
        builder.Add(compound,shape)
    write_step_file(compound,str(out/'rotor_mm.step'))
    write_stl_file(compound,str(out/'rotor_mm.stl'),mode='binary',linear_deflection=.08,angular_deflection=.2)
    (out/'rotor_config.json').write_text(json.dumps(vars(r),indent=2),encoding='utf-8')
    return {'parts':list(parts),'unit':'mm','assembly':'separate solids'}
