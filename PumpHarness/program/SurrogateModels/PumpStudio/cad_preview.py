"""Share BladeOptimizerLFR's geometric definition without loading OCC/VTK in the monitor."""
import ast,functools,math
import numpy as np
import scipy.special
from scipy.interpolate import PchipInterpolator,CubicSpline
from common import ROOT,sha,dump
import hashlib
SRC=ROOT.parent/'BladeOptimizerLFR/BladeGeneratorCAD.py'
@functools.lru_cache(1)
def source(stamp):
 # Extract unmodified numerical definitions only. Avoid importing the CAD kernel in the training environment.
 tree=ast.parse(SRC.read_text(encoding='utf-8-sig'),filename=str(SRC))
 keep=['__init__','_build_spanwise_interpolators','_build_spanwise_shape_interpolators','generate_surface']
 fs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('bezier_curve','spline_thickness')]
 cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BladeVoid')
 cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in keep]
 if len(fs)!=2 or len(cls.body)!=len(keep):raise ValueError('BladeGeneratorCAD 型线接口已变化')
 ns=dict(np=np,scipy=scipy,PchipInterpolator=PchipInterpolator,CubicSpline=CubicSpline,math=math)
 exec(compile(ast.Module(body=fs+[cls],type_ignores=[]),str(SRC),'exec'),ns)
 return ns['BladeVoid'],sha(SRC)
def compute(b):
 g=b['global_parameters'];ctor,code=source(SRC.stat().st_mtime_ns)
 obj=ctor(b['blade_layers'],g['Theta'],g['blade_height_H'],g['z0'],g['hub_radius'],g['shroud_radius'])
 obj.generate_surface(chord_pts=121,span_pts=41,passage_z=(0,g['passage_height_H1']),passage_theta=(0,g['sector_angle_rad']))
 a=np.stack((obj.vertices_upper,obj.vertices_lower))
 if (a.shape!=(2,41,121,3) or not np.isfinite(a).all() or a[...,2].min()<0 or a[...,2].max()>g['passage_height_H1'] or (a[0,:,1:-1,2]<=a[1,:,1:-1,2]).any()):raise ValueError('检查叶面相交与轴向间隙')
 return a,dict(source='BladeOptimizerLFR / BladeGeneratorCAD.BladeVoid',code=code,geometry=hashlib.sha256(dump(b).encode()).hexdigest(),size=[41,121])
def triangles(a):
 # Native CAD samples are retained for section profiles; use every second point for the interactive view.
 parts=[]
 for m in (a[0],a[1,::-1],a[:,0],a[:, -1,::-1]):
  if len(m)>2:m=m[::2]
  m=m[:,::2]
  x,y,z,w=m[:-1,:-1],m[1:,:-1],m[1:,1:],m[:-1,1:]
  parts.extend([np.stack(t,axis=-2).reshape(-1,3,3) for t in ((x,y,z),(x,z,w))])
 return np.concatenate(parts).astype('<f4')
def preview(payload):
 from physics import custom,vec,confidence
 from geometry_rules import audit,lookup_solid
 import base64
 b=custom(payload);a,meta=compute(b)
 return dict(**meta,checks=audit(dump(b)),trust=confidence(b),solid=lookup_solid(meta['geometry']),points=base64.b64encode(a.astype('<f4').tobytes()).decode('ascii'),layers=vec(b).tolist(),theta=[x['theta0'] for x in b['blade_layers']],parameters=b)

