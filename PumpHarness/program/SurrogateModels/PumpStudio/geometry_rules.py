"""Shared preflight for preview, inference, search and CAD. No silent parameter correction."""
from common import *
from functools import lru_cache
import math
import numpy as np
from scipy.interpolate import CubicSpline,PchipInterpolator
from BladeSOP.config import validate_blade
from design_cases_v2 import check_surface
LABELS=('h','t','C₁','C₂','t₁','t₂','t₃')
# Thickness is a tensor cubic between adjacent span stations and chord knots.
# A Bernstein patch lies inside its control hull. Only uncertain patches need subdivision.
U=np.linspace(0.,1.,4)
def basis(x):
 return np.stack([(1-x)**3,3*x*(1-x)**2,3*x*x*(1-x),x**3],axis=-1)
BINV=np.linalg.inv(basis(U))
HALVES=[BINV@basis((i+U)*.5) for i in range(2)]
def thickness_failure(s,x):
 raise ValueError(f'span {s:.4f}，弦向 ξ = {x:.5f} 的厚度退化。请调整该层附近的 t₁、t₂、t₃，避免叶面在前后缘之间闭合。')
def verify_patch(net,s0,s1,x0,x1,level=0):
 # Endpoints at leading/trailing edges have zero thickness by construction.
 sub=net[:,int(x0==0.):3 if x1==1. else 4]
 if sub.min()>0:return
 mid=(s0+s1)/2;cx=(x0+x1)/2
 if net.max()<=0 or basis(np.array(.5))@net@basis(np.array(.5))<=0:thickness_failure(mid,cx)
 if level>=13:raise ValueError(f'span {mid:.5f}、ξ = {cx:.6f} 的厚度贴近零，无法确认两面分离。请调整厚度控制量。')
 for j,M in enumerate(HALVES):
  for k,N in enumerate(HALVES):
   verify_patch(M@net@N.T,[s0,mid][j],[mid,s1][j],[x0,cx][k],[cx,x1][k],level+1)
def spline_guard(b):
 ls=b['blade_layers'];x=np.array(ls[0]['thickness_knots']['x'])
 ts=np.array([p['thickness_knots']['t'] for p in ls])
 fn=PchipInterpolator(np.linspace(0.,1.,5),ts,axis=0)
 sample=(np.arange(4)[:,None]+U[None,:])/4
 chord=x[:-1,None]+np.diff(x)[:,None]*U
 values=CubicSpline(x,fn(sample),axis=-1)(chord)
 for i in range(4):
  for j in range(4):
   block=BINV@values[i,:,j,:]@BINV.T
   if j==0:block[:,0]=0
   if j==3:block[:,-1]=0
   verify_patch(block,i/4,(i+1)/4,x[j],x[j+1])
def diagnostics(b):
 ls=b['blade_layers'];g=b['global_parameters'];s=np.linspace(0,1,81);x=np.linspace(0.,1.,401)
 def interp(v):return PchipInterpolator(np.linspace(0.,1.,5),v,axis=0)(s)
 angle=interp([p['theta0'] for p in ls])
 bad=np.flatnonzero((angle<0)|(angle+g['Theta']>=g['sector_angle_rad']))
 if len(bad):raise ValueError(f'span {s[bad[0]]:.4f} 处越过单叶片周期扇区。')
 ct=interp([p['thickness_knots']['t'] for p in ls])
 tau=CubicSpline(ls[0]['thickness_knots']['x'],ct,axis=1)(x)
 i,j=np.unravel_index(np.argmin(tau[:,1:-1]),tau[:,1:-1].shape)
 if tau[i,j+1]<=0:thickness_failure(s[i],x[j+1])
 cam=interp([p['camber_ctrl'] for p in ls])@basis(x).T
 cam/=cam.max(1,keepdims=True);tau/=tau.max(1,keepdims=True)
 z0=(g['passage_height_H1']-g['blade_height_H'])/2
 zc=z0+x*g['blade_height_H']-interp([p['h_max'] for p in ls])[:,None]*cam
 dz=interp([p['t_max'] for p in ls])[:,None]*tau
 for label,margin in [('入口',zc-dz),('出口',g['passage_height_H1']-zc-dz)]:
  if margin.min()<-1e-10:
   i,j=np.unravel_index(margin.argmin(),margin.shape)
   raise ValueError(f'span {s[i]:.4f}、ξ = {x[j]:.4f} 超出{label} {abs(margin[i,j])*1000:.4f} mm。请调整弯度和半厚度。')
 raise ValueError('叶片未通过原始流道与厚度检查。')
@lru_cache(maxsize=48)
def audit(document):
 b=json.loads(document);_,edits,errors=validate_blade(b,correct=False)
 if edits or errors:raise ValueError('叶片参数格式或节点不合法。'+'，'.join(errors))
 ls=b['blade_layers'];ref=read(FORM/'TR01/blade_params.json')
 if b['global_parameters']!=ref['global_parameters']:raise ValueError('请保持正式数据的流道、叶高、包角和叶片数量。')
 if {k:v for k,v in b.items() if k!='blade_layers'}!={k:v for k,v in ref.items() if k!='blade_layers'}:raise ValueError('几何元信息与权重定义不符。')
 for i,(a,z) in enumerate(zip(ls,ref['blade_layers'])):
  label=f'span {i/4:.2f}'
  fixed=lambda p:{k:v for k,v in p.items() if k not in ('camber_ctrl','thickness_knots','h_max','t_max')}
  if fixed(a)!=fixed(z) or a['thickness_knots']['x']!=z['thickness_knots']['x']:raise ValueError(label+' 的层位、扭转起点与节点横坐标须与训练几何一致。')
  if a['h_max']<=0 or a['t_max']<=0:raise ValueError(label+' 的 h、t 须大于零。')
  if not all(0<v<=1 for v in [*a['camber_ctrl'][1:3],*a['thickness_knots']['t'][1:4]]):raise ValueError(label+' 的中弧线和厚度控制量超出模型范围。')
 try:metrics=check_surface(b)
 except ValueError:diagnostics(b)
 spline_guard(b)
 return {**metrics,'thickness_surface':'checked pre-clipping, bicubic subdivision','protocol':'BladeSOP + design_cases_v2 81x401'}
def envelope(v,refs):
 if v.shape!=(35,):raise ValueError('请完整填写五个展向截面的 35 个参数。')
 lo,hi=refs.min(0),refs.max(0)
 ix=np.flatnonzero(~np.isfinite(v)|(v<lo-1e-10)|(v>hi+1e-10))
 if len(ix):
  k=int(ix[0]);unit=' mm' if k%7<2 else '';m=1000 if unit else 1
  raise ValueError(f'span {k//7/4:.2f} 的 {LABELS[k%7]} 超出模型输入范围 [{lo[k]*m:.8f}, {hi[k]*m:.8f}]{unit}。')
def verify_solid(a):
 checks=a['solid_checks']
 if a['corrections'] or set(checks)!={'passage','blade_solid','fluid_solid'} or not all(x['valid'] and math.isfinite(x['volume_cad_units3']) and x['volume_cad_units3']>0 for x in checks.values()):raise ValueError('实体校验记录异常')
 vb=checks['blade_solid']['volume_cad_units3'];vf=checks['fluid_solid']['volume_cad_units3']
 ratio=(checks['passage']['volume_cad_units3']-vf)/vb
 if not (abs(ratio-1)<=.01 and abs(ratio-a['blade_containment_ratio'])<=1.e-9):raise ValueError('叶片超出周期流道或体积记录不一致')
 overlaps=a['rotated_overlap_volumes']
 if len(overlaps)!=5 or not all(abs(x)<=vb*1.e-7 for x in overlaps):raise ValueError('相邻叶片干涉或旋转位置检查不完整')
 if not abs(a['full_volume']/(6*vf)-1)<=.001:raise ValueError('全周流道体积不一致')
def register_solid(d):
 b=read(d/'case/blade_params.json')
 if read(d/'blade_params.json')!=b:raise ValueError('CAD 输入版本已变化')
 a=read(d/'case/cad_audit.json')
 verify_solid(a)
 key=hashlib.sha256(dump(b).encode()).hexdigest()
 record=dict(geometry=key,ts=now(),audit_sha=sha(d/'case/cad_audit.json'),folder=str(d),audit=a)
 write(HOME/'solid_checks'/(key+'.json'),record)
 return record
def lookup_solid(key):
 file=HOME/'solid_checks'/(key+'.json')
 if file.is_file():
  x=read(file);folder=Path(x['folder'])/'case'
  if x['geometry']==key and (folder/'cad_audit.json').is_file() and sha(folder/'cad_audit.json')==x['audit_sha'] and hashlib.sha256(dump(read(folder/'blade_params.json')).encode()).hexdigest()==key:
   a=read(folder/'cad_audit.json')
   verify_solid(a)
   return dict(ts=x['ts'],overlaps=a['rotated_overlap_volumes'],ratio=a['blade_containment_ratio'])

