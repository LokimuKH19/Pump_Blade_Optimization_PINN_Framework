from common import *
import numpy as np,math,copy
from functools import lru_cache
from BladeSOP.config import validate_blade
from SurrogateHydraulics import blade_surface,grid,weighted_quantile,wall_distance,trapezoid_weights
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates
SH=(16,32,40); NAMES=['UR','UT','UZ','P'];GEOM=dict(rh=.0605,rs=.08,h=.125,n_blade=6,z0=0.)
RHO=10650.;G=9.8
ALIAS=['H','eta','U','T','P']
def need(x,msg):
 if not x:raise ValueError(msg)
def phys(h,t,u,q=Q,rpm=210):
 power=-rpm*math.pi/30*t
 need(np.isfinite([h,t,u,q,rpm]).all() and power>0 and q>0 and h>0 and u>=0,'水力参数超出有效范围')
 return dict(H=float(h),eta=float(RHO*G*q*.001*h/power),U=float(u),T=float(t),P=float(power),q=float(q),rpm=float(rpm))
def vec(b):return np.array([[l['h_max'],l['t_max'],*l['camber_ctrl'][1:3],*l['thickness_knots']['t'][1:4]] for l in b['blade_layers']]).flatten()
def base(i):
 need(1<=int(i)<=20,'仅接受 TR01 至 TR20')
 return read(FORM/f'TR{int(i):02d}'/'blade_params.json')
def reconstruct(v):
 b=base(1)
 for l,row in zip(b['blade_layers'],np.asarray(v).reshape(5,7).tolist()):l['h_max'],l['t_max'],l['camber_ctrl'][1:3],l['thickness_knots']['t'][1:4]=row[0],row[1],row[2:4],row[4:]
 return b
def surface(b,res=(21,57)):return blade_surface(np.zeros(SH,bool),dict(**GEOM,blade_params=b,surface_resolution=res))
def validate(b):
 from geometry_rules import audit
 audit(dump(b))
 from geometry_rules import envelope
 envelope(vec(b),anchors())
 return b
@lru_cache(maxsize=1)
def anchors():return np.stack([vec(base(i)) for i in range(1,17)])
def custom(cfg):
 if cfg.get('saved'):
  name=cfg['saved'];info=meta(name,'design');p=HOME/'designs'/name/'blade_params.json';need(sha(p)==info['sha'],'设计文件已变化');return validate(read(p))
 if 'weights' in cfg:
  w=np.asarray(cfg['weights'],float);need(w.shape==(16,) and np.all(w>=0) and abs(w.sum()-1)<1.e-10,'叶型组合系数须非负且总和为 1');v=w@anchors()
 else:
  v=vec(base(cfg.get('anchor',1))) if 'layers' not in cfg else np.array(cfg['layers'],dtype=float).ravel()
  from geometry_rules import envelope
  envelope(v,anchors())
 return validate(reconstruct(v))
def confidence(b):
 from scipy.optimize import nnls
 a=anchors();scale=np.maximum(np.ptp(a,axis=0),1e-8);z=(a-a.mean(0))/scale;y=(vec(b)-a.mean(0))/scale
 try:err=nnls(np.vstack([z.T,np.ones(16)]),np.r_[y,1.],maxiter=300)[1]
 except Exception:err=1
 return '训练凸包内' if err<1e-6 else '凸包外 · 探索预测'
def resample(f):
 ind=np.meshgrid(*[np.linspace(0,n-1,k) for n,k in zip(f.shape,SH)],indexing='ij');return map_coordinates(f,ind,order=1).astype('f')
def sample_data(folder,tag):
 import shutil
 src=SAMPLE/tag
 m=read(src/'database.json')
 need(sha(src/'fields.npy')==m['fields_sha'],'样例流场校验失败')
 if tag=='blade':
  need([r['split'] for r in m['rows']]==['train']*16+['validation']*4,'样例划分发生变化')
  for i,row in enumerate(m['rows'],1):
   need(row['id']=='TR%02d'%i and np.allclose(vec(base(i)),row['x']),'样例叶型校验失败')
 else:need(sha(src/'blade_params.json')==m['blade_sha'],'工况叶型变化')
 folder.mkdir(parents=True,exist_ok=True)
 for p in src.iterdir():
  if p.is_file():shutil.copyfile(p,folder/p.name)
 register(folder.name,'data',dict(id=folder.name,kind=m['kind'],source=m['source'],count=len(m['rows']),sha=sha(folder/'database.json')))
def dataset(folder):sample_data(folder,'blade')
def history(folder):sample_data(folder,'flow')

def save_data(folder,rows,fields,kind,source,evidence,blade=None):
 folder.mkdir(parents=True,exist_ok=True);arr=np.array(fields,dtype='f');need(np.isfinite(arr).all() and len(arr)==len(rows),'流场包含无效数值');np.save(folder/'fields.npy',arr)
 if blade:write(folder/'blade_params.json',blade)
 write(folder/'database.json',dict(rows=rows,source=source,kind=kind,fields_sha=sha(folder/'fields.npy'),blade_sha=sha(folder/'blade_params.json') if blade else None,shape=SH,evidence=evidence))
 register(folder.name,'data',dict(id=folder.name,kind=kind,source=source,count=len(rows),sha=sha(folder/'database.json')))
