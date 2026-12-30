"""Private deployment-only adapters. Reuse pressure, shear and rotor integration definitions."""
import ctypes as ct,contextlib,functools,math,time
from pathlib import Path
import torch,numpy as np
from scipy.spatial import cKDTree
import SurrogateHydraulics as h
ptr=ct.c_void_p
def checked(code):
 if code:raise RuntimeError(f'CUDA geometry error {code}')
@functools.lru_cache(1)
def kernels():
 torch.cuda.init()
 lib=ct.CDLL(str(next((Path(torch.__file__).parent/'lib').glob('nvrtc64*.dll'))))
 drv=ct.WinDLL('nvcuda.dll')
 prog=ptr();src=Path(__file__).with_name('surface.cu').read_bytes()
 checked(lib.nvrtcCreateProgram(ct.byref(prog),src,b'surface.cu',0,None,None))
 try:
  opts=(ct.c_char_p*2)(b'--gpu-architecture=compute_86',b'--fmad=false')
  if lib.nvrtcCompileProgram(prog,2,opts):
   n=ct.c_size_t();lib.nvrtcGetProgramLogSize(prog,ct.byref(n));msg=ct.create_string_buffer(n.value)
   lib.nvrtcGetProgramLog(prog,msg);raise RuntimeError(msg.value.decode()[:600])
  n=ct.c_size_t();checked(lib.nvrtcGetPTXSize(prog,ct.byref(n)));buf=ct.create_string_buffer(n.value);checked(lib.nvrtcGetPTX(prog,buf))
 finally:lib.nvrtcDestroyProgram(ct.byref(prog))
 module=ptr();checked(drv.cuModuleLoadData(ct.byref(module),buf));functions={}
 for name in ['band','sides']:
  fn=ptr();checked(drv.cuModuleGetFunction(ct.byref(fn),module,name.encode()));functions[name]=fn
 return drv,functions
def launch(name,blocks,*args):
 drv,functions=kernels()
 assert all(v.is_contiguous() and v.is_cuda and v.dtype==(torch.uint8 if name=='sides' and v is args[-1] else torch.float64) for v in args)
 pp=[ptr(v.data_ptr()) for v in args];pack=(ptr*len(pp))(*[ct.addressof(x) for x in pp])
 checked(drv.cuLaunchKernel(functions[name],int(blocks),1,1,128,1,1,0,ptr(torch.cuda.current_stream().cuda_stream),pack,None))
def gpu(a):return torch.as_tensor(a,dtype=torch.float64,device='cuda').contiguous()
def band(mask,case,surface,d):
 # The hydraulic reporting path only consumes the <=d fluid band.
 r,t,z,xyz=h.grid(case,mask.shape);tri=surface.triangles[surface.shear_faces]
 tri=np.concatenate([h._rotate(tri,a) for a in (-surface.sector,0,surface.sector)])
 args=gpu([d,*mask.shape,r[0],r[1]-r[0],t[1]-t[0],z[0],z[1]-z[0]])
 dst=torch.full(mask.shape,float('inf'),device='cuda',dtype=torch.float64)
 launch('band',len(tri),gpu(tri),gpu(xyz),dst,args)
 v=dst.sqrt().cpu().numpy();v[mask | surface.contains(xyz)]=0
 return v
class Session:
 def __init__(self):self.cloud=None
 def faces(self,fields,mask,case,surface=None,scatter=None,*,centers=None,area_vectors=None,shear_faces=None):
  if self.cloud is None:
   pts,p,v=h._surface_samples(fields,mask,case,surface,scatter)
   self.cloud=cKDTree(pts),gpu(pts),gpu(p),gpu(v)
  tree,pts,p,v=self.cloud
  q=surface.centers if centers is None else centers
  av=surface.area_vectors if area_vectors is None else area_vectors
  wet=surface.shear_faces if shear_faces is None else shear_faces
  area=np.linalg.norm(av,axis=1);normal=av/np.maximum(area[:,None],1e-30)
  dists,ix=tree.query(q,k=64,workers=4)
  le,lower,upper=[gpu(a) for a in (surface.theta_le,surface.lower,surface.upper)]
  radii=surface.radii
  forces=[];pressures=[];fallback=0
  for start in range(0,len(q),8192):
   sl=slice(start,start+8192)
   ids=torch.as_tensor(ix[sl],device='cuda');dist=gpu(dists[sl]);n=gpu(normal[sl]);c=gpu(q[sl])
   dx=pts[ids]-c[:,None]
   valid=torch.empty_like(ids,dtype=torch.uint8)
   cfg=gpu([ids.numel(),*lower.shape,radii[0],(len(radii)-1)/(radii[-1]-radii[0]),surface.sector,surface.span])
   launch('sides',(ids.numel()+127)//128,c,dx,n,cfg,le,lower,upper,valid)
   is_wet=torch.as_tensor(wet[sl],device='cuda')
   side=valid.bool()|~is_wet[:,None]
   scale=dist.masked_fill(~side,float('inf')).amin(dim=1).clamp_min(1e-6)
   if not torch.isfinite(scale).all():raise ValueError('找不到同侧流体采样点')
   w=side/(1+(dist/scale[:,None])**2)
   x=dx/scale[:,None,None];mat=torch.cat((torch.ones_like(x[:,:,:1]),x),dim=-1)
   M=mat.transpose(1,2)*w[:,None,:]
   gram=(M@mat).cpu().numpy()
   # Keep the original float64 pseudoinverse, rank test and fallback at ill-conditioned stencils.
   inv=gpu(np.linalg.pinv(gram,rcond=1e-10)[:,0])
   ok=np.linalg.matrix_rank(gram,tol=1e-9)==4
   fallback+=int((~ok).sum())
   pp=p[ids]
   face=((M@pp.unsqueeze(-1)).squeeze(-1)*inv).sum(1)
   pressures.append(torch.where(torch.as_tensor(ok,device='cuda'),face,(w*pp).sum(1)/w.sum(1)).cpu().numpy())
   mode=case.get('wall_stress_model','molecular_gradient')
   vel=v[ids]
   if mode=='molecular_gradient':
    mat=x.transpose(1,2)*w[:,None,:]
    gi=gpu(np.linalg.pinv((mat@x).cpu().numpy(),rcond=1e-10))
    grad=(gi@(mat@vel)).transpose(1,2)/scale[:,None,None]
    strain=grad+grad.transpose(1,2)-(2/3)*grad.diagonal(dim1=1,dim2=2).sum(1)[:,None,None]*torch.eye(3,device='cuda',dtype=torch.float64)
    f=case['mu']*(strain@gpu(av[sl]).unsqueeze(-1)).squeeze(-1).cpu().numpy()
   elif mode=='sst_spalding':
    dn=(dx*n[:,None]).sum(2);sw=w*(dn>1e-8);total=sw.sum(1).clamp_min(1e-30)
    tangent=vel-(vel*n[:,None]).sum(2,keepdim=True)*n[:,None]
    eff=(sw[:,:,None]*tangent).sum(1)/total[:,None];dd=((sw*dn.clamp_min(0)).sum(1)/total).clamp_min(1e-8)
    f=h.spalding_wall_shear(eff.cpu().numpy(),dd.cpu().numpy(),case['rho'],case['mu'])*area[sl,None]
   else:raise ValueError('未知壁面模型')
   forces.append(f*wet[sl,None])
  return q,av,np.concatenate(pressures),np.concatenate(forces),fallback,surface.method
@contextlib.contextmanager
def accelerate(stats):
 # Only in a single-threaded private inference process. The trainer and CFD workers never import this adapter.
 oldd,oldf=h.wall_distance,h._wall_face_loads
 session=Session()
 def timed(fn,key):
  def wrapped(*args,**kwargs):
   t=time.perf_counter();ret=fn(*args,**kwargs);stats[key]=stats.get(key,0)+(time.perf_counter()-t)*1000;return ret
  return wrapped
 try:
  h.wall_distance=timed(band,'band_ms');h._wall_face_loads=timed(session.faces,'wall_ms')
  yield
 finally:h.wall_distance,h._wall_face_loads=oldd,oldf

