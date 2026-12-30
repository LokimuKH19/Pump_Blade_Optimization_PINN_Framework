"""One native model per process. CUDA is enabled only for an idle GPU."""
from physics import *
from time import perf_counter
import psutil
def gpu_ready():
 a=active()
 if a['state']=='running' or a['pid'] or a.get('verified'):return False
 try:
  v=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits'],creationflags=subprocess.CREATE_NO_WINDOW,timeout=4).decode().strip().splitlines()[0].split(',')
  return int(v[0])>=3200 and int(v[1])<84
 except Exception:return False
class Native:
 def __init__(self,k,device='auto'):
  self.stats={};t=perf_counter()
  gpu=device!='cpu' and gpu_ready()
  if gpu:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
  import torch
  torch.set_num_threads(2)
  self.device='cuda' if gpu and torch.cuda.is_available() else 'cpu'
  if device=='cuda' and self.device!='cuda':raise RuntimeError('显卡资源不足或训练占用，暂缓 GPU 推理')
  if self.device=='cuda':
   torch.cuda.set_per_process_memory_fraction(.30,0)
   torch.backends.cuda.matmul.allow_tf32=False
   torch.backends.cudnn.allow_tf32=False
  d=champions()[k];p=Path(d['path']);self.info=d;self.sha=sha(p)
  if d['arch'].startswith('RCM'):
   from rcm_local_operator import install_operator
   a=read(p.parent/'architecture_config.json');need(a['plan_sha256']==SHA,'实验计划已变化');install_operator(a['architecture'])
  from SurrogateDeployment import DeploymentEngine
  self.eng=DeploymentEngine(p,device=self.device)
  self.eng.checkpoint_payload=None
  model=self.eng.trainer.model
  self.device=next(model.parameters()).device.type
  slices=8 if self.device=='cuda' else 2
  model.slice_batch_size=model._runtime_slice_batch_size=slices
  if d['arch'].startswith('RCM'):
   from performance_20261212.runtime_kernels import apply_trainer
   apply_trainer(self.eng.trainer,slice_batch_size=slices)
  c=self.eng.case_template;need(abs(c['qv']*1000-Q)<1e-5 and abs(c['omega']+math.pi*7)<1e-5 and c['rho']==RHO,'权重不适用于当前工况')
  self.label=torch.cuda.get_device_name(0) if self.device=='cuda' else 'CPU'
  self.sync();self.load_ms=(perf_counter()-t)*1000
  model.register_forward_pre_hook(self.begin)
  model.register_forward_hook(self.end)
 def sync(self):
  if self.device=='cuda':
   import torch
   torch.cuda.synchronize()
 def begin(self,mod,args):
  self.sync();self.begin_time=perf_counter()
  self.stats['input_ms']=(self.begin_time-self.start)*1000
  self.stats['input_device']=str(args[0].device)
 def end(self,mod,args,res):
  self.sync();self.end_time=perf_counter()
  self.stats['forward_ms']=(self.end_time-self.begin_time)*1000
 def predict(self,b):
  import torch
  self.start=perf_counter();self.stats=dict(device=self.device,label=self.label)
  if self.device=='cuda':torch.cuda.reset_peak_memory_stats()
  if self.device=='cuda':
   import cuda_reports
   with cuda_reports.accelerate(self.stats):res=self.eng.predict(validate(b))
  else:res=self.eng.predict(validate(b))
  m=res.metrics
  self.stats['post_ms']=(perf_counter()-self.end_time)*1000
  y=phys(m.total_head_m,m.driving_torque_n_m,m.feature_velocity_m_s)
  self.full=np.array([np.nan_to_num(res.fields_physical[k]) for k in NAMES],dtype=np.float32)
  self.mask=res.blade_mask
  f=np.array([resample(k) for k in self.full])
  if self.device=='cuda':self.stats['peak_mib']=round(torch.cuda.max_memory_allocated()/2**20)
  return y,f
if __name__=='__main__':
 psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 print('available',active()['ram'],flush=True)
 need(active()['ram']>1650,'内存不足')
 model=Native('f41cd5fd2e495537','cuda')
 print(model.label,model.load_ms,flush=True)
 for key in ('1217193218-d50637d','1217193026-06a023b'):
  y,f=model.predict(read(HOME/'views'/key/'blade_params.json'))
  ref=read(HOME/'views'/key/'scene.json')['y'];print(model.stats,model.full.shape,y,flush=True)
  print('relative errors', {k:abs(y[k]/ref[k]-1) for k in y},flush=True)

