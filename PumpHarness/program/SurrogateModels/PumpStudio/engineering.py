"""Isolated adapters for existing CAD, Fluent and neural training entry points."""
from common import *
import math,shutil
def strict(history,*args,**kwargs):
 if len(history)<90:return False,{'required':9000}
 last=history[-6:];checks={}
 for k in ['head_m','eta_h','torque_drive_nm']:
  v=[p.get(k) for p in last]
  if not all(isinstance(x,(float,int)) and math.isfinite(x) for x in v):return False,{'invalid':k}
  checks[k]=(max(v)-min(v))/max(abs(sum(v)/6),1e-12)
 ok=all(p['head_m']>0 and 0<p['eta_h']<=1 and p['torque_drive_nm']<0 and abs(p['mass_imbalance_rel'])<=.002 and abs(p['outlet_flow_error_rel'])<=.002 for p in last)
 return ok and max(checks.values())<=.05,checks
def solve(case,q):
 op=case/'operating.json'
 write(op,dict(rpm=210,outlet_flow_m3_s=q/1000,max_iterations=16000))
 subprocess.run([sys.executable,'-X','utf8',str(CAMP/'run_cfd_case.py'),'--case',str(case),'--operating',str(op),'--max-iterations','16000','--minimum-iterations','9000','--cores','4'],cwd=ROOT,check=True)
 if not read(case/'dataset/operating_conditions.json')['training_eligible']:raise RuntimeError('该点未达到收敛要求，保留计算记录')
def cad_mesh(stage,folder,b):
 from BladeSOP.jobs import runtimes
 inp=folder/'blade_params.json';case=folder/'case'
 if stage=='cad':
  write(inp,b);cmd=[runtimes()['cad_python'],'-X','utf8','-m','BladeSOP','blade','--input',str(inp),'--output',str(case),'--scale','1000']
 else:
  if read(inp)!=b:raise ValueError('建模参数已变化')
  cmd=[sys.executable,'-X','utf8','-m','BladeSOP','mesh','--case',str(case)]
 subprocess.run(cmd,check=True,cwd=ROOT)
 if stage=='cad':
  from geometry_rules import register_solid
  register_solid(folder)
def grid_audit():
 p=CAMP/'mesh_independence/TR17/summary.json';d=read(p);m=read(ROOT/'mesh_defaults.json');s=d['selection']
 if s['state']!='selected' or d['selected_mesh_size_m']!=m['maximum_size_m'] or s['selected_cells']!=m['reference_cells'] or d['protocol_sha256']!=m['protocol_sha256']:raise ValueError('网格策略绑定变化')
 return dict(case='TR17',sha=sha(p),reference=s['selected_grid'],cells=s['selected_cells'],size=d['selected_mesh_size_m'],levels=[dict(name=v['name'],cells=v['cells'],**v['metrics']) for v in d['levels'].values()],criterion=d['criterion'])
def extract(case,b,expected=None):
 from physics import np,need,phys,grid,surface,GEOM,SH,cKDTree,wall_distance,trapezoid_weights,weighted_quantile
 d=case/'dataset';c=read(d/'operating_conditions.json');y=read(d/'fluent_performance.json')
 need(c['rated_rpm']==210 and c['rho_kg_m3']==10650 and c['mu_pa_s']==.0016 and c['g_m_s2']==9.8 and math.isclose(c['omega_rad_s'],-7*math.pi) and c['velocity_frame']=='absolute' and c['pressure_kind']=='absolute_static_pressure_pa' and c['mesh_sha256']==sha(case/'mesh/min_mixed_full_annulus.msh'),'工况与网格绑定异常')
 if expected is not None:need(math.isclose(c['rated_qv_m3_s']*1000,expected,rel_tol=1e-8),'流量输入与该点设定不同')
 need(c['training_eligible'] and c['engineering_accepted'] and not c['smoke_test'] and c['csv_sha256']==sha(d/'flow_field.csv') and read(d/'blade_params.json')==b and strict(y['history'])[0],'工况或收敛校验异常')
 a=np.loadtxt(d/'flow_field.csv',delimiter=',',skiprows=1);need(a.shape==(c['cell_count'],8),'场列数异常')
 keys=[x.strip() for x in (d/'flow_field.csv').open(encoding='ascii').readline().split(',')]
 x,yc,z,u,v,uz,p=[a[:,keys.index(k)] for k in ['x-coordinate','y-coordinate','z-coordinate','x-velocity','y-velocity','z-velocity','absolute-pressure']]
 r,t,zg,xyz=grid(GEOM,SH);ang=np.arctan2(yc,x);rr=np.hypot(x,yc);al=ang%(math.pi/3);dist,ix=cKDTree(np.c_[rr*np.cos(al),rr*np.sin(al),z]).query(xyz,k=6);w=1/(dist+1.e-8)**2;w/=w.sum(axis=-1,keepdims=True);f=np.array([(k[ix]*w).sum(-1) for k in [u*np.cos(ang)+v*np.sin(ang),v*np.cos(ang)-u*np.sin(ang),uz,p]],dtype='f')
 s=surface(b);solid=s.contains(xyz);dd=wall_distance(solid,GEOM,s,.003);near=(dd>0)&(dd<=.003)&~solid
 w=((r*trapezoid_weights(len(r)))[:,None,None]*trapezoid_weights(len(t))[None,:,None]*trapezoid_weights(len(zg))[None,None,:])[near]
 vel=np.sqrt(f[0]**2+(f[1]-c['omega_rad_s']*r[:,None,None])**2+f[2]**2)[near];U=.45*np.average(vel,weights=w)+.35*weighted_quantile(vel,w,.95)+.2*vel.max()
 return phys(y['head_m'],y['torque_drive_nm'],U,c['qv_m3_s']*1000),f
def batch(folder,b,values,dest):
 from physics import save_data,need
 points=sorted(set(map(float,values)));need(6<=len(points)<=31 and all(0<q<=15 for q in points),'工况数据库需 6 至 31 个不同流量，单位 L/s')
 raw=[];proof=[]
 for i,q in enumerate(points):
  if (folder/'cancel.flag').exists():raise RuntimeError('已请求停止')
  d=folder/('op_%02d'%i);d.mkdir(exist_ok=True)
  case=d/'case'
  if not (case/'cad_audit.json').exists():cad_mesh('cad',d,b)
  if not (case/'mesh/min_mixed_full_annulus.msh').exists():cad_mesh('mesh',d,b)
  if not (case/'dataset/operating_conditions.json').exists():solve(case,q)
  y,f=extract(case,b,q);raw.append((y['q'],y,f));proof.append(dict(case=str(case),requested=q,actual=y['q'],meta=sha(case/'dataset/operating_conditions.json')))
 raw.sort(key=lambda t:t[0]);rows=[dict(id='Q%02d'%i,x=[q],y=y,split='validation' if i in (1,len(raw)-2) else 'train') for i,(q,y,f) in enumerate(raw)]
 save_data(dest,rows,[v[2] for v in raw],'flow','自定义叶片 / 210 rpm · Fluent',proof,b)
def neural(folder,method,cfg):
 if not all((HOME/'fields'/('TR%02d'%i)/'flow_field.csv').is_file() for i in range(1,21)):
  raise FileNotFoundError('神经算子训练需要 TR01–20，请先运行 python fetch_data.py')
 plan=read(EXP/'plan.json')
 if sha(EXP/'plan.json')!=SHA:raise ValueError('RCM 计划变更')
 n=int(cfg.get('epochs',1500));seed=int(cfg.get('seed',42))
 if n<25 or n>5000 or n%25 or not 0<=seed<=2147483647:raise ValueError('轮次须为 25 的倍数，范围 25–5000')
 folder.mkdir(exist_ok=True,parents=True)
 if method=='HFB-CFNO':conf=read(SAMPLE/'best/trial_config.json')
 else:
  t=next(i for i in plan['trials'] if 'RCM-'+i['variant']==method)
  conf=dict(trainer_parameters=t['trainer_parameters'],training={k:v for k,v in t['training'].items() if k not in ('epochs','eval_interval','checkpoint_interval')})
  write(folder.parent/'architecture_config.json',dict(architecture=t['architecture'],plan_sha256=SHA))
 conf['training'].update(min_epochs=n,lr_decay_epochs=n,early_stopping_patience=0);conf['trainer_parameters'].update(slice_batch_size=4,cuda_memory_fraction=.72)
 write(folder/'trial_config.json',conf)
 subprocess.run([sys.executable,'-X','utf8',str(HERE/'engineering.py'),'train',str(folder),method,str(n),str(seed)],env={k:v for k,v in os.environ.items() if k!='CUDA_VISIBLE_DEVICES'},cwd=ROOT,check=True)
 if method.startswith('RCM-'):shutil.copyfile(folder.parent/'architecture_config.json',folder/'architecture_config.json')
 if not (folder/'best_checkpoint.pt').is_file():raise ValueError('训练未产生最佳权重')
if __name__=='__main__' and sys.argv[1]=='train':
 os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 folder,method,n,seed=Path(sys.argv[2]),*sys.argv[3:]
 if method.startswith('RCM-'):
  from rcm_local_operator import install_operator
  install_operator(read(folder.parent/'architecture_config.json')['architecture'])
 import torch
 torch.cuda.set_per_process_memory_fraction(.72,0)
 def worker(args):
  import runpy
  sys.argv=args
  runpy.run_path(args[0],run_name='__main__')
 worker([str(CAMP/'train_evaluate.py'),'develop','--manifest',str(CAMP/'manifest.json'),'--output',str(folder),'--profile','baseline','--config',str(folder/'trial_config.json'),'--seed',seed,'--split-seed','42','--epochs',n,'--grid-size','64','--device','cuda','--cpu-threads','2','--eval-interval','25','--checkpoint-interval','25'])

