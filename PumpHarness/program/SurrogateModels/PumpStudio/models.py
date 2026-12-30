from physics import *
from scipy.spatial.distance import cdist
from scipy.interpolate import PchipInterpolator

def stats(yt,yp,reference):
 from train_evaluate import trend_statistics
 ret={}
 for k in ALIAS[:3]:
  t=trend_statistics([i[k] for i in yt],[i[k] for i in yp],max(.0001,.01*np.median([abs(i[k]) for i in reference])))
  ret[k]=dict(rank=t['pairwise_accuracy'],pairs=t['pair_count'],mape=t['mape_percent'],ties=t['prediction_tie_count'])
 return ret
class Emulator:
 def __init__(self,model):
  self.info=meta(model,'model');path=HOME/'models'/model;self.sha=sha(path/'weights.npz');need(self.sha==self.info['sha'],'权重 SHA 发生变化')
  with np.load(path/'weights.npz') as z:
   for k in z.files:setattr(self,k,z[k])
  self.b=read(path/'blade_params.json') if self.info['kind']!='blade' else None
  if self.b:need(sha(path/'blade_params.json')==self.info['blade_sha'],'叶型 SHA 变化')
 def predict(self,x,fields=True):
  kind=self.info['kind'];v=vec(x) if kind=='blade' else np.array([float(x)])
  if kind!='blade':need(self.info['lo']<=v[0]<=self.info['hi'],'选择训练范围内的稳态点')
  if self.info['method']=='PCHIP':
   a=PchipInterpolator(self.X[:,0],self.y)(v[0]);f=PchipInterpolator(self.X[:,0],self.F,axis=0)(v[0]).astype('f') if fields else None
  else:
   w=np.exp(-cdist(((v-self.mean)/self.scale)[None],self.X,'sqeuclidean')[0]/(2*self.width**2))@self.inv;w+=(1-w.sum())/len(w);a=w@self.y;f=np.tensordot(w.astype('f'),self.F,(0,0)) if fields else None
  rpm=float(v[0]) if kind=='speed' else 210;q=float(v[0]) if kind=='flow' else Q*rpm/210
  return phys(*a,q,rpm),f

def train(data,name,method):
 d=HOME/'datasets'/data;m=HOME/'models'/name;src=meta(data,'data');need(sha(d/'database.json')==src['sha'],'数据库版本不符');doc=read(d/'database.json');need(sha(d/'fields.npy')==doc['fields_sha'],'流场校验失败');A=np.load(d/'fields.npy',mmap_mode='r');rows=doc['rows'];train_ids=[i for i,r in enumerate(rows) if r['split']=='train'];test=[i for i,r in enumerate(rows) if r['split']=='validation'];kind=doc['kind'];need(len(train_ids)>=4 and len(test)>=2,'验证样本不足');m.mkdir(exist_ok=True,parents=True)
 X=np.array([rows[i]['x'] for i in train_ids]);y=np.array([[rows[i]['y'][k] for k in ['H','T','U']] for i in train_ids]);F=A[train_ids];info=dict(id=name,name=('叶型' if kind=='blade' else '定叶型 · '+('变流量' if kind=='flow' else '相似转速'))+' / '+method+' · '+(name.split('-')[1] if '-' in name else name),kind=kind,method=method,source=doc['source'],data=data,database_sha=src['sha'],n=len(X),nval=len(test),rpm=210 if kind!='speed' else None,q=Q if kind=='blade' else None)
 if kind!='blade':
  need(sha(d/'blade_params.json')==doc['blade_sha'],'数据与固定叶片不符');write(m/'blade_params.json',read(d/'blade_params.json'));info.update(lo=float(X.min()),hi=float(X.max()),points=[r['x'][0] for r in rows],blade_sha=sha(m/'blade_params.json'))
 if method=='PCHIP':
  need(kind!='blade' and np.all(np.diff(X[:,0])>0),'PCHIP 用于一维单调采样');np.savez(m/'weights.npz',X=X,y=y,F=F)
 else:
  need(method in ['KRR','RBF'],'训练器不支持该方法');mean=X.mean(0);scale=np.maximum(X.std(0),1e-10);X=(X-mean)/scale;D=cdist(X,X,'sqeuclidean');width=np.sqrt(np.median(D[D>0]));reg=.012 if method=='KRR' else 1e-6;inv=np.linalg.inv(np.exp(-D/(2*width**2))+reg*np.eye(len(X)));np.savez(m/'weights.npz',X=X,y=y,F=F,mean=mean,scale=scale,width=width,inv=inv);info.update(width=float(width),reg=reg)
 info.update(sha=sha(m/'weights.npz'),status='validating');register(name,'model',info);net=Emulator(name);val=[];err=[]
 for i in test:
  row=rows[i];x=reconstruct(row['x']) if kind=='blade' else row['x'][0];pred,f=net.predict(x);val.append(dict(id=row['id'],truth=row['y'],pred=pred));b=x if kind=='blade' else net.b;ok=~surface(b).contains(grid(GEOM,SH)[-1]);ref=A[i][:,ok];err.append(np.sqrt(np.mean((ref-f[:,ok])**2,1))/np.maximum(np.percentile(abs(ref),95,axis=1),1e-8)*100)
 info.update(validation=val,metrics=stats([v['truth'] for v in val],[v['pred'] for v in val],[rows[i]['y'] for i in train_ids]),field=dict(zip(NAMES,np.mean(err,0).tolist())),status='validated');write(m/'model.json',info);register(name,'model',info);return info

OBJECTIVES={'eta':'maximize','U':'minimize'}
def design_score(y,min_head):
 # Both components are minimized. Head influences feasibility alone.
 return (-float(y['eta']),float(y['U'])),max(0.,min_head-y['H'])+max(0.,y['eta']-1.)
def weighted(p):return p.objectives[0]/.75+p.objectives[1]/1.6
def optimise(model,cfg,folder):
 from evolution import _select_population,non_dominated_sort
 from types import SimpleNamespace
 method=cfg.get('optimizer','NSGA-II');need(method in ('NSGA-II','LHS','加权和'),'未知优化方法');n=int(cfg.get('pop',16));gens=int(cfg.get('gens',5));need(4<=n<=64 and 1<=gens<=60,'种群 4–64，代数 1–60');rng=np.random.default_rng(42);pool=[];archive=[];a=anchors();threshold=float(cfg.get('minHead',.14));need(0<threshold<1,'扬程约束无效')
 rejected=[]
 def evaluate(w,g):
  for attempt in range(33):
   try:
    b=custom({'weights':w})
    break
   except ValueError as exc:
    rejected.append(dict(g=g,weights=w.tolist(),reason=str(exc)))
    if attempt==32:
     write(folder/'geometry_rejections.json',rejected)
     raise ValueError('本轮连续 33 次采样未通过几何检查，已保留参数和原因。') from exc
    w=rng.dirichlet(np.ones(a.shape[0]))
  y=(model.predict(b,False) if isinstance(model,Emulator) else model.predict(b))[0];obj,v=design_score(y,threshold);return SimpleNamespace(w=w,y=y,b=b,objectives=obj,constraint_violation=v,g=g)
 for g in range(gens):
  new=[]
  if g==0 or method=='LHS':
   from evolution import _latin_hypercube
   sample=-np.log(np.maximum(_latin_hypercube(rng,n,16),1e-12))**1
  for j in range(n):
   if (folder/'cancel.flag').exists():raise RuntimeError('已停止优化')
   if not pool or method=='LHS':w=sample[j]
   else:
    def parent():return pool[min(rng.choice(len(pool),2,replace=False),key=lambda i:(ranks[i],-crowd[i]))].w
    mix=rng.random(16);w=mix*parent()+(1-mix)*parent();k=rng.integers(16);w[k]*=np.exp(rng.normal(0,1.1));w[rng.random(16)<.06]=.0001
   w=w/w.sum();p=evaluate(w,g);new.append(p);archive.append(p)
   write(folder/'optimization_progress.json',dict(geometry_rejected=len(rejected),generation=g+1,evaluations=len(archive),budget=gens*n))
  both=pool+new;selected,_,_=_select_population(both,n)
  if method=='加权和':selected=sorted(range(len(both)),key=lambda j:(both[j].constraint_violation,weighted(both[j])))[:n]
  pool=[both[j] for j in selected];_,ranks,crowd=_select_population(pool,len(pool))
 keep=[i for i,p in enumerate(archive) if p.constraint_violation==0];need(keep,'本轮未找到满足扬程和效率范围的设计');obj=np.array([archive[i].objectives for i in keep]);idx=non_dominated_sort(obj,np.zeros(len(obj)))[0];front=[keep[i] for i in idx];z=obj[idx];score=np.linalg.norm((z-z.min(0))/np.maximum(np.ptp(z,axis=0),1e-10),axis=1);best=front[int(score.argmin())] if method!='加权和' else min(front,key=lambda i:weighted(archive[i]));p=archive[best];info=dict(protocol='eta_up_U_down_v2',geometry_rejections=rejected,objectives=OBJECTIVES,head_role='constraint_only',selection='weighted' if method=='加权和' else 'normalized_distance_to_max_eta_min_U',method=method,candidates=len(archive),front=front,selected=best,minHead=threshold,results=[dict(weights=i.w.tolist(),y=i.y,g=i.g,violation=i.constraint_violation) for i in archive]);write(folder/'pareto.json',info);return p.b,info

def similar(folder,b,y,f,cfg):
 rpm=sorted(set(float(i) for i in cfg.get('speeds',[180,190,200,210,220,230,240])));need(6<=len(rpm)<=31 and all(90<=i<=360 for i in rpm),'请输入 6 至 31 个不同转速，范围 90–360 rpm');rows=[];arr=[]
 for i,n in enumerate(rpm):
  k=n/210;v=phys(y['H']*k*k,y['T']*k*k,y['U']*k,Q*k,n);rows.append(dict(id='N%g'%n,x=[n],y=v,split='validation' if i in [1,len(rpm)-2] else 'train'));p=f.copy();p[:3]*=k;z=np.linspace(0,.125,SH[-1]);p[3]=101325-RHO*G*z+(p[3]-101325+RHO*G*z)*k*k;arr.append(p)
 save_data(folder,rows,arr,'speed','新设计 · 等流量系数相似换算（非 CFD）',[dict(base=y,method='Q~n, H/T~n², P~n³, U~n, eta constant. p reference 101325 Pa at z=0, hydrostatic correction.')],b)
if __name__=='__main__':
 for data,method in [('blade-check','KRR'),('flow-check','PCHIP')]:print(train(data,'preview-'+data,method)['metrics'])

