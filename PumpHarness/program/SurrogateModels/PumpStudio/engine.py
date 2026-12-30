from agent import *
import qwen_runtime as qr

import traceback,psutil,urllib.request as http,shutil
HEAVY={'cad','mesh','solve'}
def inspect():
 v=active()
 try:v['nvidia']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,temperature.gpu','--format=csv,noheader'],timeout=5,creationflags=subprocess.CREATE_NO_WINDOW).decode().strip()
 except Exception:v['nvidia']='CPU 环境或未识别 NVIDIA 显卡'
 try:
  with http.urlopen('http://127.0.0.1:8865/health',timeout=1) as r:v['monitor_ok']=r.status==200
 except OSError:v['monitor_ok']=False
 return v
def enqueue(plan,cfg,task,mode='manual'):
 if mode not in ('manual','qwen','chat'):raise ValueError('未知调度方式')
 if mode=='manual':check(plan,cfg)
 if mode=='qwen' and plan:check(plan,cfg)
 if len(task)>900:raise ValueError('指令请控制在 900 字以内')
 job=uid();d=HOME/'runs'/job;d.mkdir()
 cfg={**cfg,'mode':mode,'supervisor':qr.validate(cfg.get('supervisor') or qr.prefs())};write(d/'input.json',dict(task=task,plan=plan,config=cfg))
 sql('insert into jobs values(?,?,?,?,?,?,?,?)',job,now(),'queued',task,dump(cfg),dump(plan),'','')
 log(job,'人员提交',plan=plan,task=task,mode=mode);return job
def update(job,status,step,detail=''):
 sql('update jobs set status=?,step=?,detail=? where id=?',status,step,detail,job)
def acknowledge(job,action):
 row=sql('select * from jobs where id=?',job)[0];d=HOME/'runs'/job
 if action=='cancel':
  if row['status'] in ('complete','cancelled'):return
  (d/'cancel.flag').touch()
  for case in d.glob('**/case/cfd'): (case/'stop.flag').touch()
  if (HOME/'models'/job/'neural').is_dir():(HOME/'models'/job/'neural/stop.flag').touch()
  if row['status'] not in ('running','starting'):update(job,'cancelled',row['step'])
 elif action=='approve' and row['status']=='review':
  write(d/(row['step']+'.approved'),dict(time=now(),config_sha=sha(d/'input.json'),plan=row['plan']));update(job,'queued',row['step'])
 elif action=='retry' and row['status'] in ('failed','interrupted','waiting'):update(job,'queued',row['step'])
 else:raise ValueError('任务状态已变化')
 log(job,'人员操作',action=action)
def complete(job,ctx,txt):
 update(job,'complete','done',txt);log(job,'完成',message=txt,context=ctx)
 sql('insert or replace into memory values(?,?,?,?)','run-'+job,'执行记录',now(),job+' '+txt+' '+dump({k:v for k,v in ctx.items() if k in ['model','design','curve','view','report','flow']}))
def allowed(step,cfg,ctx):
 v=active();method=cfg.get('method','KRR')
 heavy=step in HEAVY or (step=='conditions' and cfg.get('source')=='fluent') or (step=='fit' and method not in ['KRR','RBF'])
 if heavy:
  if v['pid'] or v['state'] not in ('complete','completed','datasets_complete','stopped_at_checkpoint','user_paused','paused') or any((p.info['name'] or '').lower().startswith('fluent') for p in psutil.process_iter(['name'])):return '等待 训练 及 Fluent 释放计算资源'
  if shutil.disk_usage(HOME).free<30*2**30:return '工作盘预留 30 GiB'
 required=1050
 if step=='agent':return qr.resource(cfg.get('supervisor') or qr.prefs(),v)
 if step in ['design','predict','deploy'] and not sql("select 1 from registry where id=? and kind='model'",ctx.get('model') or cfg.get('model','')):required=1840
 if heavy:required=2400 if step=='cad' else 3600
 if step in ['inspect','repair','review','grid']:required=500
 if v['ram']<required:return f"可用内存 {v['ram']} MiB，等待 {required} MiB"
 return ''
def perform(job,k,c,ctx,d):
 if k=='inspect':
  x=inspect();write(d/'inspection.json',x);return '训练 · '+x['state']+' · '+str(x['trial'].get('completed_epochs'))+' 轮 · '+(x['nvidia'] or '显卡待检查')
 if k=='repair':return inspect()['nvidia']
 if k=='review':return '人员已审核'
 import engineering as eng
 if k=='grid':
  x=eng.grid_audit();write(d/'grid.json',x);return 'TR17 实算网格复核 · '+str(len(x['levels']))+' 组，选用 '+str(x['cells'])+' 单元'
 from views import (dataset,train,load_model,save_design,save_view,predict,optimise,history,load_design,similar,Emulator,custom,np)
 dst=HOME/'datasets';model=ctx.get('model') or c.get('model');method=c.get('method','KRR')
 if k=='dataset':
  dataset(dst/(job+'-blade'));ctx['data']=job+'-blade';return '已核对 20 例样例场和几何 · 16 训练 / 4 验证'
 if k=='fit':
  if method in ('KRR','RBF'):r=train(ctx['data'],job+'-blade',method);ctx['model']=r['id'];return method+' · '+display(r['metrics'])
  path=HOME/'models'/job;write(path/'branch.json',dict(arch=method));eng.neural(path/'neural',method,c);ctx['model']=job;return '已完成 '+method+' 固定 16/4 训练'
 if k=='deploy':
  net=load_model(model,c.get('device','auto'))
  if net.info['kind'] not in ('native','blade'):raise ValueError('请部署固定工况的叶型模型')
  ctx.update(model=model,sha=net.sha);binding=dict(id=model,sha=net.sha,q=Q,rpm=210,rho=10650,mu=.0016);write(d/'deployment.json',binding);store('deployment',binding);return '本地部署 · '+net.info['name']+' · '+net.sha[:12]
 if k=='predict':
  v=predict(job,c);ctx.update(model=c['model'],view=job);return v['title']+' · '+short(v['y'])
 if k=='design':
  net=load_model(model,c.get('device','auto'))
  if net.sha!=ctx['sha']:raise ValueError('部署后权重变化')
  blade,front=optimise(net,c,d);y,f=net.predict(blade)
  save_design(job,blade,net.info['name'],model,y,f)
  native=net.info['kind']=='native'
  save_view(job,blade,y,net.full if native else f,net.info['name']+' · 候选设计','代理预测 · '+front['method'],net.mask if native else None,model,net.stats if native else None)
  ctx.update(design=job,view=job)
  return '效率 ↑  特征流速 ↓  H ≥ '+str(front['minHead'])+' m · '+str(front['candidates'])+' 个候选 · '+str(len(front['front']))+' 个非支配解 · '+short(y)
 if k=='archive':
  name=job+'-archive';history(dst/name);ctx['flow']=name;return '核验 12 组 Fluent 数据及配对速度压力场'
 if k=='conditions':
  name=job+'-op';key=ctx.get('design') or c.get('saved');b,y,f=load_design(key);ctx['design']=key
  if c.get('source')=='fluent':eng.batch(d,b,c['flows'],dst/name)
  else:similar(dst/name,b,y,f,c)
  ctx['flow']=name;return meta(name,'data')['source']+' · '+str(meta(name,'data')['count'])+' 点'
 if k=='curve':
  r=train(ctx['flow'],job+'-op',c.get('curveMethod','PCHIP'));ctx['curve']=r['id'];return r['name']+' · '+display(r['metrics'])
 if k=='analyse':
  m=Emulator(ctx['curve']);t=m.info['points'];curve=[m.predict(a,False)[0] for a in t];write(d/'curve.json',curve)
  a=t[len(t)//2];y,f=m.predict(a);save_view(job+'-op',m.b,y,f,m.info['name'],m.info['source']);ctx['opview']=job+'-op'
  if c.get('comparison') and m.info['kind']=='speed':
   history(dst/(job+'-archive'));r=train(job+'-archive',job+'-real','PCHIP');ctx['comparison']=r['id'];predict(job+'-real',dict(model=r['id'],point=r['points'][6]));log(job,'独立工况复核',metrics=r['metrics'])
  return '分析 '+str(len(curve))+' 个稳态点，中心点 '+short(y)
 if k=='pdf':
  from report import build
  ctx['report']=str(build(job,ctx));return 'PDF 已归档'
 if k in ('cad','mesh'):eng.cad_mesh(k,d,custom(c));return NODES[k]+'已完成'
 if k=='solve':eng.solve(d/'case',float(c.get('flow',Q)));return '已验收 Fluent 出口流量和水力监测序列'
 if k=='post':
  b=read(d/'blade_params.json');y,f=eng.extract(d/'case',b,float(c.get('flow',Q)));save_view(job,b,y,f,'Fluent · 单工况','新建 CFD 结果');ctx['view']=job;return short(y)
 raise ValueError(k)
def short(y):return 'H %.4f m · η %.2f%% · U* %.3f m/s'%(y['H'],y['eta']*100,y['U'])
def display(m):return 'H / η / U* 排序 '+' / '.join('—' if m[k]['rank']==None else '%.1f%%'%(100*m[k]['rank']) for k in ['H','eta','U'])
def execute(job):
 d=HOME/'runs'/job;row=sql('select * from jobs where id=?',job)[0];c=json.loads(row['config']);task=row['task'];plan=json.loads(row['plan']);ctx=read(d/'context.json') if (d/'context.json').exists() else {'done':[]}
 def wait(k):
  if (d/'cancel.flag').exists():update(job,'cancelled',k);return True
  msg=allowed(k,c,ctx)
  if msg:update(job,'waiting',k,msg);return True
  return False
 k='agent'
 try:
  if c['mode']!='manual' and not (d/'qwen.json').exists():
   if wait(k):return
   choice=c.get('supervisor') or qr.prefs()
   control=dict(selection=choice,cancel=d/'cancel.flag')
   update(job,'running',k,qr.LABELS[choice['model']]+' · '+qr.devices()[choice['device']]['name']+' · 正在生成')
   if c['mode']=='chat':
    a=infer(task,**control);write(d/'qwen.json',a);log(job,'Qwen 对话',**a);complete(job,ctx,a['output']);return
   opt=[name for name in TEMPLATES ]+['待确认']
   if plan:opt=['按指定顺序执行','待确认']
   a=infer(task+(' 已编排：'+'、'.join(NODES[k] for k in plan) if plan else ''),opt,**control)
   a['options']=opt;a['nodes']=[] if a['output']=='待确认' else plan or TEMPLATES[a['output']]
   write(d/'qwen.json',a);log(job,'Qwen 规划',**a)
  if (d/'qwen.json').exists():
   a=read(d/'qwen.json')
   if c['mode']=='chat':complete(job,ctx,a['output']);return
   if a['output']=='待确认':
    reason='请说明执行目标，或选择工作流。'
    update(job,'clarify','agent',reason);log(job,'待确认',message=reason);return
   plan=a['nodes'];sql('update jobs set plan=? where id=?',dump(plan),job)
  check(plan,c)
  for k in plan:
   if k in ctx['done']:continue
   if (k=='review' or k=='repair' or k in HEAVY or (k=='conditions' and c.get('source')=='fluent') or (k=='fit' and c.get('method','KRR') not in ('KRR','RBF'))) and not (d/(k+'.approved')).exists():
    update(job,'review',k,'请审核 '+NODES[k]+' 的输入与计算预算');return
   if wait(k):return
   update(job,'running',k,NODES[k]);log(job,'开始',step=k,resources=active())
   txt=perform(job,k,c,ctx,d)
   if (d/'cancel.flag').exists():update(job,'cancelled',k);return
   ctx['done'].append(k);ctx['last']=txt;write(d/'context.json',ctx);log(job,'步骤完成',step=k,message=txt)
  complete(job,ctx,ctx['last'])
 except Exception as ex:
  fault(job,k,ex,d,c)
def fault(job,k,ex,d,c):
 msg=str(ex)[:450];(d/'failure.log').write_text(traceback.format_exc(),encoding='utf8');log(job,'故障',step=k,error=msg)
 if (d/'cancel.flag').exists():update(job,'cancelled',k);return
 try:
  v=inspect();log(job,'页面工具诊断',result=v)
  if c.get('auto',False) and not (d/(k+'.once')).exists() and active()['ram']>=1350 and k!='agent':
   (d/(k+'.once')).touch();a=infer('故障 '+msg+'；监控 '+str(v['monitor_ok'])+'；显卡 '+v['nvidia']+'。选择后续措施',['核对输入','复查资源','等待审核','重试一次'] if isinstance(ex,(TimeoutError,PermissionError)) else ['核对输入','复查资源','等待审核'],selection=c.get('supervisor') or qr.prefs(),cancel=d/'cancel.flag');log(job,'Qwen 故障处置',**a);msg+=' · '+a['output']
   if a['output']=='重试一次' and k in ['inspect','dataset','predict','archive','analyse']:update(job,'queued',k,msg);return
   if a['output']=='复查资源':log(job,'二次资源核验',result=inspect())
   if a['output']=='核对输入':log(job,'输入核验',sha=sha(d/'input.json'),plan=read(d/'input.json')['plan'])
 except Exception as dx:log(job,'诊断记录',error=str(dx)[:180])
 update(job,'failed',k,msg)
if __name__=='__main__':
 psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS);execute(sys.argv[1])

