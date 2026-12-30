"""A single bounded, short-lived inference worker per deployed model. No LLM calls."""
from common import *
import psutil,traceback
def main():
 import engine,views
 from native import Native
 psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 cached=None
 for raw in sys.stdin:
  job=raw.strip()
  if job=='exit':return
  try:
   row=sql('select * from jobs where id=?',job)[0];cfg=json.loads(row['config'])
   if json.loads(row['plan'])!=['predict'] or cfg['mode']!='manual' or row['status']!='starting':raise ValueError('任务状态变化')
   engine.update(job,'running','predict','加载部署权重' if not cached else '重用部署权重')
   d=HOME/'runs'/job;start=time.perf_counter();live=active()
   log(job,'开始',step='predict',resources=live)
   name=cfg['model'];mode=cfg.get('device','auto')
   if cached is None:
    if live['ram']<1150:raise MemoryError('当前可用内存不足')
    cached=Native(name,mode);load=cached.load_ms
   else:load=0.
   if name!=cached.info['id'] or cached.sha!=sha(cached.info['path']):raise ValueError('模型文件发生变化，请重新部署')
   if cached.device=='cuda' and (live['pid'] or live['state']=='running'):raise ValueError('训练占用显卡，请等待资源释放')
   if (d/'cancel.flag').is_file():engine.update(job,'cancelled','predict');continue
   engine.update(job,'running','predict',cached.label+' · 计算几何、前向与水力指标')
   v=views.predict(job,cfg,model=cached)
   perf=dict(cached.stats,load_ms=load,warm=not load,worker_ms=(time.perf_counter()-start)*1000)
   write(d/'timing.json',perf)
   msg=v['title']+' · '+engine.short(v['y'])+' · '+cached.device.upper()+' 前向 %.3f s'%(perf['forward_ms']/1000)
   ctx=dict(model=name,sha=cached.sha,view=job,done=['predict'],last=msg,timing=perf)
   if (d/'cancel.flag').is_file():engine.update(job,'cancelled','predict');continue
   write(d/'context.json',ctx);log(job,'步骤完成',step='predict',message=msg,timing=perf)
   engine.complete(job,ctx,msg)
  except Exception as exc:
   (HOME/'runs'/job/'failure.log').write_text(traceback.format_exc(),encoding='utf8')
   engine.update(job,'failed','predict',str(exc)[:340]);log(job,'预测失败',error=str(exc)[:340]);return
  finally:
   print('DONE '+job,flush=True)
if __name__=='__main__':main()

