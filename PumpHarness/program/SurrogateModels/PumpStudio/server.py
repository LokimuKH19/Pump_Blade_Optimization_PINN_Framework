from engine import *
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
import secrets,threading,mimetypes,socket
PORT=8867
ORIGIN='http://127.0.0.1:8867'
TOKEN=secrets.token_hex(24)
from inference_pool import Pool
wake=threading.Event()
def manage():
 pool=Pool()
 while True:
  try:
   pool.idle()
   jobs=sql("select * from jobs where status in ('queued','waiting','starting','running') order by case when status in ('running','starting') then 0 when status='queued' then 1 else 2 end,created")
   for row in jobs:
    job=row['id'];path=HOME/'runs'/job;receipt=path/'process.json'
    if row['status'] in ('starting','running'):
     if receipt.exists():
      v=read(receipt)
      try:
       p=psutil.Process(v['pid'])
       if abs(p.create_time()-v['created'])<.1 and (job in p.cmdline() or (v.get('worker') and str(HERE/'predictor.py') in p.cmdline())):break
      except psutil.Error:pass
     update(job,'interrupted',row['step'],'执行器已退出，可从最近完成模块恢复');continue
    cfg=json.loads(row['config']);ctx=read(path/'context.json') if (path/'context.json').is_file() else {}
    manual=cfg.get('mode')=='manual' and json.loads(row['plan'])==['predict'] and not sql("select 1 from registry where id=? and kind='model'",cfg.get('model',''))
    if manual:
     v=active();reason=''
     if cfg.get('device')=='cuda' and (v['pid'] or v['state']=='running'):reason='等待训练释放 GPU，可停止此任务后选 CPU'
     elif v['ram']<(1050 if pool.ready() else 1660):reason='等待可用物理内存'
     if reason:
      if row['detail']!=reason:update(job,'waiting','predict',reason)
      continue
    elif row['status']=='waiting':
     reason=allowed(row['step'],cfg,ctx)
     if reason:
      if reason!=row['detail']:update(job,'waiting',row['step'],reason)
      continue
    with db() as c:
     if not c.execute("update jobs set status='starting' where id=? and status in ('queued','waiting')",(job,)).rowcount:continue
    if manual:
     try:pool.dispatch(job,cfg,receipt)
     except Exception as e:
      pool.close();update(job,'failed','predict',str(e)[:200])
     if sql('select status from jobs where id=?',job)[0]['status'] in ('starting','running'):update(job,'interrupted','predict','推理进程退出，请核对控制台记录')
     break
    pool.close()
    exe=Path(sys.executable).with_name('python.exe')
    with (path/'console.log').open('ab') as f:
     p=subprocess.Popen([str(exe),'-X','utf8',str(HERE/'engine.py'),job],cwd=HERE,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
     write(receipt,dict(pid=p.pid,created=psutil.Process(p.pid).create_time()));p.wait()
    if sql('select status from jobs where id=?',job)[0]['status'] in ('starting','running'):update(job,'interrupted','','执行器退出，核对控制台记录')
    break
  except Exception:
   with (HOME/'logs/queue.log').open('a',encoding='utf8') as f:traceback.print_exc(file=f)
  wake.wait(1);wake.clear()
def catalog():
 items=[dict(json.loads(i['data']),category=i['kind'],ts=i['ts']) for i in sql("select * from registry where id not like 'preview-%' and id not like '%-check' order by ts desc")]
 models=[{k:v for k,v in m.items() if k!='path'} for m in champions().values()]
 blade=[read(FORM/('TR%02d'%i)/'blade_params.json')['blade_layers'] for i in range(1,17)]
 return dict(nodes=NODES,templates=TEMPLATES,items=items,models=models,base=[[[l['h_max'],l['t_max'],*l['camber_ctrl'][1:3],*l['thickness_knots']['t'][1:4]] for l in b] for b in blade],deploy=setting('deployment'),memory=sql('select count(*) as n from memory')[0]['n'],token=TOKEN)
def state():
 jobs=sql('select * from jobs order by created desc,rowid desc limit 60')
 for i in jobs:
  d=HOME/'runs'/i['id'];i['plan']=json.loads(i['plan']);i['config']=json.loads(i['config'])
  if (d/'context.json').exists():i['ctx']=read(d/'context.json')
  if (d/'qwen.json').is_file():
   a=read(d/'qwen.json')
   if a.get('output')=='待确认' and not a.get('nodes') and i['status']=='complete' and i['config'].get('mode')=='qwen':i['status']='clarify'
   i['qwen']={k:a[k] for k in ['model','backend','gpu_layers','receipt','load_s','infer_s','nodes'] if k in a}
  if (d/'optimization_progress.json').exists():i['progress']=read(d/'optimization_progress.json')
 return dict(live=active(),jobs=jobs,gateway=sql('select * from gateway order by rowid desc limit 1'))
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def reply(self,data,status=200,mime='application/json; charset=utf-8'):
  if not isinstance(data,bytes):data=dump(data).encode()
  self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def file(self,p):
  mime={'.js':'text/javascript','.css':'text/css','.html':'text/html; charset=utf-8','.json':'application/json','.pdf':'application/pdf'}.get(p.suffix,'application/octet-stream')
  return self.reply(p.read_bytes(),mime=mime)
 def host(self):return self.headers.get('Host')=='127.0.0.1:8867'
 def do_GET(self):
  if not self.host():return self.reply({},403)
  u=urlsplit(self.path);q=parse_qs(u.query);path=u.path
  try:
   if path=='/health':return self.reply(dict(service='PumpHarness-Studio',root=str(ROOT.parent)))
   if path=='/api/supervisor':return self.reply(qr.status())
   if path=='/api/catalog':return self.reply(catalog())
   if path=='/api/state':return self.reply(state())
   if path=='/api/search':return self.reply(search(q.get('q',[''])[0][:200],12))
   if path=='/api/events':
    k=q['id'][0];rows=sql('select * from history where job=? order by seq',k)
    if not rows:raise ValueError('未知任务')
    d=HOME/'runs'/k;tail=''
    if (d/'console.log').exists():
     with (d/'console.log').open('rb') as f:f.seek(max(0,os.fstat(f.fileno()).st_size-1500));tail=f.read().decode('utf8','replace')
    return self.reply(dict(rows=rows,tail=tail))
   m=re.fullmatch('/(views|runs|datasets|designs)/([a-zA-Z0-9-]+)/([a-z_.]+)',path)
   if m:
    kind,k,f=m.groups()
    if f in {'views':['scene.json','scene.bin','blade_params.json'],'runs':['report.pdf','pareto.json','grid.json','curve.json','deployment.json','qwen.json','resume.json'],'datasets':['database.json'],'designs':['blade_params.json']}[kind]:return self.file(HOME/kind/k/f)
   if path in ['/','/index.html','/studio.js','/flow.js','/blade.js','/style.css']:return self.file(HERE/'static'/(path[1:] or 'index.html'))
   self.reply({},404)
  except (BrokenPipeError,ConnectionResetError):pass
  except Exception as ex:self.reply(dict(error=str(ex)),400)
 def do_POST(self):
  if not self.host() or self.headers.get('Origin')!=ORIGIN or not secrets.compare_digest(self.headers.get('X-Studio-Token',''),TOKEN):return self.reply({},403)
  try:
   n=int(self.headers.get('Content-Length','0'))
   if not 0<n<=32000:raise ValueError('请求长度超限')
   p=json.loads(self.rfile.read(n))
   if self.path=='/api/supervisor':return self.reply(qr.save(p))
   if self.path=='/api/geometry':
    from cad_preview import preview
    try:result=preview(p)
    except ValueError as error:result={'error':str(error),'valid':False}
    return self.reply(result)
   if self.path=='/api/jobs':
    c=p['cfg'];task=str(p.get('task',''));plan=p['plan']
    if not isinstance(c,dict) or not isinstance(plan,list):raise ValueError('流程输入有误')
    if ('cad' in plan or 'predict' in plan) and not (set(plan)=={'predict'} and sql("select 1 from registry where id=? and kind='model'",c.get('model','')) and meta(c.get('model'))['kind'] in ('flow','speed')):
     from cad_preview import compute
     from physics import custom
     compute(custom(c))
    job=enqueue(plan,c,task,p.get('mode','manual'));wake.set();return self.reply(dict(id=job))
   if self.path=='/api/action':
    acknowledge(p['id'],p['action']);return self.reply(dict(ok=True))
   if self.path=='/api/note':
    txt=p['body'].strip()
    if not 0<len(txt)<=2500:raise ValueError('记录限 1 至 2500 字')
    sql('insert into memory values(?,?,?,?)',uid(),'人员记录',now(),txt);return self.reply(dict(ok=True))
   self.reply({},404)
  except Exception as ex:self.reply(dict(error=str(ex)),400)
if __name__=='__main__':
 index();sql('create table if not exists gateway(ts text,path text,model text,output_chars integer,stream integer)')
 if not (HOME/'views/baseline/scene.bin').exists():
  shutil.copytree(SAMPLE/'baseline',HOME/'views/baseline',dirs_exist_ok=True)
 a=read(SAMPLE/'baseline/scene.json')
 register('baseline','view',{k:a[k] for k in ('id','title','y','source')})
 srv=ThreadingHTTPServer(('127.0.0.1',PORT),Handler);threading.Thread(target=manage,daemon=True).start();srv.serve_forever()

