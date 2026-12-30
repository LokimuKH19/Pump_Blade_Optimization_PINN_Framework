"""Read-only local observer. Workers and model loading live in Studio."""
from common import *
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import math

def load(p):
 try:return read(p)
 except (ValueError,OSError):return {}
def series(folder):
 values=[]
 for p in sorted(folder.glob('validation_epoch_*.json')):
  v=load(p)
  r=v.get('comparison_relations',{})
  metrics=[]
  for rel,k in [('native_to_model','total_head_m'),('native_to_model','hydraulic_efficiency'),('shared_to_model','feature_velocity_m_s')]:
   m=r.get(rel,{}).get('metrics',{}).get(k,{})
   metrics.extend([m.get('pairwise_accuracy'),m.get('mape_percent')])
  if v:values.append([int(p.stem.split('_')[-1]),*metrics])
 return values
def snapshot():
 jobs=sql('select id,status,created,step,detail from jobs order by created desc,rowid desc limit 40')
 for j in jobs:
  k=j['id'];d=HOME/'runs'/k
  j['validation']=series(HOME/'models'/k/'neural')
  j['cfd']=[]
  for p in d.glob('**/cfd/result.json'):
   hist=load(p).get('history',[])
   j['cfd'].append([[a.get('iteration',i+1),a.get('head_m'),a.get('eta_h'),a.get('torque_drive_nm')] for i,a in enumerate(hist)])
  j['log']=''
  log=d/'console.log'
  if log.is_file():
   with log.open('rb') as f:
    f.seek(max(0,log.stat().st_size-1500));j['log']=f.read().decode('utf8','replace')
  j['steps']=sql('select ts,kind,body from history where job=? order by seq desc limit 6',k)
 models=[{k:m[k] for k in ('name','rank','mape')} for m in champions().values()]
 return dict(jobs=jobs,models=models,active=active())
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  if self.headers.get('Host')!='127.0.0.1:8865':return self.send_error(403)
  mime='application/json'
  if self.path in ('/','/training'):
   mime='text/html';b=(HERE/'static/monitor.html').read_bytes()
  elif self.path=='/health':b=dump(dict(service='PumpHarness-Monitor',root=str(ROOT.parent))).encode()
  elif self.path=='/api/state':b=dump(snapshot()).encode()
  else:return self.send_error(404)
  self.send_response(200);self.send_header('Content-Type',mime+'; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def log_message(self,*a):pass
if __name__=='__main__':
 init()
 ThreadingHTTPServer(('127.0.0.1',8865),Handler).serve_forever()
