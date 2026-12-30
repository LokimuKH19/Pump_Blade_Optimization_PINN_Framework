"""Dedicated stdin/stdout worker. Retire at resource changes, model changes, shutdown, or after 120 idle seconds."""
from common import *
import psutil,atexit
class Pool:
 def __init__(self):
  self.p=None;self.key=None;self.last=0
  atexit.register(self.close)
 def ready(self):return self.p is not None and self.p.poll() is None
 def close(self):
  if self.ready():
   try:
    self.p.stdin.close()
    self.p.wait(timeout=6)
   except (ProcessLookupError,OSError,subprocess.TimeoutExpired):pass
  self.p=None;self.key=None
 def idle(self):
  if not self.ready():return
  v=active()
  if time.monotonic()-self.last>=120 or v['ram']<1050 or v['pid'] or v['state']=='running':self.close()
 def dispatch(self,job,cfg,receipt):
  key=(cfg['model'],cfg.get('device','auto'))
  warm=self.ready() and self.key==key
  if not warm:
   self.close()
   self.p=subprocess.Popen([str(Path(sys.executable).with_name('python.exe')),'-u','-X','utf8',str(HERE/'predictor.py')],cwd=HERE,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW)
   self.key=key
  p=self.p
  write(receipt,dict(pid=p.pid,created=psutil.Process(p.pid).create_time(),worker=True,reused=warm))
  with (receipt.parent/'console.log').open('a',encoding='utf8') as log:
   p.stdin.write(job+'\n');p.stdin.flush()
   for line in p.stdout:
    if line.rstrip()=='DONE '+job:break
    log.write(line);log.flush()
  self.last=time.monotonic()
  if sql('select status from jobs where id=?',job)[0]['status']!='complete':self.close()

