from pathlib import Path
import os,sys,json,hashlib,time,sqlite3,subprocess,uuid,datetime,contextlib
for v in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['MPLBACKEND']='Agg'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CAMP=ROOT/'campaigns/nureth22_25blades_20261028'
TRAIN=CAMP/'training'
EXP=TRAIN/'rcm_local_ab25_20261211'
SAMPLE=ROOT.parent/'sample'
FORM=SAMPLE/'geometry'
HOME=ROOT.parent/'work'
KB=HOME/'knowledge'
RUN=HOME/'runtime'
DB=HOME/('offline.sqlite3' if os.environ.get('PUMP_OFFLINE_DEMO')=='1' else 'studio.sqlite3')
for p in [ROOT,CAMP,EXP]:sys.path.insert(0,str(p))
for p in ['runs','models','datasets','designs','views','logs']: (HOME/p).mkdir(exist_ok=True,parents=True)
Q=6.16069352112676
SHA='bac4d6b58536e6695ec0ca3e472e0aef25ce301ba120f856553a14d7b62ed667'
def dump(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def read(p):
 for i in range(4):
  try:return json.loads(Path(p).read_text(encoding='utf-8-sig'))
  except (PermissionError,json.JSONDecodeError):time.sleep(.15)
 return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True); t=p.with_name(uuid.uuid4().hex+'.part');t.write_text(dump(v),encoding='utf8');t.replace(p)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def uid():return datetime.datetime.now().strftime('%m%d%H%M%S')+'-'+uuid.uuid4().hex[:7]
def active():
 import psutil
 jobs=sql('select status,id,step from jobs') if DB.exists() else []
 trial={};pid=None
 for j in reversed(jobs):
  if j['status']=='running' and j['step']=='fit':
   p=HOME/'models'/j['id']/'neural'/'run_summary.json'
   if p.exists():
    trial=read(p);trial.update(profile=trial.get('profile','训练'),completed_epochs=trial.get('completed_epochs',0),budget=trial.get('planned_epochs',0))
    pid=trial.get('pid');break
 return dict(state='running' if trial else 'complete',stamp=now(),done=sum(j['status']=='complete' for j in jobs),budget=len(jobs),pid=pid,verified=bool(trial),trial=trial,plan=SHA,ram=int(psutil.virtual_memory().available/1048576),gpu=None,temp=None)
@contextlib.contextmanager
def db():
 c=sqlite3.connect(DB,timeout=20);c.row_factory=sqlite3.Row
 try:
  with c:yield c
 finally:c.close()
def init():
 with db() as c:
  c.executescript('''pragma journal_mode=WAL;
  create table if not exists jobs(id text primary key,created text,status text,task text,config text,plan text,step text,detail text);
  create table if not exists history(seq integer primary key,ts text,job text,kind text,body text);
  create table if not exists memory(id text primary key,kind text,ts text,body text);
  create table if not exists registry(id text,kind text,ts text,data text,primary key(id,kind));
  create table if not exists settings(k text primary key,v text);
  ''')
def sql(q,*args):
 with db() as c:return [dict(row) for row in c.execute(q,args).fetchall()]
def log(job,kind,**data):sql('insert into history(ts,job,kind,body) values(?,?,?,?)',now(),job,kind,dump(data))
def register(k,kind,data):sql('insert or replace into registry values(?,?,?,?)',k,kind,now(),dump(data))
def meta(k,kind="model"):
 rows=sql('select * from registry where id=? and kind=?',k,kind)
 if not rows or (kind and rows[0]['kind']!=kind):raise ValueError('找不到登记的对象 '+str(k))
 return json.loads(rows[0]['data'])
def store(k,v):sql('insert or replace into settings values(?,?)',k,dump(v))
def setting(k,default=None):
 r=sql('select v from settings where k=?',k);return json.loads(r[0]['v']) if r else default

def champions():
 result={};pinned=['f41cd5fd2e495537']
 targets=[(pinned[0],SAMPLE/'best','HFB-CFNO')]
 for d in (HOME/'models').glob('*/neural'):
  if (d/'best_checkpoint.pt').exists() and (d/'run_summary.json').exists() and read(d/'run_summary.json').get('state')=='complete':targets.append((d.parent.name,d,read(d.parent/'branch.json')['arch']))
 for k,d,a in targets:
  try:
   s=read(d/'selection.json');v=read(d/'best_validation.json');file=d/'best_checkpoint.pt'
   if not file.exists() or v['scope']!='internal_validation' or set(s['internal_validation_case_ids'])!={'TR17','TR18','TR19','TR20'}:continue
   r=v['comparison_relations']; vals=[r[rel]['metrics'][key]['pairwise_accuracy'] for rel,key in [('native_to_model','total_head_m'),('native_to_model','hydraulic_efficiency'),('shared_to_model','feature_velocity_m_s')]]
   result[k]=dict(id=k,name=a+' · '+k[:8]+' · E'+str(s['selected_epoch']),arch=a,epoch=s['selected_epoch'],rank=vals,mape=[r[rel]['metrics'][key]['mape_percent'] for rel,key in [('native_to_model','total_head_m'),('native_to_model','hydraulic_efficiency'),('shared_to_model','feature_velocity_m_s')]],key=s['selection_key'],pinned=k in pinned,path=str(file),kind='native',rpm=210,q=Q)
  except (ValueError,KeyError,TypeError,OSError):continue
 return dict(sorted(result.items(),key=lambda item:item[1]['key'],reverse=True))
if __name__=='__main__':
 init();print(active());print([(x['name'],x['rank']) for x in champions().values()][:22])


