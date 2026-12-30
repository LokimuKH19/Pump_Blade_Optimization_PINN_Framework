from common import *
import re,math
NODES=dict(dataset='叶片数据生成',fit='叶型模型训练',deploy='部署叶型模型',design='设计新叶片',conditions='工况数据生成',curve='工况模型训练',analyse='水力性能分析',pdf='生成 PDF',inspect='检查运行状态',predict='部署与流场预测',archive='导入实算工况',cad='叶片建模',mesh='几何网格划分',grid='核验 TR17 网格研究',solve='Fluent 计算',post='CFD 后处理',repair='显卡诊断',review='人工审核')
DEMO=['dataset','fit','deploy','design','conditions','curve','analyse','pdf']
TEMPLATES={'完整演示':DEMO,'叶型训练':DEMO[:3],'型线优化':['deploy','design'],'实算工况':['archive','curve','analyse','pdf'],'流场预测':['predict'],'运行检查':['inspect'],'显卡诊断':['repair'],'网格验证':['grid'],'独立仿真':['cad','mesh','solve','post'],'新叶片实算':['conditions','curve','analyse','pdf']}
DEPS={'fit':{'dataset'},'design':{'deploy'},'curve':{'conditions','archive'},'analyse':{'curve'},'pdf':{'analyse'},'mesh':{'cad'},'solve':{'mesh'},'post':{'solve'}}
def check(plan,cfg):
 if not isinstance(plan,list) or not 1<=len(plan)<=16 or len(set(plan))!=len(plan):raise ValueError('请选择互不重复的流程模块')
 seen=set()
 for k in plan:
  if k not in NODES:raise ValueError('未知流程模块')
  if k in DEPS and not (DEPS[k]&seen):raise ValueError(NODES[k]+' 需要先完成 '+ ' 或 '.join(NODES[a] for a in DEPS[k]))
  if k=='conditions' and 'design' not in seen and not cfg.get('saved'):raise ValueError('请先生成新叶片或选择保存的叶型')
  if k=='deploy' and not cfg.get('model') and 'fit' not in seen:raise ValueError('请选择已训练模型')
  seen.add(k)
 if {'archive','conditions'}<=seen:raise ValueError('每次工况训练请绑定一个叶型数据源')
 return plan

def index():
 init();rows=[]
 for f in (KB/'notes').glob('*.md'):
  for i,t in enumerate(f.read_text(encoding='utf-8-sig').split('\n\n')):
   if len(t.strip())>32:rows.append((f.stem+'-'+str(i),'知识库',now(),t.strip()[:1200]))
 with db() as c:c.executemany('insert or replace into memory values(?,?,?,?)',rows)
 return len(rows)
def tokens(text):
 return set(re.findall('[a-z0-9_]{2,}|[\u4e00-\u9fa5](?=[\u4e00-\u9fa5])',text.lower()))|set(re.findall('(?=([\u4e00-\u9fa5]{2}))',text))
def search(q,n=5):
 ts=tokens(q);out=[]
 for v in sql('select * from memory order by ts desc'):
  score=sum(1 if len(t)==1 else 4 for t in (ts & tokens(v['body'])))
  if score or not ts:out.append((score,v))
 return [v for _,v in sorted(out,key=lambda p:-p[0])[:n]]
def infer(task,choices=None,selection=None,cancel=None,**kw):
 from qwen_runtime import run
 return run(task,choices,selection,cancel)
