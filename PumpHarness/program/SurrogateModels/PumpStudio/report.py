from common import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from PIL import Image
import numpy as np,shutil
from physics import ALIAS,vec,grid,GEOM,SH,surface
def build(job,ctx):
 d=HOME/'runs'/job;tmp=d/'report.tmp';out=d/'report.pdf';c=Canvas(str(tmp),pagesize=(595,842));c.setTitle('主泵叶型与工况代理模型 | 工作流验证')
 for name,f in [('text','msyh'),('bold','msyhbd')]:pm.registerFont(TTFont(name,'C:/Windows/Fonts/'+f+'.ttc',subfontIndex=0))
 ink='#122e40';teal='#007f80';gray='#536a78';light='#eaf4f4';gold='#a54b17'
 def t(x,y,s,size=10,col=ink,font='text',limit=506):
  size=min(size,limit/max(pm.stringWidth(str(s),font,1),1));c.setFillColor(HexColor(col));c.setFont(font,size);c.drawString(x,842-y,str(s))
 def box(x,y,w,h,color=light):
  c.setFillColor(HexColor(color));c.roundRect(x,842-y-h,w,h,5,fill=1,stroke=0)
 def page(title,sub):
  if c.getPageNumber()>0 and getattr(c,'started',False):c.showPage()
  c.started=True;t(43,42,'主泵智能设计     /     计算与验证',10,teal,'bold');t(425,42,now()[:10]+'    ·    %02d'%c.getPageNumber(),9,gray)
  t(43,89,title,23,ink,'bold');t(43,114,sub,10,gray);box(43,128,507,2,teal)
  box(43,790,507,1);t(43,811,job+'     /     本机执行记录     /     额定转速 210 r/min',8,gray);t(471,811,'PUMP STUDIO',8,teal,'bold')
 def head(y,x):t(43,y,x,13,teal,'bold')
 def para(y,s,col=gray):
  line=''
  for a in s:
   if pm.stringWidth(line+a,'text',10.2)>497:
    t(44,y,line,10.2,col);y+=19;line=''
   line+=a
  t(44,y,line,10.2,col);return y+22
 def table(y,labels,rows,widths=None,h=25):
  widths=widths or [504/len(labels)]*len(labels)
  for i,row in enumerate([labels]+rows):
   if i%2==0:box(43,y,508,h,teal if i==0 else '#eff5f7')
   x=50
   for a,w in zip(row,widths):t(x,y+h*.68,a,9.4,'#ffffff' if not i else ink,'bold' if i==0 else 'text',w-12);x+=w
   y+=h
  return y
 def metric(y,m):
  rows=[]
  for a,k in zip(['扬程 H','整转子效率 η','特征流速 U*'],ALIAS):
   r=m['metrics'][k];rows.append([a,'%.1f%%'%(100*r['rank']) if r['rank']!=None else '无可比对',r['pairs'],r['ties'],'%.3f%%'%r['mape']])
  table(y,['指标','排序一致率','可比对数','预测并列','MAPE'],rows)
  t(43,y+124,'四场 P95 幅值归一化 RMSE      '+'     '.join(f'{k}    {v:.3f}%' for k,v in m['field'].items()),9.6,teal)
 def row(z):return ['%.3f'%z['q'],'%.4f'%z['H'],'%.2f'%(100*z['eta']),'%.3f'%z['U'],'%.3f'%z['T'],'%.2f'%z['P']]
 qwen=read(d/'qwen.json') if (d/'qwen.json').exists() else {};curve=meta(ctx['curve']);model=ctx.get('model');design=ctx.get('design');cfg=read(d/'input.json')
 page('主泵叶型与工况代理模型','从几何参数、流场训练到型线选择和稳态水力分析  /  工程流程验证')
 head(163,'01    本次计算');para(192,cfg['task'][:120] or '按用户指定的模块组合执行计算。')
 box(43,259,508,75);t(56,284,'调度    '+qwen.get('model','人工编排')+'      '+qwen.get('output',''),10.5,teal,'bold',475)
 t(56,307,'工况来源    '+curve['source'],10,ink,'text',471)
 head(374,'02    执行记录');events=sql("select ts,body from history where job=? and kind='步骤完成' order by seq",job)
 from agent import NODES
 rr=[[i['ts'][11:19],NODES[json.loads(i['body'])['step']],json.loads(i['body'])['message']] for i in events[-8:]]
 table(390,['本地时间','执行模块','回执'],rr,[75,110,318],26)
 head(658,'03    证据范围')
 para(687,'叶型代理仅在固定工况下工作。变工况代理仅对应一种叶型。扬程、效率和特征流速先核对排序，再比较相对误差。最终五例测试保持原状态。')
 para(747,'相似换算只能验证数据链路与插值实现。新叶片的实际扬程、效率、壁面载荷及跨工况精度须由独立 CFD 或试验核实。' if curve['kind']=='speed' else '工况插值仅适用于所列的几何、物性、转速及流量范围。',gold)
 if ctx.get('data') and model and sql("select 1 from registry where id=? and kind='model'",model):
  m=meta(model);page('固定工况下的叶型模型','TR01–TR16 训练，TR17–TR20 内部验证   /   '+m['method']+'   /   35 个叶型参数')
  head(165,'排序与相对误差');metric(185,m)
  head(347,'内部验证逐例对比');table(366,['样本','H / m','预测 H','η / %','预测 η','U* / m/s','预测 U*'],[[v['id']]+[('%.4f'%(v[p][a]*(100 if a=='eta' else 1))) for a in ALIAS[:3] for p in ('truth','pred')] for v in m['validation']])
  para(526,'H 和 η 以原生 Fluent 结果为基准，U* 取共享网格近叶面 3 mm 内相对速度的加权均值、P95 与最大值，权重分别为 0.45、0.35、0.20。预测并列计半分，真值差在容差内的样本对剔除。')
  para(609,'训练采用归一化几何距离的高斯核，水力输出为 H、驱动转矩和 U*，四场采用相同样本权重重构。评价网格 16 × 32 × 40。误差按流体点 RMSE 除以参考场绝对值的第 95 百分位逐例平均。')
  para(697,'扬程的全部可比对均预测为并列，50% 来自并列计分。该模型用于演示优化过程，尚不足以区分叶型的扬程高低。' if m['metrics']['H']['ties']==6 else '试验使用独立的轻量模型。当前主训练任务仍按既定计划运行。',gold)
 if design:
  dd=HOME/'designs'/design;b=read(dd/'blade_params.json');y=meta(design,'design')['y'];page('叶片曲线与优化结果','六叶片   /   轮毂半径 60.5 mm   /   轮缘半径 80 mm   /   叶高 105 mm')
  if (d/'pareto.json').is_file():
   o=read(d/'pareto.json');head(164,o['method']+'    '+str(o['candidates'])+' 个设计，'+str(len(o['front']))+' 个非支配解')
   if o.get('protocol')=='eta_up_U_down_v2':
    para(195,'提高整转子效率 η，降低特征流速 U*。扬程仅作下限约束 H ≥ %.3f m。候选由训练叶型的凸组合生成。代表解为第 %d 号。'%(o['minHead'],o['selected']+1))
   else:para(195,'早期三目标记录，按历史输入存档。方案编号 %d。'%(o['selected']+1))
  table(250,['Q / L/s','H / m','η / %','U* / m/s','T / N·m','P / W'],[row(y)])
  head(343,'五层型线参数');table(362,['展向','弯度 mm','厚度 mm','C1','C2','t1','t2','t3'],[[str(i*25)+'%']+['%.4f'%(v*(1000 if j<2 else 1)) for j,v in enumerate(a)] for i,a in enumerate(vec(b).reshape(5,7))])
  head(550,'相对速度场   /   m/s');f=np.load(dd/'base.npy');r,_,_,xyz=grid(GEOM,SH);sp=np.sqrt(f[0]**2+(f[1]+r[:,None,None]*np.pi*7)**2+f[2]**2);solid=surface(b).contains(xyz);limit=np.percentile(sp[~solid],99)
  from matplotlib import colormaps
  for j,i in enumerate([6,9]):
   pix=(colormaps['viridis'](np.clip(sp[i].T[::-1]/limit,0,1))*255).astype('uint8');pix[solid[i].T[::-1]]=[227,236,239,255];im=Image.fromarray(pix).convert('RGB');c.drawImage(ImageReader(im),43+175*j,842-731,150,164);t(43+175*j,750,'span = %.1f'%(i/15),9,gray)
  for i in range(80):box(398,570+i*2,14,2.4,'#' + ''.join('%02x'%int(255*x) for x in colormaps['viridis'](1-i/80)[:3]))
  t(420,578,'%.2f'%limit);t(420,728,'0');t(420,652,'叶片为浅灰色',9,gray)
 for k in ['curve','comparison']:
  if k not in ctx:continue
  m=meta(ctx[k]);src=read(HOME/'datasets'/m['data']/'database.json');rows=src['rows'];speed=m['kind']=='speed'
  page('新叶型的相似工况' if speed else '固定叶型的变流量验证',m['source']+'     /     '+m['method']+'     /     '+str(m['n'])+' 训练，'+str(m['nval'])+' 验证')
  head(164,'插值结果与留出点比较');metric(183,m)
  head(351,'数据库样本与划分');end=table(370,['用途','r/min','Q / L/s','H / m','η / %','U* / m/s','T / N·m','P / W'],[['训练' if a['split']=='train' else '验证','%g'%a['y']['rpm'],*row(a['y'])] for a in rows[:13]],h=21)
  if len(rows)>13:t(43,end+14,'显示前 13 点。全部工况见数据库。',9)
  para(max(631,end+31),'相似换算取 Q 和 U* 正比于转速，H 和转矩正比于转速平方，轴功率正比于转速立方。效率按假设恒定，无可比较的排序。近零误差只表明插值贴合换算数据。' if speed else '按出口实际体积流量建模，以原生 H 和整转子效率核对。U* 由配套三维速度场重建，采用本页数据库自身的统一网格。所列留出点仅检验区间内插值。',gold if speed else gray)
  page('稳态曲线与留出点','横轴为转速（r/min）' if speed else '横轴为体积流量（L/s）   /   实线为代理曲线，橙色为空出的验证样本')
  from models import Emulator
  a=Emulator(m['id']);xx=np.linspace(m['lo'],m['hi'],121);yy=[a.predict(v,False)[0] for v in xx]
  for j,key in enumerate(['H','eta','U']):
   top=182+j*195;ys=np.array([v[key] for v in yy]+[v['y'][key] for v in rows]);lo,hi=ys.min(),ys.max()
   if hi-lo<1e-5:lo-=.01;hi+=.01
   def xy(x,val):return 116+410*(x-xx[0])/np.ptp(xx),842-top-114+109*(val-lo)/(hi-lo)
   head(top-15,['扬程 H / m','整转子效率 η','特征流速 U* / (m/s)'][j])
   for val in [lo,(lo+hi)/2,hi]:
    _,u=xy(xx[0],val);t(45,846-u,'%.4f'%val,9,gray);c.setStrokeColor(HexColor('#dae6e6'));c.line(114,u,532,u)
   c.setStrokeColor(HexColor(teal));c.setLineWidth(1.6)
   for h in range(120):c.line(*xy(xx[h],yy[h][key]),*xy(xx[h+1],yy[h+1][key]))
   for r in rows:c.setFillColor(HexColor(gold if r['split']=='validation' else ink));c.circle(*xy(r['x'][0],r['y'][key]),3.2,fill=1,stroke=0)
   for v in xx[::30]:t(xy(v,0)[0]-12,top+138,'%.2f'%v,9,gray)
  t(44,759,'深蓝点为训练样本，橙色点为验证样本。实线按模型独立插值。',9,gray)
 page('模型与数据追溯','运行编号  '+job+'   /   输入及全部中间结果保存在本地任务目录')
 head(163,'计算条件');para(194,'液态铅密度 10650 kg/m³，动力黏度 0.0016 Pa·s，重力加速度 9.8 m/s²。固定叶型设计工况 210 r/min，6.160694 L/s。工况数据库采用各自记录的实际流量。')
 para(262,'整转子驱动转矩与流体作用在叶片及旋转轮毂上的合力矩方向相反。顺时针转速为负，P = ωT，η = ρgQH/P。叶型轻量模型拟合原生驱动转矩。')
 head(337,'本地模型与数据 SHA-256');pos=368
 for key,value in [('Qwen',qwen.get('sha')),('叶型权重',ctx.get('sha')),('工况权重',curve['sha']),('工况数据库',curve['database_sha']),('对照权重',meta(ctx['comparison'])['sha'] if ctx.get('comparison') else None),('执行输入',sha(d/'input.json'))]:
  if value:t(43,pos,key,9,teal);t(119,pos,value,9,ink,'text',425);pos+=31
 head(585,'文件位置');para(616,str(d));para(658,'工况模型  '+ctx['curve']+'    /    数据库  '+curve['data']);para(705,'本地流程执行器负责数据检查、训练和模型部署。Qwen 选择流程，数据来源、比较结果和权重身份以落盘记录为准。')
 c.save();tmp.replace(out);return out


