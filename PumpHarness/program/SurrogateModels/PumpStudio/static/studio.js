import {load} from './flow.js'
import {bladeEditor} from './blade.js'
let editor,lastStart=0
const $=id=>document.getElementById(id),fmt=(n,d=3)=>Number(n).toFixed(d),pct=v=>v==null?'无可比对':fmt(100*v,1)+'%',esc=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
let C,S,modelList=[],blocks=[],focus,watch,last='',moving,tm,opened,scid,etag=''
function toast(s){$('toast').textContent=s;$('toast').hidden=false;clearTimeout(tm);tm=setTimeout(()=>$('toast').hidden=true,4800)}
window.addEventListener('unhandledrejection',e=>toast(e.reason.message))
async function req(path,params){let r=await fetch(path,params?{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Token':C.token},body:JSON.stringify(params)}:{}),v=await r.json();if(!r.ok||v.error)throw Error(v.error||'请求失败');return v}
const val=id=>$(id).value,num=id=>+val(id),items=k=>C.items.filter(v=>v.category==k),table=(head,arr)=>'<div class="scroll"><table><thead><tr>'+head.map(k=>'<th>'+esc(k)+'</th>').join('')+'</tr></thead><tbody>'+arr.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
function options(id,arr,def){let old=val(id);$(id).innerHTML=arr.map(([v,s])=>'<option value="'+esc(v)+'">'+esc(s)+'</option>').join('');if(arr.some(a=>a[0]==old))$(id).value=old;else if(def!=null)$(id).value=def}
function tab(id){document.querySelectorAll('.pane').forEach(x=>x.hidden=x.id!=id);document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('on',x.dataset.pane==id));window.scrollTo(0,0);if(id=='work')bindings();if(id=='chat')refreshQwen(true).catch(e=>toast(e.message))}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>tab(b.dataset.pane))
function ranks(m){return (m.rank||['H','eta','U'].map(k=>m.metrics[k].rank)).map(pct).join(' / ')}
function scope(m){return m.kind=='speed'?'固定新叶型 · '+m.lo+'–'+m.hi+' rpm · 相似换算':m.kind=='flow'?'固定叶型 · 210 rpm · '+fmt(m.lo)+'–'+fmt(m.hi)+' L/s':'固定工况 · 210 rpm · 6.160694 L/s'}
async function catalog(first=false){
 C=await req('/api/catalog');modelList=[...C.models,...items('model').filter(m=>m.status=='validated')]
 let list=modelList.map((v,i)=>[v.id,(i===0?'历史最优 · ':'')+v.name])
 options('model',list);options('chatModel',list);options('scene',items('view').map(v=>[v.id,v.title+' · '+fmt(v.y.q)+' L/s · '+v.id.slice(-7)]), 'baseline')
 options('saved',[['','当前编辑的型线'],...items('design').map(v=>[v.id,v.id+' · '+v.trust])])
 $('models').innerHTML=table(['类型 / 模型','适用范围','排序一致率 H / η / U*','MAPE %','操作'],modelList.map((m,i)=>[esc((i?'':'★ ')+m.name),esc(scope(m)),ranks(m),m.metrics?['H','eta','U'].map(k=>fmt(m.metrics[k].mape,2)).join(' / '):m.mape?.map(x=>fmt(x,2)).join(' / ')||'见训练监控','<button data-model="'+m.id+'">选择</button>']))
 $('datasets').innerHTML=table(['编号','来源','样本','清单'],items('data').map(a=>[a.id,esc(a.source),a.count,'<a href="/datasets/'+a.id+'/database.json" target="_blank">查看数据与 SHA ↗</a>']))
 $('memory').textContent=C.memory+' 条记录 · 研究知识库、任务和人员注记'
 if(first){
  options('template',Object.keys(C.templates).map(k=>[k,k]));blocks=[...C.templates[val('template')]];palette()
  for(let k of ['anchor','second'])options(k,C.base.map((_,i)=>[i+1,'TR'+String(i+1).padStart(2,'0')]),k=='anchor'?1:2)
  editor=bladeEditor({req,base:C.base,getConfig:config,manual:()=>{activeWeights=null;$('saved').value=''}})
  let saved=items('view').find(v=>items('design').some(d=>d.id===v.id))
  layers()
  if(saved){
   let d=items('design').find(x=>x.id===saved.id)
   if(modelList.some(m=>m.id===d.model))$('model').value=d.model
   $('saved').value=d.id;editor.request()
  }
  model();await scene(saved?.id||'baseline')
 }
}
let activeWeights=null
function layers(){
 activeWeights=null
 let a=C.base[num('anchor')-1],b=C.base[num('second')-1],w=num('ratio')/100;$('ratioLabel').textContent=val('ratio')+'%'
 $('layers').innerHTML=table(['跨度','h','t','C1','C2','t1','t2','t3'],a.map((r,i)=>[i*.25,...r.map((x,j)=>{let s=j<2?1000:1;return '<input type="number" step="any" aria-label="第'+(i+1)+'层 第'+(j+1)+'项" value="'+Number(((1-w)*x+w*b[i][j])*s).toPrecision(15)+'">'})]))
 $('saved').value='';editor?.request()
}
function model(){
 let m=modelList.find(v=>v.id==val('model')),op=['speed','flow'].includes(m.kind)
 $('scope').innerHTML=esc(scope(m))+'<br>'+esc(m.source||'叶型搜索 · 内部 16/4')+'<br>排序 '+ranks(m)+(op?'<br>叶型 SHA '+m.blade_sha.slice(0,13):'')
 $('shape').hidden=$('opti').hidden=op;$('op').hidden=!op
 if(op)options('point',m.points.map(x=>[x,fmt(x,m.kind=='speed'?0:5)+(m.kind=='speed'?' rpm':' L/s')+(m.validation.some(v=>v.truth[m.kind=='speed'?'rpm':'q']==x)?'  · 验证点':'')]),m.points[Math.floor(m.points.length/2)])
 if(!$('predict').dataset.busy)$('predict').disabled=!op&&editor.invalid()
 $('editor').hidden=op;$('syncState').hidden=op;$('compute').hidden=m.kind!=='native';$('chatModel').value=m.id;bindings()
}
function bindings(){$('bindings').textContent='优化目标  η ↑  U* ↓　扬程达标 · 使用流场页设置 · '+$('model').selectedOptions[0]?.textContent+' · '+(val('saved')||'当前编辑型线')+' · '+val('optimizer')}
$('model').onchange=model
$('models').onclick=e=>{if(e.target.dataset.model){$('model').value=e.target.dataset.model;model();tab('view')}}
$('use').onclick=()=>{$('model').value=val('chatModel');model();tab('view')}
for(let k of ['anchor','second','ratio'])$(k).oninput=layers
$('saved').onchange=()=>{activeWeights=null;bindings();editor.request()}
$('layers').oninput=()=>{activeWeights=null;$('saved').value='';editor.request()}
$('source').onchange=()=>{$('speedsBox').hidden=val('source')=='fluent';$('flowsBox').hidden=val('source')!='fluent'}
function config(){
 let v=Array.from($('layers').querySelectorAll('input')).map((x,j)=>+x.value/(j%7<2?1000:1)),arr=k=>val(k).split(/[,，\s]+/).filter(Boolean).map(Number)
 return {...(activeWeights&&!val('saved')?{weights:activeWeights}:{}),device:val('device'),model:val('model'),point:num('point'),anchor:num('anchor'),layers:v,saved:val('saved'),optimizer:val('optimizer'),pop:num('pop'),gens:num('gens'),minHead:num('minHead'),method:val('method'),seed:num('seed'),epochs:num('epochs'),flow:num('flowRate'),source:val('source'),speeds:arr('speeds'),flows:arr('flows'),curveMethod:val('curveMethod'),comparison:$('comparison').checked,auto:$('auto').checked}
}
function chart(m,z){
 if(!m)return ''
 let vx=m.kind=='speed'?'rpm':'q',rows=m.points,axis=vx=='rpm'?'转速 / rpm':'流量 / L/s',lo=m.lo,hi=m.hi
 return '<b>'+esc(m.source)+'</b><p>内部验证 · 排序 '+ranks(m)+' · 横坐标 '+axis+'</p><svg viewBox="0 0 900 147">'+['H','eta','U'].map((k,i)=>{
  let a=z.map(p=>p[k]),min=Math.min(...a),max=Math.max(...a),flat=max-min<.000001
  let pt=(p,j)=>[i*300+20+(rows[j]-lo)/(hi-lo)*252,flat?78:115-(p[k]-min)/(max-min)*75]
  return '<text x="'+(i*300+15)+'" y="18" font-size="12" fill="#476175">'+['H / m','η','U* / (m/s)'][i]+'　'+fmt(min,4)+' – '+fmt(max,4)+'</text><polyline fill="none" stroke="#008882" stroke-width="2" points="'+z.map(pt).join(' ')+'"/>'+z.map((p,j)=>{let [x,y]=pt(p,j);return '<circle cx="'+x+'" cy="'+y+'" r="3" fill="#075859"><title>'+fmt(rows[j])+' · '+fmt(p[k],5)+'</title></circle>'}).join('')+'<text x="'+(i*300+10)+'" y="138" fill="#67808c" font-size="11">'+fmt(lo,2)+'</text><text x="'+(i*300+243)+'" y="138" fill="#67808c" font-size="11">'+fmt(hi,2)+'</text>'
 }).join('')+'</svg>'
}
async function scene(id){
 scid=id;$('scene').value=id;let url='/views/'+id+'/',[a,b]=await Promise.all([req(url+'scene.json'),fetch(url+'scene.bin').then(r=>r.arrayBuffer())]);if(scid!=id)return;load(a,b);editor?.show(a)
 let y=a.y,perf=S?.jobs.find(job=>job.id===id)?.ctx?.timing||a.timing
 let sec=ms=>(ms/1000).toFixed(2)+' s'
 $('timing').innerHTML=perf?'<b>'+esc(perf.label)+'</b><br>'+(perf.warm?'已复用权重':perf.load_ms?'权重加载 '+sec(perf.load_ms):'')+' · 输入 '+sec(perf.input_ms)+'<br>前向 '+sec(perf.forward_ms)+' · 后处理 '+sec(perf.post_ms)+(perf.peak_mib?'<br>张量显存峰值 '+perf.peak_mib+' MiB':''):''
 if(lastStart){$('timing').innerHTML+='<br>提交至流场回传 '+sec(performance.now()-lastStart);lastStart=0}
 $('title').textContent=a.title;$('description').textContent=a.source+' · '+a.shape.join(' × ')+' · '+a.trust
 $('metrics').innerHTML=[['扬程 H · 约束',fmt(y.H,5),'m'],['整转子效率 η ↑',fmt(y.eta*100,2),'%'],['特征流速 U* ↓',fmt(y.U),'m/s'],['驱动转矩',fmt(y.T),'N·m'],['轴功率',fmt(y.P,2),'W']].map(([k,s,u])=>'<div>'+k+'<br><b>'+s+'</b>'+u+'</div>').join('')
 $('current').textContent=fmt(y.rpm,0)+' rpm　'+fmt(y.q,6)+' L/s　·　ρ 10650 kg/m³　·　μ 0.0016 Pa·s　·　'+a.source
 $('download').href=url+'blade_params.json';$('download').download='blade_params_'+id+'.json';$('curve').innerHTML=''
 let m=items('model').find(v=>(a.model?v.id===a.model:v.name==a.title)&&v.points)
 if(m){let s=await req('/datasets/'+m.data+'/database.json');if(scid==id)$('curve').innerHTML=chart(m,s.rows.map(v=>v.y))+'<small>图中为工况数据库样本连线。顶部数值和流场为选定稳态点的代理预测。</small>'}
}
$('scene').onchange=()=>scene(val('scene'))
function palette(){
 $('palette').innerHTML=Object.keys(C.nodes).map(k=>'<button data-k="'+k+'">＋ '+C.nodes[k]+'</button>').join('')
 $('blocks').innerHTML=blocks.map((k,i)=>'<div draggable="true" data-i="'+i+'"><b>'+String(i+1).padStart(2,'0')+'</b>'+C.nodes[k]+'<button data-del="'+i+'" title="移除">×</button></div>').join('')||'点击上方模块开始编排'
}
$('template').onchange=()=>{blocks=[...C.templates[val('template')]];if(val('template')==='新叶片实算'){$('source').value='fluent';$('source').onchange()}palette();bindings()}
$('clear').onclick=()=>{blocks=[];palette()}
$('palette').onclick=e=>{let k=e.target.dataset.k;if(k&&!blocks.includes(k)){blocks.push(k);palette()}}
$('blocks').onclick=e=>{if(e.target.dataset.del!=null){blocks.splice(+e.target.dataset.del,1);palette()}}
$('blocks').ondragstart=e=>{moving=+e.target.closest('[data-i]').dataset.i;e.dataTransfer.setData('text/plain',String(moving))}
$('blocks').ondragover=e=>e.preventDefault()
$('blocks').ondrop=e=>{e.preventDefault();let el=e.target.closest('[data-i]');if(el&&Number.isInteger(moving)){let k=blocks.splice(moving,1)[0];blocks.splice(+el.dataset.i,0,k);moving=null;palette()}}
let qState,qBusy=false
function renderQwen(q){
 const p=q.selection,d=q.devices[p.device],large=p.model==='qwen4-35b-a3b',loading=large&&!q.artifacts.ready
 const md=(q.modes||{})[p.mode]||{name:p.mode||'省显存'}
 $('qBadge').textContent='按需调用'
 $('qInfo').textContent='连接本机 8868 端口。权重与运算设备由 llama-server 设置，服务别名应与模型相符。'
 $('qApplied').textContent='手动流程默认关闭模型调用。'
 $('qDownload').hidden=q.artifacts.ready
 $('qDownload').querySelector('progress').value=q.artifacts.percent
 $('qDownload').querySelector('span').textContent='Qwen4 已下载 '+(q.artifacts.bytes/1e9).toFixed(2)+' / 23.40 GB · '+q.artifacts.percent+'%'+(q.artifacts.percent>=99.9?' · 校验中':'')
 let r=q.last
 $('qReceipt').textContent=r.receipt?'上次调用　'+r.model+' · '+(r.mode?((q.modes[r.mode]||{}).name||r.mode)+' · ':'')+r.backend.split(' · ')[0]+' · 推理 '+r.infer_s.toFixed(2)+' s':'暂无调用记录'
 $('qMode').disabled=q.mode_options.length<2
 for(let id of ['chatOnly','assistant','command']){$(id).disabled=loading||qBusy||!d;$(id).title=loading?'权重下载并通过校验后可用':''}
}
async function refreshQwen(first=false){
 if(qBusy)return
 const q=await req('/api/supervisor')
 if(qBusy)return
 if(first||!qState||JSON.stringify(q.selection)!=JSON.stringify(qState.selection)||JSON.stringify(q.devices)!=JSON.stringify(qState.devices)||JSON.stringify(q.mode_options)!=JSON.stringify(qState.mode_options)){
  options('qModel',Object.entries(q.models));options('qDevice',['nvidia','amd','cpu'].filter(k=>q.devices[k]).map(k=>[k,q.devices[k].name]));options('qMode',q.mode_options.map(k=>[k,(q.modes[k]||{}).name||k]))
  $('qModel').value=q.selection.model;$('qDevice').value=q.selection.device;$('qMode').value=q.selection.mode
 }
 qState=q;renderQwen(q)
}
async function saveQwen(mode){
 qBusy=true
 for(let k of ['qDevice','qMode','qModel','chatOnly','assistant','command'])$(k).disabled=true
 try{await req('/api/supervisor',{model:val('qModel'),device:val('qDevice'),mode:mode??val('qMode')})}
 finally{qBusy=false;$('qDevice').disabled=$('qModel').disabled=false;await refreshQwen(true)}
}
$('qDevice').onchange=()=>saveQwen(qState.model_modes?.[val('qModel')]?.[val('qDevice')])
$('qMode').onchange=()=>saveQwen()
$('qModel').onchange=()=>{
 const dev=qState.model_devices?.[val('qModel')]
 if(dev&&qState.devices[dev])$('qDevice').value=dev
 return saveQwen(qState.model_modes?.[val('qModel')]?.[val('qDevice')])
}
setInterval(()=>{if(!$('chat').hidden&&!document.hidden)refreshQwen().catch(e=>toast(e.message))},5000)
async function start(plan,mode='manual',task=''){
 let cfg=config();if(mode!='manual'){if(!qState||qBusy)return toast('等待监督模型配置完成');cfg.supervisor=qState.selection;if(!task.trim())return toast('请填写对话内容');cfg.model=val('chatModel')}
 let r=await req('/api/jobs',{mode,plan,cfg,task:task||plan.map(k=>C.nodes[k]).join(' → ')})
 focus=watch=r.id;toast('任务已登记 · '+r.id);await refresh()
}
$('editBlade').onclick=()=>$('editor').scrollIntoView({block:'center',behavior:'smooth'})
$('solidVerify').onclick=async()=>{await start(['cad']);tab('work');$('jobs').scrollIntoView({block:'center'})}
$('predict').onclick=async()=>{$('predict').dataset.busy='1';lastStart=performance.now();$('timing').textContent='提交几何与工况…';$('predict').disabled=true;try{await start(['predict'])}catch(e){delete $('predict').dataset.busy;$('predict').disabled=!$('shape').hidden&&editor.invalid();lastStart=0;throw e}};$('optimize').onclick=()=>start(['deploy','design']);$('inspection').onclick=()=>start(['inspect'])
$('submit').onclick=()=>start(blocks);$('chatOnly').onclick=()=>start([],'chat',val('task'));$('command').onclick=()=>start([],'qwen',val('task'));$('assistant').onclick=()=>start(blocks,'qwen',val('task'))
const labels={clarify:'待确认',running:'正在执行',queued:'排队',starting:'启动中',complete:'已完成',review:'待审核',interrupted:'中断',waiting:'等待资源',failed:'需处理',cancelled:'已取消'}
const btn=(j,a,s)=>'<button data-act="'+a+'" data-job="'+j.id+'">'+s+'</button>'
function entry(j){
 let z=j.ctx||{},end=['complete','clarify'].includes(j.status),actions=btn(j,'log','详情')
 if(j.status=='clarify')actions+=btn(j,'edit','修改指令')
 if(j.status=='review')actions+=btn(j,'approve','批准当前步骤')
 if(['interrupted','failed','waiting'].includes(j.status))actions+=btn(j,'retry','继续')
 if(!end&&j.status!='cancelled')actions+=btn(j,'cancel',j.step==='resume'&&j.detail.includes('已提交')?'停止核验':'停止本任务')
 if(z.view||z.opview)actions+=btn(j,'view','查看流场')
 if(z.comparison)actions+=btn(j,'real','实算对照')
 if(z.report)actions+='<a href="/runs/'+j.id+'/report.pdf" target="_blank">报告 PDF ↗</a> '
 if(z.design&&j.progress)actions+=btn(j,'front','查看前沿')+btn(j,'verify','用此叶型建 Fluent 工况库')
 if(z.design&&j.progress)actions+='<a href="/runs/'+j.id+'/pareto.json" target="_blank">优化数据 ↗</a>'
 if(j.plan?.includes('resume'))actions+='<a href="http://127.0.0.1:8865/training" target="_blank">训练监控 ↗</a>'
 if(z.done?.includes('resume')&&j.detail.includes('已核实'))actions+='<a href="/runs/'+j.id+'/resume.json" target="_blank">续训回执 ↗</a>'
 if(z.done?.includes('grid'))actions+='<a href="/runs/'+j.id+'/grid.json" target="_blank">网格记录 ↗</a>'
 let llm=j.qwen
 if(llm?.receipt)actions+='<a href="/runs/'+j.id+'/qwen.json" target="_blank">推理回执 ↗</a>'
 let routing=llm?.receipt?'<br><small>'+esc(llm.model)+' · '+esc(llm.backend.split(' · ')[0])+(llm.nodes?.length?' · '+esc(llm.nodes.map(k=>C.nodes[k]).join(' → ')):'')+'</small>':''
 return '<div class="entry"><small>'+j.created.substring(5,16).replace('T',' ')+' · '+j.id+'</small><br>'+esc(j.task)+'<br><strong>'+labels[j.status]+'　'+esc(C.nodes[j.step]||'')+'</strong> '+esc(j.detail)+' '+routing+'<br>'+actions+'</div>'
}
async function detail(id){
 let v=await req('/api/events?id='+id);let j=S.jobs.find(j=>j.id==id)
 $('events').innerHTML='<details><summary>查看输入与计算预算</summary>'+esc(JSON.stringify(j.config,null,2))+'</details>'+v.rows.slice().reverse().map(r=>{let b=JSON.parse(r.body);return '<div class="entry"><small>'+r.ts.slice(11,19)+'</small> '+esc(r.kind)+' '+esc(C.nodes[b.step]||'')+'<br>'+esc(b.message||b.output||b.error||b.action||b.task||'')+'<details><summary>原始记录</summary><pre>'+esc(JSON.stringify(b,null,2))+'</pre></details></div>'}).join('')+'<pre>'+esc(v.tail)+'</pre>'
}
async function handle(e){
 let {act,job}=e.target.dataset;if(!job)return
 let j=S.jobs.find(j=>j.id==job)
 if(act=='edit'){tab('chat');$('task').value=j.task;$('task').focus();return}
 if(act=='front'){tab('view');return showFront(job,true)}
 if(act=='verify'){
  await catalog();$('saved').value=j.ctx.design;$('saved').onchange()
  if(val('saved')!==j.ctx.design)return toast('请核对已保存的叶型记录')
  $('source').value='fluent';$('source').onchange()
  $('template').value='新叶片实算';$('template').onchange();tab('work')
  $('flows').focus();toast('已带入 '+j.ctx.design+'，核对流量后提交。当前尚未启动计算。');return
 }
 if(act=='log'){tab('work');focus=job;await detail(job);$('events').scrollIntoView({block:'center'});return}
 if(act=='view'||act=='real'){await catalog();tab('view');return scene(act=='real'?job+'-real':j.ctx.view||j.ctx.opview)}
 if(act=='cancel'&&!confirm(j.step==='resume'?'停止本次工作台核验。已提交的训练仍由训练监控页管理。':'只停止所选工作台任务。已在执行的计算将在可停止的边界退出。'))return
 if(act=='approve'&&!confirm('批准 '+C.nodes[j.step]+'？\n'+JSON.stringify(j.config,null,1)))return
 await req('/api/action',{id:job,action:act});if(act==='approve'||act==='retry')watch=job;await refresh()
}
$('jobs').onclick=$('messages').onclick=handle
let pending
function refresh(){
 if(pending)return pending
 pending=refreshOnce().finally(()=>pending=null)
 return pending
}
async function refreshOnce(){
 S=await req('/api/state');let x=S.live
 $('live').textContent='任务 · '+x.done+'/'+x.budget+'　训练监控 ↗';$('status').textContent=(x.verified?x.trial.profile+' · '+x.trial.completed_epochs+' / '+x.trial.budget+' 轮':(x.state==='stopped_at_checkpoint'?'已保存检查点 · '+x.trial.completed_epochs+' 轮':x.state))+(x.verified?'　训练 GPU '+(x.temp??'—')+' °C':'')+'　可用内存 '+fmt(x.ram/1024,1)+' GiB'
 let mark=S.jobs.map(j=>j.id+j.step+j.status+j.detail).join('')
 if(mark!=last){
  last=mark;$('jobs').innerHTML=S.jobs.map(entry).join('');$('messages').innerHTML=S.jobs.filter(j=>j.config.mode!='manual').map(entry).join('')||'<p>可输入需求，由本地模型选择工作流。</p>'
  if(focus)await detail(focus)
  if(etag!==''&&etag!=S.jobs.filter(j=>j.status=='complete').length)await catalog()
  etag=S.jobs.filter(j=>j.status=='complete').length
 }
 let j=S.jobs.find(j=>j.id==watch)
 if(j){
  $('progress').textContent=labels[j.status]+' · '+j.detail+(j.step=='design'&&j.progress?' · '+j.progress.evaluations+'/'+j.progress.budget:'')
  if(['failed','cancelled','interrupted','waiting','review','clarify'].includes(j.status)){delete $('predict').dataset.busy;$('predict').disabled=!$('shape').hidden&&editor.invalid();lastStart=0;$('timing').textContent=j.detail;if(j.status!=='waiting')watch=null}
  if(j.status=='complete'){if(j.qwen)refreshQwen().catch(e=>toast(e.message));watch=null;delete $('predict').dataset.busy;$('predict').disabled=!$('shape').hidden&&editor.invalid();if(!C.items.some(i=>i.id===j.id&&i.category==='view'))await catalog();if(j.ctx?.view||j.ctx?.opview)await scene(j.ctx.view||j.ctx.opview);if(j.ctx?.done?.includes('cad'))editor.request();if(j.ctx?.design&&j.progress)await showFront(j.id);toast(j.detail.slice(0,100))}
 }
}
$('search').onclick=async()=>{let a=await req('/api/search?q='+encodeURIComponent(val('memo')));$('notes').innerHTML=a.map(x=>'<div class="entry"><small>'+esc(x.id)+' · '+esc(x.kind)+'</small><br>'+esc(x.body)+'</div>').join('')||'暂无匹配记录'}
$('remember').onclick=async()=>{await req('/api/note',{body:val('memo')});toast('已写入本机数据库');$('search').click()}
async function showFront(id,scroll=false){
 const p=await req('/runs/'+id+'/pareto.json'),target=$('front')
 if(p.protocol!=='eta_up_U_down_v2'){target.hidden=false;target.textContent='此记录来自早期三目标演示。当前工作流采用效率与特征流速双目标。';return}
 const job=S.jobs.find(j=>j.id==id),m=modelList.find(v=>v.id==job.ctx.model),r=p.results
 const ids=[...p.front].sort((a,b)=>r[a].y.U-r[b].y.U)
 const domain=k=>{let t=r.map(q=>q.y[k]);return [Math.min(...t),Math.max(...t)]}
 let [u0,u1]=domain('U'),[e0,e1]=domain('eta')
 let x=i=>88+672*(r[i].y.U-u0)/Math.max(1e-12,u1-u0),y=i=>248-210*(r[i].y.eta-e0)/Math.max(1e-12,e1-e0)
 const ticks=[0,.25,.5,.75,1],tabnums='font-size="13" fill="#496578"'
 target.hidden=false
 target.innerHTML='<div class="row"><h2>效率与特征流速 · Pareto 前沿</h2><span class="tag">'+esc(p.method)+'　'+ids.length+' / '+r.length+'</span></div><p>'+esc(m?.name||job.ctx.model)+'　·　H ≥ '+fmt(p.minHead,4)+' m　·　向左降低 U*，向上提高整转子效率。灰点为其余候选，空心点为约束未通过。</p><div class="pareto-body"><svg viewBox="0 0 800 305" aria-label="双目标候选散点图">'+
 ticks.map(v=>'<path d="M88 '+(248-210*v)+'H760 M'+(88+672*v)+' 38V248" stroke="#d4e5e7"/><text x="74" y="'+(253-210*v)+'" text-anchor="end" '+tabnums+'>'+fmt(100*(e0+(e1-e0)*v),2)+'</text><text x="'+(88+672*v)+'" y="271" text-anchor="middle" '+tabnums+'>'+fmt(u0+(u1-u0)*v,4)+'</text>').join('')+'<text x="30" y="18" '+tabnums+'>η / % ↑</text><text x="343" y="300" '+tabnums+'>← U* / (m/s)</text><polyline points="'+ids.map(i=>x(i)+','+y(i)).join(' ')+'" stroke="#007b7e" stroke-width="2" fill="none"/>'+
 [...r.keys()].filter(i=>!ids.includes(i)).concat(ids).map(i=>'<circle data-dot="'+i+'" cx="'+x(i)+'" cy="'+y(i)+'" r="'+(ids.includes(i)?5:3.2)+'" fill="'+(r[i].violation>0?'white':ids.includes(i)?'#058982':'#a6b6bf')+'" stroke="'+(r[i].violation>0?'#ad7759':'#ffffff')+'"><title>第 '+(i+1)+' 号　η '+fmt(r[i].y.eta*100,3)+'%　U* '+fmt(r[i].y.U,4)+' m/s　H '+fmt(r[i].y.H,5)+' m</title></circle>').join('')+
 '<circle id="marker" stroke="#df703b" stroke-width="3" fill="none" r="9" pointer-events="none"/></svg><div><div class="row"><button id="lowU">最低 U*</button><button id="joint">折中解</button><button id="highE">最高效率</button></div><label>前沿候选<select id="which"></select></label><div id="pointProps"></div><button class="primary wide" id="applyDesign">带入叶型编辑器</button></div></div>'
 options('which',ids.map(i=>[i,'第 '+(i+1)+' 号 · '+fmt(r[i].y.U,4)+' m/s']),p.selected)
 function select(i){
  $('which').value=i;$('marker').setAttribute('cx',x(i));$('marker').setAttribute('cy',y(i))
  let a=r[i].y;$('pointProps').innerHTML='<p>整转子效率　<b>'+fmt(a.eta*100,3)+'%</b><br>特征流速　<b>'+fmt(a.U,4)+' m/s</b><br>扬程　<b>'+fmt(a.H,5)+' m</b></p>'
 }
 $('lowU').onclick=()=>select(ids[0]);$('highE').onclick=()=>select(ids.reduce((a,b)=>r[a].y.eta>=r[b].y.eta?a:b));$('joint').onclick=()=>select(p.selected)
 $('which').onchange=()=>select(num('which'))
 target.querySelectorAll('[data-dot]').forEach(el=>{if(ids.includes(+el.dataset.dot)){el.style.cursor='pointer';el.onclick=()=>select(+el.dataset.dot)}})
 $('applyDesign').onclick=()=>{
  let k=num('which'),w=r[k].weights
  if(m){$('model').value=m.id;model()}
  $('saved').value=''
  $('layers').querySelectorAll('input').forEach((v,j)=>{v.value=w.reduce((s,z,i)=>s+z*C.base[i][Math.floor(j/7)][j%7],0)*(j%7<2?1000:1)})
  activeWeights=[...w];editor.request();$('layers').parentElement.open=true
  $('layers').scrollIntoView({block:'center'});$('progress').textContent='第 '+(k+1)+' 号型线已带入。点击“部署并计算流场”生成对应场。';bindings()
 }
 select(p.selected);if(scroll)target.scrollIntoView({block:'center'})
}

await catalog(true);await refresh()
const recent=S.jobs.find(j=>j.status==='complete'&&j.ctx?.design&&j.progress)
if(recent)await showFront(recent.id)
async function poll(){if(!document.hidden)await refresh().catch(e=>toast(e.message));setTimeout(poll,4500)}
poll();setInterval(()=>{if(watch&&!document.hidden)refresh().catch(e=>toast(e.message))},325)
