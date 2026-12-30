// Vertices are sampled by the original BladeOptimizerLFR.BladeVoid in the local CAD adapter.
const $=id=>document.getElementById(id),canvas=$('preview'),g=canvas.getContext('2d')
let pts,az=-.25,el=.72,zoom=1,drag=null,span=2,serial=0,timer,url,params,active=false,redraw=0
const five=[0,.25,.5,.75,1]
const names=['h / mm','t / mm','C₁','C₂','t₁','t₂','t₃']
function at(side,i,j){
 let k=((side*41+i)*121+j)*3
 return [pts[k],pts[k+1],pts[k+2]]
}
function draw(){
 redraw=0
 if(!canvas.clientWidth)return
 let d=Math.min(window.devicePixelRatio||1,2),w=canvas.clientWidth,h=canvas.clientHeight
 canvas.width=w*d;canvas.height=h*d;g.scale(d,d)
 if(!pts)return
 let cs=Math.cos(az),sn=Math.sin(az),ce=Math.cos(el),se=Math.sin(el),scale=zoom*Math.min(w/.149,h/.112)
 function project([x,y,z]){
  let tangent=.873*y-.488*x,r=.873*x+.488*y-.068,ax=z-.055
  let u=.52*tangent+.854*ax,v=.854*tangent-.52*ax
  let a=cs*u-sn*r,b=cs*r+sn*u
  return [w*.5+scale*a,h*.52+scale*(ce*v+se*b),scale*(se*v-ce*b)]
 }
 let faces=[],lines=[]
 let ds=drag?4:2,dc=drag?5:2
 const views=[0,1].map(s=>Array.from({length:40/ds+1},(_,i)=>Array.from({length:120/dc+1},(_,j)=>project(at(s,i*ds,j*dc)))))
 function quad(a,b,c,d,cap){
  let x=b.map((u,i)=>u-a[i]),y=d.map((u,i)=>u-a[i])
  let n=[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]]
  let lum=Math.abs(-.26*n[0]-.52*n[1]+.81*n[2])/(Math.hypot(...n)||1)
  faces.push([(a[2]+b[2]+c[2]+d[2])/4,[a,b,c,d],cap?'hsl(189 30% '+(31+20*lum)+'%)':'hsl(182 42% '+(38+43*lum)+'%)'])
 }
 for(let net of views)for(let i=1;i<net.length;i++)for(let j=1;j<net[i].length;j++)quad(net[i-1][j-1],net[i-1][j],net[i][j],net[i][j-1])
 for(let i of [0,40/ds])for(let j=1;j<views[0][i].length;j++)quad(views[0][i][j-1],views[0][i][j],views[1][i][j],views[1][i][j-1],true)
 for(let [,vs,c] of faces.sort((a,b)=>a[0]-b[0])){
  g.beginPath();for(let p of vs)g.lineTo(p[0],p[1]);g.closePath();g.fillStyle=g.strokeStyle=c;g.lineWidth=.65;g.fill();g.stroke()
 }
 for(let s of [...five.keys()].filter(k=>k!==span).concat(span)){
  g.beginPath()
  for(let k=0;k<=241;k++){let p=project(at(k>120?1:0,10*s,k>120?241-k:k));g.lineTo(p[0],p[1])}
  g.strokeStyle=s===span?'#ffbc60':'#cefcff80';g.lineWidth=s===span?2:1;g.stroke()
 }
 canvas.dataset.span=five[span];canvas.dataset.geometry=params.geometry
}
function schedule(){if(!redraw)redraw=requestAnimationFrame(draw)}
$('homeBlade').onclick=()=>{az=-.25;el=.72;zoom=1;schedule()}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]}
canvas.onpointermove=e=>{if(!drag)return;az+=(e.clientX-drag[0])*.012;el+=(e.clientY-drag[1])*.012;drag=[e.clientX,e.clientY];schedule()}
canvas.onlostpointercapture=()=>{drag=null;schedule()}
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.4,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));schedule()}
new ResizeObserver(schedule).observe(canvas)
function profile(){
 if(!pts)return
 let row=span*10,r=Math.hypot(...at(0,row,0).slice(0,2))*1000
 $('radius').textContent='R '+r.toFixed(3)+' mm'
 let up=[],dn=[],axis=[]
 for(let j=0;j<=120;j++){
  let top=at(0,row,j)[2],btm=at(1,row,j)[2],ref=at(0,row,0)[2]+(at(0,row,120)[2]-at(0,row,0)[2])*j/120
  let p=z=>(28+j*2.6).toFixed(1)+','+(37-(z-ref)*2600).toFixed(2)
  up.push(p(top));dn.push(p(btm));axis.push(p((top+btm)/2))
 }
 $('sectionLine').innerHTML='<g font-size="10" fill="#678294">'+[0,10,20,30].map(v=>'<path d="M26 '+(37+v*2.6)+'H341" stroke="#d3e4e9"/><text x="1" y="'+(40+v*2.6)+'">'+(v?-v:0)+'</text>').join('')+'<text x="1" y="13">Δz / mm</text><text x="26" y="139">0</text><text x="134" y="139">弦向坐标 ξ</text><text x="335" y="139">1</text></g><polygon points="'+up.concat(dn.reverse()).join(' ')+'" fill="#d8efec" stroke="#00847f" stroke-width="1.7"/><polyline points="'+axis.join(' ')+'" stroke="#be641b" stroke-width="1.5" stroke-dasharray="5 3" fill="none"/>'
 $('spanLabel').textContent='距直弦轴向偏移 · 虚线为中弧线 · θ₀ = '+params.theta[span].toFixed(2)+' rad'
 schedule()
}
export function bladeEditor({req,base,getConfig,manual,onChange}){
 let invalid=true
 function lock(v){
  invalid=v;$('solidVerify').disabled=v
  if(!$('shape').hidden&&!$('predict').dataset.busy)$('predict').disabled=v
 }
 function diagnostic(a){
  let m=a.checks
  $('checkTitle').textContent='预检通过 · '+a.trust
  $('checkReport').textContent='入口余量 '+(1000*m.sampled_z_min_m).toFixed(3)+' mm　出口余量 '+(1000*m.axial_outlet_clearance_m).toFixed(3)+' mm　扇区余角 '+(180*m.minimum_sector_angular_clearance_rad/Math.PI).toFixed(3)+'°'
  $('solidReport').textContent=a.solid?'OCCT 实体通过 · 5 个旋转位置均通过干涉检查':'81 × 401 采样与样条厚度检查通过 · CAD 实体待核验，提交后到工作流批准'
  $('checkTitle').parentElement.parentElement.classList.remove('bad')
  $('restoreBlade').hidden=true
  lock(false)
 }
 const inputs=()=>[...$('layers').querySelectorAll('input')]
 let lastKey='',currentView=null
 function controls(){
  $('spanTabs').innerHTML=five.map((s,i)=>'<button data-level="'+i+'" class="'+(i===span?'selected':'')+'">'+s.toFixed(2)+'</button>').join('')
  $('param').innerHTML=names.map((s,j)=>{
   let vals=base.map(b=>b[span][j]*(j<2?1000:1)),v=inputs()[7*span+j].value
   let min=Math.min(...vals),max=Math.max(...vals),step=(max-min)/500
   let precision=j<2?5:6,f=10**precision
   let display=v===''?'':(Math.min(Math.floor(max*f),Math.max(Math.ceil(min*f),Math.round(+v*f)))/f).toFixed(precision)
   if(+v<min-1e-8||+v>max+1e-8||!step)display=v===''?'':(+v).toFixed(precision)
   return '<label>'+s+'<input type="number" step="any" min="'+min+'" max="'+max+'" aria-label="当前截面 '+s+'" data-p="'+j+'" value="'+display+'" title="模型范围 '+min+' 至 '+max+'"><input type="range" aria-label="调节 '+s+'" data-p="'+j+'" min="'+min+'" max="'+max+'" step="'+(step||1)+'" value="'+v+'" '+(step?'':'disabled')+'></label>'
  }).join('')
 }
 function compare(){
  if(!currentView||!params)return
  let matches=currentView.cad?.geometry===params.geometry||currentView.blade.flat().every((v,i)=>Math.abs(params.layers[i]-v)<1e-12)
  $('syncState').textContent=matches?'叶型与已显示流场一致':'当前为编辑预览，流场仍对应上次计算。点击部署更新。'
  $('syncState').classList.toggle('pending',!matches)
 }
 function request(rebuild=true){
  clearTimeout(timer);const id=++serial
  if(rebuild)controls()
  lock(true)
  $('restoreBlade').hidden=true
  $('checkTitle').textContent='核对几何中…';$('checkReport').textContent='';$('solidReport').textContent=''
  let c=getConfig();$('bladeState').textContent='计算型线…';$('designJSON').hidden=true
  timer=setTimeout(async()=>{
   try{
    let a=await req('/api/geometry',{anchor:c.anchor,weights:c.weights,layers:c.layers,saved:c.saved});if(id!==serial)return
    params=a;params.saved=c.saved;pts=new Float32Array(Uint8Array.from(atob(a.points),s=>s.charCodeAt(0)).buffer)
    if(c.saved){inputs().forEach((x,i)=>x.value=a.layers[i]*(i%7<2?1000:1));controls()}
    $('bladeState').textContent='41 × 121 · '+a.geometry.slice(0,8)
    $('cadNote').textContent='BladeOptimizerLFR · h 为最大弯度，t 为轴向半厚度'
    if(url)URL.revokeObjectURL(url)
    url=URL.createObjectURL(new Blob([JSON.stringify(a.parameters,null,2)],{type:'application/json'}))
    $('designJSON').href=url;$('designJSON').download='blade_params.json';$('designJSON').hidden=false
    diagnostic(a);profile();compare();onChange?.(a)
   }catch(e){if(id===serial){
     lock(true);$('restoreBlade').hidden=!params;$('checkTitle').textContent='几何检查未通过'
     $('checkTitle').parentElement.parentElement.classList.add('bad')
     $('checkReport').textContent=e.message
     $('bladeState').textContent='型线无效 · 保留上次预览';$('cadNote').textContent=e.message;$('syncState').textContent=e.message;$('syncState').classList.add('pending')}}
  },65)
 }
 $('restoreBlade').onclick=()=>{
  if(!params)return
  manual();inputs().forEach((x,i)=>x.value=params.layers[i]*(i%7<2?1000:1))
  if(params.saved)$('saved').value=params.saved
  request()
 }
 $('spanTabs').onclick=e=>{if(e.target.dataset.level==null)return;span=+e.target.dataset.level;controls();profile()}
 $('param').oninput=e=>{
  let v=e.target,j=+v.dataset.p;if(v.value===''){inputs()[span*7+j].value='';manual();request(false);return}
  let x=inputs()[span*7+j];x.value=v.value;manual()
  for(let el of v.parentElement.querySelectorAll('input'))if(el!==v)el.value=v.type==='range'?Number(v.value).toFixed(7):v.value
  request(false)
 }
 return {request,invalid:()=>invalid,show(a){currentView=a;if(!invalid)compare()}}
}

