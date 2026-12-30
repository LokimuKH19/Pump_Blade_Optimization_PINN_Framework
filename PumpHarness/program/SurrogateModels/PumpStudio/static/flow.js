const $=id=>document.getElementById(id),canvas=$('flow'),ctx=canvas.getContext('2d'),bg=document.createElement('canvas'),g=bg.getContext('2d'),pi=Math.PI,phi=pi/3
const vir=['#440154','#414487','#2a788e','#22a884','#7ad151','#fde725'],plasma=['#0d0887','#6a00a8','#b12a90','#e16462','#fca636','#f0f921'],div=['#294ca8','#88b7ff','#d9e5ef','#fa9983','#b2182b']
let w,h,scale,az=1.28,el=.42,zoom=1,data,grid,mesh,mask,nr,nt,nz,n,omega,channel,palette,lo,hi,drag,pause=false,dirty=true,particles=[],depth,clock=0,sx,sy,cs,sn,ce,se,cen
const clamp=(x,m=1)=>Math.max(0,Math.min(x,m)),frac=x=>x-Math.floor(x)
function color(t){
 let f=clamp(t)*(palette.length-1),i=Math.min(palette.length-2,Math.floor(f)),a=parseInt(palette[i].slice(1),16),b=parseInt(palette[i+1].slice(1),16)
 return 'rgb('+[16,8,0].map(s=>Math.round(((a>>s)&255)*(1-f+i)+((b>>s)&255)*(f-i))).join(',')+')'
}
const colors=[],labels=['径向速度 Ur','周向速度 Uθ','轴向速度 Uz','静压 P','相对速度 |W|','绝对速度 |V|']
let steps=0,traceTime=0,frames=0,lastInfo=0
function project(x,y,z){
 x-=cen[0];y-=cen[1];z-=cen[2]
 let a=cs*x-sn*y,b=sn*x+cs*y
 return [sx+a*scale,sy-(z*ce-b*se)*scale,z*se+b*ce]
}
function point(r,a,z){return project(r*Math.cos(a),r*Math.sin(a),z)}
function field(pos,ch){
 const [r,a,z]=pos;if(r<.0605||r>.08||z<0||z>.125)return NaN
 let u=clamp((r-.0605)/.0195)*(nr-1),v=frac(a/phi)*(nt-1),t=z/.125*(nz-1),i=Math.min(nr-2,u|0),j=Math.min(nt-2,v|0),k=Math.min(nz-2,t|0)
 if(mask[(Math.round(u)*nt+Math.round(v))*nz+Math.round(t)])return NaN
 let sum=0,ws=0;u-=i;v-=j;t-=k
 for(let x=0;x<2;x++)for(let y=0;y<2;y++){
  let idx=((i+x)*nt+j+y)*nz+k,w=(x?u:1-u)*(y?v:1-v)
  if(!mask[idx]){sum+=w*(1-t)*grid[ch*n+idx];ws+=w*(1-t)}
  if(!mask[idx+1]){sum+=w*t*grid[ch*n+idx+1];ws+=w*t}
 }return ws>0?sum/ws:NaN
}
function velocity(p){return [field(p,0),field(p,1)/p[0]-omega,field(p,2)]}
function advance(p,dt){let a=velocity(p);if(!Number.isFinite(a[0]))return null
 let m=p.map((v,i)=>v+a[i]*dt*.5),b=velocity(m);if(!Number.isFinite(b[0]))return null
 let next=p.map((v,i)=>v+dt*b[i]);return Number.isFinite(field(next,2))?next:null}
function spawn(init){
 let a=[.061+Math.random()*.0185,Math.random()*phi*($('full').checked?6:1),init?.124*Math.random():.0005]
 return {p:a,trail:[],age:0}
}
function face(a,b,c,fill,alpha,solid){
 let ar=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);if(Math.abs(ar)<.001)return
 g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.lineTo(c[0],c[1]);g.closePath();g.fillStyle=fill;g.globalAlpha=alpha;g.fill()
 g.strokeStyle=fill;g.lineWidth=.66;g.stroke();g.globalAlpha=1
 if(!solid)return
 const left=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))),right=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0]))),top=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))),bottom=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])))
 for(let y=top;y<=bottom;y++)for(let x=left;x<=right;x++){
  let u=((x-a[0])*(c[1]-a[1])-(y-a[1])*(c[0]-a[0]))/ar,v=((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))/ar
  if(u>=0&&v>=0&&u+v<=1){let q=y*w+x;depth[q]=Math.max(depth[q],a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]))}
 }
}
function line(arr,style,wide=1){
 g.strokeStyle=style;g.lineWidth=wide;g.beginPath()
 arr.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.stroke()
}
function rebuild(){
 dirty=false;w=bg.width=canvas.width=canvas.clientWidth;h=bg.height=canvas.height=canvas.clientHeight;if(!w||!h){dirty=true;return}
 const copies=$('full').checked?6:1,mode=$('section').value,s=+$('slice').value/100
 depth=new Float32Array(w*h).fill(-Infinity);cen=copies==1?[.058,.033,.0625]:[0,0,.0625];sx=w*.5;sy=h*.49;scale=zoom*Math.min(w/(copies==1?.125:.19),h/(copies==1?.168:.225))
 cs=Math.cos(az);sn=Math.sin(az);ce=Math.cos(el);se=Math.sin(el);channel=+$('channel').value;palette=channel===3?plasma:channel<2?div:vir;[lo,hi]=data.ranges[channel];if(channel<2){hi=Math.max(Math.abs(lo),Math.abs(hi));lo=-hi}
 for(let i=0;i<=255;i++)colors[i]=color(i/255)
 $('unit').textContent=labels[channel]+(channel==3?' · kPa':' · m/s');$('low').textContent=(lo/(channel==3?1000:1)).toFixed(2);$('high').textContent=(hi/(channel==3?1000:1)).toFixed(2);document.querySelector('.gradient').style.background='linear-gradient(90deg,'+palette.join(',')+')'
 $('position').textContent=(mode=='z'?'z / H':'span')+' '+s.toFixed(2)
 const faces=[],cloud=[]
 $('slice').disabled=$('s40').disabled=$('s60').disabled=mode!=='r'&&mode!=='z'
 if(mode==='cloud'||mode==='off')$('position').textContent=mode==='cloud'?'三维标量场':'仅叶片'
 document.querySelector('.legend').hidden=mode==='off'
 canvas.dataset.channel=data.channels[channel];canvas.dataset.scene=data.id;canvas.dataset.mode=mode
 function add(a,b,c,f,alpha=1,solid=true){faces.push([(a[2]+b[2]+c[2])/3,a,b,c,f,alpha,solid])}
 for(let l=0;l<copies;l++){
  const shift=l*phi,ca=Math.cos(shift),sa=Math.sin(shift)
  for(let r of [.0605,.08])for(let z of [0,.125])line(Array.from({length:37},(_,j)=>point(r,shift+j*phi/36,z)),'#92cde599')
  for(let r of [.0605,.08])for(let a of [0,phi])line([point(r,a+shift,0),point(r,a+shift,.125)],'#80cbe855')
  for(let i=0;i<mesh.length;i+=9){
   let pt=j=>project(ca*mesh[j]-sa*mesh[j+1],sa*mesh[j]+ca*mesh[j+1],mesh[j+2]),a=pt(i),b=pt(i+3),c=pt(i+6)
   let v=b.map((t,j)=>t-a[j]),u=c.map((t,j)=>t-a[j]);v[2]*=scale;u[2]*=scale
   let x=v[1]*u[2]-u[1]*v[2],y=v[2]*u[0]-v[0]*u[2],z=v[0]*u[1]-v[1]*u[0],lum=Math.abs(-.26*x-.71*y+.65*z)/(Math.hypot(x,y,z)||1)
   add(a,b,c,'hsl(195 36% '+Math.round(44+49*lum)+'%)')
  }
  if(mode=='cloud'){
   const stride=Math.max(1,Math.ceil(Math.cbrt(n*copies/25000)))
   for(let i=0;i<nr;i+=stride)for(let j=0;j<nt-1;j+=stride)for(let k=0;k<nz;k+=stride){
    let t=(i*nt+j)*nz+k;if(mask[t])continue
    cloud.push([...point(.0605+.0195*i/(nr-1),shift+phi*j/(nt-1),.125*k/(nz-1)),colors[Math.floor(255*clamp((grid[channel*n+t]-lo)/(hi-lo||1)))]])
   }
  }
  if(mode=='z'||mode=='r'){
   let radial=mode=='r',m=radial?nz-1:nr-1,at=(x,y)=>[.0605+.0195*(radial?s:y/m),shift+phi*x/(nt-1),.125*(radial?y/m:s)]
   for(let i=0;i<nt-1;i++)for(let j=0;j<m;j++){
    let val=field(at(i+.5,j+.5),channel);if(!Number.isFinite(val))continue
    let p=(x,y)=>point(...at(x,y)),a=p(i,j),b=p(i+1,j),c=p(i+1,j+1),d=p(i,j+1),f=colors[Math.floor(255*clamp((val-lo)/(hi-lo||1)))]
    add(a,b,c,f,.83,false);add(c,d,a,f,.83,false)
   }
  }
 }
 faces.sort((a,b)=>a[0]-b[0]).forEach(a=>face(...a.slice(1)))
 let plotted=0
 const radius=Math.max(1.6,Math.min(5,scale*(copies>1?.0013:.0018)))
 g.globalAlpha=copies>1?.34:.55
 for(let [x,y,z,c] of cloud.sort((a,b)=>a[2]-b[2]))if(x>=0&&x<w&&y>=0&&y<h&&z>=depth[(y|0)*w+(x|0)]){
  g.fillStyle=c;g.fillRect(x-radius,y-radius,2*radius,2*radius);plotted++
 }
 g.globalAlpha=1
 const count=mode==='cloud'?plotted:faces.filter(f=>!f[6]).length/2
 canvas.dataset.drawn=count
 $('drawn').textContent=mode==='off'?'几何显示':labels[channel]+' · '+count+(mode==='cloud'?' 点':' 个面元')
 for(let [s,k,col] of [['X',0,'#eeac88'],['Y',1,'#6ed9ba'],['Z',2,'#96cfff']]){
  let a=cen.slice();a[k]+=.016;let [x,y]=project(...a);x=(x-sx)*30/(.016*scale)+53;y=(y-sy)*30/(.016*scale)+53;line([[53,53],[x,y]],col,1.6);g.fillStyle=col;g.fillText(s,x+3,y-3)
 }
}
function tick(ts){
 requestAnimationFrame(tick);if(!data||document.hidden||!canvas.clientWidth)return
 if(!dirty&&(ts-clock<40||pause||!$('particles').checked))return
 let step=Math.min(.06,(ts-clock)/1000)*+$('speed').value;clock=ts
 if(dirty)rebuild()
 ctx.clearRect(0,0,w,h);ctx.drawImage(bg,0,0)
 if(!$('particles').checked){$('trace').textContent='粒子已关闭';return}
 let visible=0
 if(!pause){frames++;traceTime+=step}
 let all=$('full').checked;ctx.lineWidth=1.25
 for(let i=0;i<particles.length;i++){
  let o=particles[i],cnt=Math.ceil(step/.0009)
  if(!pause)for(let j=0;j<cnt;j++){
   let p=advance(o.p,step/cnt);o.age+=step/cnt
   if(!p||o.age>.56){particles[i]=o=spawn(false);break}
   if(!all&&(p[1]>=phi||p[1]<0)){p[1]=frac(p[1]/phi)*phi;o.trail=[]}
   o.p=p;steps++
  }
  if(!pause){o.trail.push(o.p);if(o.trail.length>8)o.trail.shift()}
  let prev;for(const p of o.trail){
   const [x,y,z]=point(...p);if(z<depth[(y|0)*w+(x|0)]){prev=null;continue}
   if(prev){ctx.strokeStyle='#b5fff6b0';ctx.beginPath();ctx.moveTo(...prev);ctx.lineTo(x,y);ctx.stroke()}prev=[x,y]
  }
  if(prev){visible++;ctx.fillStyle='#ecfffd';ctx.fillRect(prev[0]-1,prev[1]-1,2.2,2.2)}
 }
 if(pause||ts-lastInfo>220){
  lastInfo=ts;canvas.dataset.steps=steps
  $('trace').textContent=(pause?'已暂停':'RK2')+' · '+visible+' / '+particles.length+' 可见 · '+traceTime.toFixed(3)+' s'
 }
}
export function load(a,buf){
 let count=a.shape.reduce((m,c)=>m*c,1),nc=a.channels.length
 if((nc!==5&&nc!==6)||buf.byteLength!==36*a.triangles+(4*nc+1)*count)throw Error('场文件与网格尺寸不符')
 data=a;[nr,nt,nz]=a.shape;n=count
 mesh=new Float32Array(buf,0,a.triangles*9)
 const old=new Float32Array(buf,mesh.byteLength,n*nc)
 grid=old;mask=new Uint8Array(buf,mesh.byteLength+old.byteLength,n);omega=-pi*a.y.rpm/30
 if(nc===5){
  grid=new Float32Array(n*6);grid.set(old);const values=[]
  for(let i=0;i<n;i++){let v=Math.hypot(grid[i],grid[n+i],grid[2*n+i]);grid[5*n+i]=v;if(!mask[i])values.push(v)}
  values.sort((a,b)=>a-b);data.channels.push('Vabs');data.ranges.push([values[Math.floor(values.length*.01)],values[Math.floor(values.length*.99)]])
 }
 steps=0;frames=0;traceTime=0;clock=performance.now();lastInfo=-Infinity
 particles=Array.from({length:240},()=>spawn(true));dirty=true
}
$('reset').onclick=()=>{az=1.28;el=.42;zoom=1;dirty=true}
$('play').onclick=()=>{pause=!pause;$('play').textContent=pause?'继续粒子':'暂停粒子';dirty=true}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]}
canvas.onpointermove=e=>{if(!drag)return;az+=(e.clientX-drag[0])*.012;el=Math.max(-1.56,Math.min(1.56,el+(e.clientY-drag[1])*.012));drag=[e.clientX,e.clientY];dirty=true}
canvas.onlostpointercapture=()=>drag=null;canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(4,Math.max(.4,zoom*Math.exp(-e.deltaY*.001)));dirty=true}
for(let id of ['channel','section','particles','full','slice'])$(id).oninput=()=>{dirty=true;if(id=='full')particles=particles.map(()=>spawn(true))}
for(let k of [40,60])$('s'+k).onclick=()=>{$('slice').value=k;dirty=true}
new ResizeObserver(()=>dirty=true).observe(canvas);requestAnimationFrame(tick)

