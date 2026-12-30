from models import *
def save_view(name,b,y,f,title,source,mask=None,model_id=None,stats=None):
 d=HOME/'views'/name;d.mkdir(exist_ok=True)
 import cad_preview
 nodes,cad=cad_preview.compute(b);tri=cad_preview.triangles(nodes)
 shape=f.shape[1:];s=surface(b,(41,121));_,_,_,xyz=grid(GEOM,shape);solid=s.contains(xyz)
 if mask is not None:solid |= mask
 need(f.shape==(4,*shape) and np.isfinite(f).all(),'场数据无效')
 r=np.linspace(.0605,.08,shape[0])
 rel=np.sqrt(f[0]**2+(f[1]+y['rpm']*math.pi/30*r[:,None,None])**2+f[2]**2)
 absolute=np.sqrt(f[0]**2+f[1]**2+f[2]**2)
 fields=np.concatenate([f,rel[None],absolute[None]],axis=0).astype('<f4')
 ranges=np.percentile(fields[:,~solid],[1,99],axis=1).T.tolist()
 data=dict(id=name,y=y,title=title,source=source,trust=confidence(b),shape=shape,cad=cad,model=model_id,timing=stats,extent=[.0605,.08,.125,6],ranges=ranges,triangles=len(tri),channels=NAMES+['Vrel','Vabs'],blade=vec(b).reshape(5,7).tolist())
 # Physical Cartesian vertices, cylindrical fields in channel-major order, voxel occupancy.
 with (d/'scene.bin').open('wb') as o:
  for x in (tri,fields,solid.astype('u1')):o.write(x.tobytes())
 write(d/'scene.json',data);write(d/'blade_params.json',b);np.save(d/'fields.npy',f)
 register(name,'view',dict(id=name,title=title,y=y,source=source));return data
def save_design(job,b,source,model,y,f):
 d=HOME/'designs'/job;d.mkdir(exist_ok=True);write(d/'blade_params.json',b);np.save(d/'base.npy',f)
 info=dict(id=job,source=source,model=model,y=y,sha=sha(d/'blade_params.json'),field_sha=sha(d/'base.npy'),trust=confidence(b));register(job,'design',info);return info
def load_design(name):
 info=meta(name,'design');d=HOME/'designs'/name
 need(info['sha']==sha(d/'blade_params.json') and info['field_sha']==sha(d/'base.npy'),'设计版本已变化')
 return validate(read(d/'blade_params.json')),info['y'],np.load(d/'base.npy')
def load_model(name,device='auto'):
 if sql("select id from registry where kind='model' and id=?",name):return Emulator(name)
 from native import Native
 return Native(name,device)
def predict(job,cfg,model=None):
 name=cfg['model'];net=model or load_model(name,cfg.get('device','auto'));info=net.info;kind=info['kind']
 write(HOME/'runs'/job/'deployment.json',dict(id=name,sha=net.sha,kind=kind))
 if kind in ('flow','speed'):
  b=net.b;x=float(cfg.get('point',info['points'][len(info['points'])//2]));y,f=net.predict(x);src=info['source']
 else:
  b=custom(cfg);y,f=net.predict(b);src=info.get('source','HFB-CFNO · 自定义叶片解析壁面，叶片与轮毂联合积分')
  save_design(job,b,src,name,y,f)
 if kind=='native':
  src=info['arch']+' · '+net.label+' · 叶片与旋转轮毂联合积分'
  return save_view(job,b,y,net.full,info['name'],src,net.mask,name,net.stats)
 return save_view(job,b,y,f,info['name'],src,model_id=name)
if __name__=='__main__':
 k='f41cd5fd2e495537';result=read(HOME/'views'/(k+'.json'));need(result['sha']==sha(champions()[k]['path']),'权重变化')
 save_view('baseline',base(1),result['y'],np.load(HOME/'views'/(k+'.npy')),'HFB-CFNO · f41cd5fd · TR01','历史最佳 · CPU 实际推理 · 解析叶面与旋转轮毂')
 print(active())

