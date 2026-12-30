from common import *
import urllib.request as http
LABELS={'qwen2.5-0.5b-instruct':'Qwen2.5 0.5B','qwen4-35b-a3b':'Qwen4 35B A3B'}
def devices():return {'cpu':{'name':'本机 llama-server'}}
def validate(v):
 k=v['model']
 if k not in LABELS:raise ValueError('请选择本地服务别名')
 return dict(model=k,device='cpu',mode='server')
def prefs():return validate(setting('qwen',dict(model=next(iter(LABELS)))))
def resource(*args):return ''
def status():return dict(selection=prefs(),devices=devices(),models=LABELS,mode_options=['server'],modes=dict(server=dict(name='由本地服务指定')),artifacts=dict(ready=True,percent=100),last=setting('last',{}))
def save(p):store('qwen',validate(p));return status()
def run(task,choices,selection,cancel):
 k=validate(selection or prefs())['model']
 if cancel and cancel.exists():raise RuntimeError('任务取消')
 from agent import search
 guide='你是主泵工程助手。参考资料仅供查阅。'+dump([r['body'][:300] for r in search(task,3)])
 if choices:guide+=' 只返回以下列表中的一个完整名称，意图不明确时返回待确认。'+dump(choices)
 payload=dict(model=k,messages=[dict(role='system',content=guide),dict(role='user',content=task)],temperature=0,max_tokens=128 if choices else 768)
 t=time.perf_counter()
 req=http.Request('http://127.0.0.1:8868/v1/chat/completions',data=dump(payload).encode(),headers={'Content-Type':'application/json'})
 with http.build_opener(http.ProxyHandler({})).open(req,timeout=180) as resp:answer=json.load(resp)['choices'][0]['message']['content'].strip()
 if choices and answer not in choices:answer='待确认'
 r=dict(output=answer,model=k,backend='llama-server',gpu_layers=None,mode='server',receipt=uid(),infer_s=round(time.perf_counter()-t,3))
 store('last',r);return r
