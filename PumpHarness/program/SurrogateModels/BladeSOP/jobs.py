"""Single local worker, portable saved runtime configuration, explicit subprocess stages."""
from pathlib import Path
import json,os,subprocess,sys,time
from .config import OperatingPoint
ROOT=Path(__file__).resolve().parents[1]
HOME=Path(__file__).resolve().parent
STATE=HOME/'runtime'

def runtimes():
    defaults={'python':sys.executable,
              'cad_python':os.environ.get('CAD_PYTHON') or str(Path.home()/'.conda/envs/blade_cad/python.exe')}
    file=HOME/'runtimes.json'
    return {**defaults,**(json.loads(file.read_text(encoding='utf-8')) if file.exists() else {})}

def load():
    path=STATE/'job.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

def alive(pid):
    if not pid: return False
    import ctypes
    k=ctypes.WinDLL('kernel32',use_last_error=True); k.OpenProcess.restype=ctypes.c_void_p
    k.CloseHandle.argtypes=[ctypes.c_void_p]; k.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    handle=k.OpenProcess(0x1000,False,int(pid))
    if not handle: return False
    try:
        status=ctypes.c_ulong(); return bool(k.GetExitCodeProcess(handle,ctypes.byref(status))) and status.value==259
    finally: k.CloseHandle(handle)

def launch(command,arguments):
    STATE.mkdir(exist_ok=True)
    lock=STATE/'lock'
    old=load()
    if old.get('state')=='running' and alive(old.get('pid')): raise ValueError('已有任务运行')
    if lock.exists():
        if time.time()-lock.stat().st_mtime<10: raise ValueError('任务正在启动')
        lock.unlink()
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.close(fd)
    try:
        runtime=runtimes()['cad_python' if command in ('blade','rotor') else 'python']
        log=STATE/(time.strftime('%Y%m%d_%H%M%S')+'_'+command+'.log')
        request=STATE/(log.stem+'.json'); request.write_text(json.dumps({'command':command,'arguments':arguments,'runtime':runtime}),encoding='utf-8')
        with log.open('wb') as stream:
            p=subprocess.Popen([runtimes()['python'],'-X','utf8','-m','BladeSOP.jobs',str(request)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        job={'state':'running','pid':p.pid,'command':command,'log':str(log),'started':time.time()}
        (STATE/'job.json').write_text(json.dumps(job),encoding='utf-8'); return job
    except Exception:
        lock.unlink(missing_ok=True); raise

def worker(request):
    data=json.loads(Path(request).read_text(encoding='utf-8'))
    for _ in range(50):
        if load().get('pid')==os.getpid(): break
        time.sleep(.1)
    job=load()
    try:
        subprocess.run([data['runtime'],'-X','utf8','-m','BladeSOP',data['command'],*data['arguments']],cwd=ROOT,check=True)
        job['state']='completed'
    except Exception as e: job.update(state='failed',error=str(e))
    finally:
        job['finished']=time.time(); (STATE/'job.json').write_text(json.dumps(job),encoding='utf-8'); (STATE/'lock').unlink(missing_ok=True)

if __name__=='__main__': worker(sys.argv[1])
