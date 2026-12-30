"""Start or reopen the portable workbench. Ctrl+C stops this foreground host."""
from pathlib import Path
import json, os, subprocess, sys, time, urllib.request, webbrowser
from bootstrap import ensure_model
ensure_model()
root=Path(__file__).resolve().parent
studio=root/'SurrogateModels/PumpStudio'
kind=sys.argv[1]
port,script,name={'monitor':(8865,'monitor.py','Monitor'),'studio':(8867,'server.py','Studio')}[kind]
url='http://127.0.0.1:'+str(port)
def ready():
    try:
        with urllib.request.urlopen(url+'/health',timeout=1) as f:res=json.load(f)
    except OSError:return False
    if res.get('service')!='PumpHarness-'+name or Path(res['root'])!=root:
        raise SystemExit('Port already belongs to another application or copy: '+url)
    return True
def show():
    print(url,flush=True)
    if '--no-browser' not in sys.argv:webbrowser.open(url)
if ready():
    show()
    sys.exit()
process=subprocess.Popen([sys.executable,'-X','utf8',str(studio/script)],cwd=studio)
try:
    for _ in range(180):
        if process.poll() is not None:sys.exit(process.returncode)
        if ready():
            show()
            sys.exit(process.wait())
        time.sleep(.25)
    raise SystemExit('Startup timed out')
except KeyboardInterrupt:pass
finally:
    if process.poll() is None:process.terminate()
