"""One command orchestrates geometry, mesh and bounded CFD through the two runtimes."""
import subprocess
from pathlib import Path
from .jobs import runtimes,ROOT

def execute(source,case,config,scale=1000,size=None,correct=False,smoke=False):
    rt=runtimes()
    stages=[(rt['cad_python'],['blade','--input',str(source),'--output',str(case),'--scale',str(scale)]+(['--correct'] if correct else [])),
            (rt['python'],['mesh','--case',str(case)]+(['--size',str(size)] if size is not None else [])),
            (rt['python'],['cfd','--case',str(case),'--config',str(config)]+(['--smoke'] if smoke else []))]
    for executable,args in stages:
        print('STAGE',args[0],flush=True)
        subprocess.run([executable,'-X','utf8','-m','BladeSOP',*args],cwd=ROOT,check=True)
