import argparse,json
from pathlib import Path
from .config import validate_blade,Rotor,OperatingPoint

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    for name in ('validate','blade'):
        s=sub.add_parser(name); s.add_argument('--input',type=Path,required=True); s.add_argument('--correct',action='store_true')
        if name=='blade': s.add_argument('--output',type=Path,required=True); s.add_argument('--scale',type=float,default=1000)
    s=sub.add_parser('rotor'); s.add_argument('--blade',type=Path,required=True); s.add_argument('--config',type=Path,required=True); s.add_argument('--output',type=Path,required=True); s.add_argument('--blade-to-mm',type=float,default=1)
    s=sub.add_parser('mesh'); s.add_argument('--case',type=Path,required=True); s.add_argument('--size',type=float,default=None)
    s=sub.add_parser('cfd'); s.add_argument('--case',type=Path,required=True); s.add_argument('--config',type=Path,required=True); s.add_argument('--smoke',action='store_true')
    s=sub.add_parser('pipeline'); s.add_argument('--input',type=Path,required=True); s.add_argument('--case',type=Path,required=True); s.add_argument('--config',type=Path,required=True); s.add_argument('--scale',type=float,default=1000); s.add_argument('--size',type=float,default=None); s.add_argument('--correct',action='store_true'); s.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.command=='pipeline':
        from .pipeline import execute
        execute(a.input,a.case,a.config,a.scale,a.size,a.correct,a.smoke); return
    if a.command=='mesh':
        from .mesh import generate
        generate(a.case,a.size); return
    if a.command=='cfd':
        from .cfd import run
        run(a.case,OperatingPoint(**json.loads(a.config.read_text(encoding='utf-8'))),a.smoke); return
    if a.command=='rotor':
        from .cad import build_rotor
        print(build_rotor(a.blade,a.output,Rotor(**json.loads(a.config.read_text(encoding='utf-8'))),a.blade_to_mm)); return
    data=json.loads(a.input.read_text(encoding='utf-8'))
    if a.command=='validate':
        corrected,edits,errors=validate_blade(data,a.correct)
        print(json.dumps({'corrected':corrected,'changes':edits,'errors':errors},ensure_ascii=False,indent=2))
        if errors: raise SystemExit(2)
    else:
        from .cad import build_blade
        print(build_blade(data,a.output,a.scale,a.correct))

if __name__=='__main__': main()
