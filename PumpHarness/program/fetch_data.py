"""Download, verify and atomically install the public dataset."""
from pathlib import Path
import argparse, hashlib, json, shutil, tempfile, urllib.request, zipfile
ROOT=Path(__file__).resolve().parent
URL='https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/download/pump-harness-v1.0.0/'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text('utf-8-sig'))
def verify(dst,r):
    op=load(dst/'operating_conditions.json')
    wall=dst/'wall_torque_verification.json'
    if not (sha(dst/'flow_field.csv')==r['csv_sha256']==op['csv_sha256'] and
            sha(dst/'wall_faces.npz')==r['wall_sha256']==op['wall_faces_sha256'] and
            sha(wall)==op['wall_torque_verification_sha256'] and load(wall)['native_comparison']['passed']
            and op['training_eligible'] and op['engineering_accepted']
            and all(sha(dst/k)==v for k,v in r['metadata'].items())):
        raise ValueError('Invalid data or binding: '+r['id'])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true',help='include five held-out cases')
    p.add_argument('--from-dir',type=Path,help='offline ZIP directory')
    p.add_argument('--case',help='one case, e.g. TR01')
    a=p.parse_args()
    target=ROOT/'work/fields'
    target.mkdir(exist_ok=True,parents=True)
    rows=[r for r in load(ROOT/'data_manifest.json') if (a.all or r['split']!='test') and (not a.case or r['id']==a.case)]
    if not rows:p.error('Unknown case or held-out case without --all')
    for r in rows:
        dst=target/r['id']
        if dst.exists():
            verify(dst,r)
            print('verified',dst.name)
            continue
        with tempfile.TemporaryDirectory(dir=target) as temp:
            stage=Path(temp)
            archive=(a.from_dir or stage)/r['asset']
            if not a.from_dir:
                print('downloading',archive.name,flush=True)
                with urllib.request.urlopen(URL+archive.name,timeout=180) as src,archive.open('wb') as stream:
                    shutil.copyfileobj(src,stream)
            if sha(archive)!=r['sha256']:raise ValueError('ZIP checksum failed: '+archive.name)
            with zipfile.ZipFile(archive) as z:
                for name in [*r['metadata'],'flow_field.csv','wall_faces.npz']:
                    z.extract(dst.name+'/'+name,stage)
            verify(stage/dst.name,r)
            (stage/dst.name).rename(dst)
            print('installed',dst.name,flush=True)
if __name__=='__main__':main()
