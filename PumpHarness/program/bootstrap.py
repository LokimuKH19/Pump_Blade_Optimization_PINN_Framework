"""Restore the release checkpoint for users of the source distribution."""
from pathlib import Path
import hashlib, shutil, tempfile, urllib.request, zipfile
ROOT=Path(__file__).resolve().parent
NAME='PumpHarness-v1.0.0-Windows.zip'
URL='https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/download/pump-harness-v1.0.0/'+NAME
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ensure_model():
    target=ROOT/'sample/best/best_checkpoint.pt'
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            package=ROOT/NAME
            if not package.exists():
                print('Downloading the official release for the bundled HFB weights...',flush=True)
                package=Path(tmp)/NAME
                with urllib.request.urlopen(URL,timeout=600) as src, package.open('wb') as dst:
                    shutil.copyfileobj(src,dst)
            if digest(package)!='1c2a605107d3f97ef01fa112b26ed3eb65074ba92f42b28c8d9561337d649911':raise ValueError('Release ZIP checksum mismatch')
            staged=Path(tmp)/target.name
            with zipfile.ZipFile(package) as z,z.open('program/sample/best/best_checkpoint.pt') as src,staged.open('wb') as out:
                shutil.copyfileobj(src,out)
            if digest(staged)!='5b2741379551fcb3f1e7220790ccf842d912781d0adbe403776bb031b36ea9d8':raise ValueError('Weight checksum mismatch')
            staged.replace(target)
    if digest(target)!='5b2741379551fcb3f1e7220790ccf842d912781d0adbe403776bb031b36ea9d8':raise ValueError('Bundled HFB checkpoint changed')
if __name__=='__main__':ensure_model()
