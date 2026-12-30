from pathlib import Path
import sys, hashlib
from bootstrap import ensure_model
ensure_model()
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'SurrogateModels/PumpStudio'))
from common import *
import engineering, train_evaluate, cad_preview, physics
from FluentWallTorque import self_test
self_test()
assert engineering.grid_audit()['cells']==475163
_,rows,_=train_evaluate.load_manifest(CAMP/'manifest.json')
assert len(rows)==25
train_evaluate.interpolation_audit(rows)
for tag in ['blade','flow']:
 f=SAMPLE/tag
 assert sha(f/'fields.npy')==read(f/'database.json')['fields_sha']
cad_preview.compute(physics.base(1))
import torch, pyvista, reportlab, gmsh, psutil
w=Path(next(iter(champions().values()))['path'])
assert sha(w)=='5b2741379551fcb3f1e7220790ccf842d912781d0adbe403776bb031b36ea9d8'
model=torch.load(w,map_location='cpu',weights_only=True)
assert len(model['train_case_summaries'])==16 and not model['test_case_summaries']
print('OK: TR17 mesh, 25 geometries, two datasets, CAD preview, wall torque and HFB weights')
