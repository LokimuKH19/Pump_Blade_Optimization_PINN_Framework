import shutil
def ensure_space(root,required_f_bytes=0):
 free=shutil.disk_usage(root).free
 return dict(ready=free>=required_f_bytes+5*2**30,checks={'available':free,'required':required_f_bytes})
