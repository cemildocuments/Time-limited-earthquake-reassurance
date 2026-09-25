"""Holding an issued earthquake probability statement without updating its marks."""
import json,time,argparse
from pathlib import Path
import numpy as np
from simulations import generate,prepare,evaluate,wilson
from certificates import count_boundary

def run(root):
 root=Path(root);cfg=json.loads((root/'config.json').read_text());pr=prepare(cfg);times,starts,ages,valid=pr[:4];out=[];start=time.perf_counter()
 for case in ['ramp','feedback','abrupt']:
  rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],cfg['cases'].index(case),7001]));sums={}
  for offset in range(0,cfg['replications'],cfg['batch_size']):
   batch=min(cfg['batch_size'],cfg['replications']-offset);y,mag,true=generate(case,rng,batch,cfg)
   cs=np.c_[np.zeros(batch,dtype=np.int32),np.cumsum(y,axis=1,dtype=np.int32)];cnt=cs[:,times,None]-cs[:,None,starts]
   orig=(cnt<=pr[4]['cs_d2e-06'][None,:,:]).any(2)
   for lag in [0,128,512,1024,2048,4096]:
    shift=lag//64;end=len(times)-shift;badtrue=true[:,shift:]>.1+1e-12
    bd=count_boundary(np.maximum(ages,1),cfg['primary_drift'],lag=lag);bd=np.where(valid,bd,-100000)
    aged=(cnt<=bd[None,:,:]).any(2)
    for method,yes in [('cached',orig[:,:end]),('age_adjusted',aged[:,:end])]:
     key=(lag,method);vals=np.c_[(yes&badtrue).any(1),yes.mean(1)];sums.setdefault(key,[]).append(vals)
  for (lag,method),blocks in sums.items():
   v=np.concatenate(blocks);k=int(v[:,0].sum());out.append(dict(case=case,lag=lag,method=method,false_trajectories=k,replications=len(v),false_probability=k/len(v),false_ci=wilson(k,len(v)),certificate_fraction=float(v[:,1].mean())))
 (root/'results/stale_summary.json').write_text(json.dumps(out,indent=2));(root/'results/stale_runtime.json').write_text(json.dumps({'seconds':time.perf_counter()-start},indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();run(a.root)
