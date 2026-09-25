"""Best-case evidence requirements and certificate expiry sensitivity."""
import json,argparse
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from certificates import upper_mean,risk,THETA

def run(root):
 root=Path(root);w=np.arange(256,8193,64);alpha=.05;k=64
 u=upper_mean(np.zeros(len(w)),w,alpha,k)
 ds=np.r_[0,np.geomspace(1e-9,1e-4,160)];hs=np.arange(1,101)
 risks=np.empty((len(ds),len(hs)));optimal=np.empty(len(ds))
 for i,d in enumerate(ds):
  q=u+d*(w-1)/2;ind=np.argmin(q);optimal[i]=w[ind]
  for j,h in enumerate(hs):risks[i,j]=risk(q[ind],d,int(h))
 critical={}
 for h in [1,5,10,20,50,100]:
  fun=lambda d:float(np.min(risk(u+d*(w-1)/2,d,h)))-.1
  critical[str(h)]=float(brentq(fun,0,1e-3,xtol=1e-16)) if fun(0)<=0 else 0.
 penalty=float(np.log(k*len(THETA)/alpha));c=penalty/(-np.expm1(-THETA.max()))
 out=dict(penalty=penalty,zero_constant=c,critical_drift=critical,
  zero_minimum_events_stationary={str(h):int(np.ceil(c/(1-(1-.1)**(1/h)))) for h in [1,10,100,1000]},
  optimum_window_primary=float(np.sqrt(2*c/2e-6)))
 np.savez_compressed(root/'results/feasibility.npz',windows=w,delta=ds,horizon=hs,risk=risks,optimal_window=optimal)
 (root/'results/feasibility_summary.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');a=p.parse_args();print(json.dumps(run(a.root),indent=2))
