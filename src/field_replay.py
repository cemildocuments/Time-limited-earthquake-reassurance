"""Retrospective catalogue replay; original implementation of magnitude models."""
import json,argparse,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
from certificates import trace,cp_upper
KAPPA=1.5*np.log(10.)
def survival(x,beta,c):return np.exp(-beta*x-c*np.expm1(KAPPA*x))
def fit_models(x,offsets,step=.1):
 bins=np.floor(np.maximum(x,0)/step+1e-8).astype(int)
 vals,counts=np.unique(bins,return_counts=True);lo=vals*step;hi=lo+step
 bg=np.log1p(1/max(bins.mean(),1e-8))/step
 def nll(z):
  beta,c=np.exp(z);slo=-beta*lo-c*np.expm1(KAPPA*lo)
  diff=-beta*step-c*(np.expm1(KAPPA*hi)-np.expm1(KAPPA*lo))
  return -np.dot(counts,slo+np.log(-np.expm1(diff)))
 lg=-np.dot(counts,-bg*lo+np.log(-np.expm1(-bg*step)))
 fits=[minimize(nll,[np.log(np.clip(bg,.1,20)),q],method='L-BFGS-B',bounds=[(-4,4),(-20,4)],options={'ftol':1e-10,'maxiter':200}) for q in [-10,-5,-1]]
 converged=[v for v in fits if v.success and np.isfinite(v.fun)]
 if not converged:raise RuntimeError('No converged tapered likelihood fit.')
 best=min(converged,key=lambda v:v.fun);bt,ct=np.exp(best.x);lt=float(best.fun)
 if lt>=lg:bt,ct,lt=bg,0.,float(lg)
 gr=survival(np.asarray(offsets),bg,0.);tgr=survival(np.asarray(offsets),bt,ct)
 bicg=2*lg+np.log(len(x));bict=2*lt+2*np.log(len(x));wt=1/(1+np.exp(np.clip((bict-bicg)/2,-700,700)))
 return dict(gr=gr,tgr=tgr,bic=wt*tgr+(1-wt)*gr,bg=bg/np.log(10),bt=bt/np.log(10),corner=-np.log10(max(ct,1e-30))/1.5,weight=wt,optimizer_success=bool(best.success))
def one(task):
 root,meta,cfg=task;root=Path(root)
 m=np.loadtxt(root/meta['file'],delimiter=',',skiprows=1)[:,1];mc=meta['Mc'];m=m[m>=mc-1e-10]
 stride=cfg.get('field_checkpoint_stride',64)
 times=np.arange(256,len(m)-cfg['horizon']+1,stride,dtype=int);offsets=cfg['field_offsets'];res={};summary=[]
 models={k:[] for k in ['gr','tgr','bic','bg','bt','corner','weight','optimizer_success']}
 for t in times:
  fit=fit_models(m[max(0,t-512):t]-mc,offsets)
  for k in models:models[k].append(fit[k])
 res.update({f'model_{k}':np.asarray(v) for k,v in models.items()});res.update(magnitude=m,time=times)
 for j,a in enumerate(offsets):
  y=(m>=mc+a-1e-10).astype(int);cs=np.r_[0,np.cumsum(y)];observed=(cs[times+cfg['horizon']]-cs[times])>0
  res[f'observed_a{a:g}']=observed
  for d in cfg['field_drifts']:
   tr=trace(y,d,alpha=cfg['alpha']/len(offsets),horizon=cfg['horizon'],tolerance=cfg['risk_tolerance'],checkpoint_stride=stride);keep=tr['time']<=len(m)-cfg['horizon']
   for k,v in tr.items():res[f'a{a:g}_d{d:g}_{k}']=v[keep]
   yes=tr['certificate'][keep]
   summary.append(dict(catalogue=meta['id'],offset=a,delta=d,n=len(m),Mc=mc,target=mc+a,checkpoints=len(times),certificates=int(yes.sum()),certified_observed_exceedances=int((yes&observed).sum()),certificate_fraction=float(yes.mean()) if len(yes) else 0.,max_expiry=int(tr['expiry'][keep].max()) if len(yes) else 0,median_expiry=float(np.median(tr['expiry'][keep])) if len(yes) else 0.))
  yg=(m>=mc+a-cfg['field_magnitude_guard']-1e-10).astype(int)
  g=trace(yg,cfg['primary_drift'],alpha=cfg['alpha']/len(offsets),horizon=cfg['horizon'],tolerance=cfg['risk_tolerance'],checkpoint_stride=stride);keep=g['time']<=len(m)-cfg['horizon']
  res[f'a{a:g}_guard_risk']=g['risk'][keep];res[f'a{a:g}_guard_expiry']=g['expiry'][keep]
  w=np.minimum(times,512);k=cs[times]-cs[times-w]
  res[f'a{a:g}_plugin_risk']=1-(1-k/w)**cfg['horizon'];res[f'a{a:g}_cp_risk']=1-(1-cp_upper(k,w))**cfg['horizon']
 np.savez_compressed(root/'results'/f'{cfg.get("field_output_prefix","field")}_{meta["id"]}.npz',**res)
 return summary
def run(root,workers=8):
 root=Path(root).resolve();cfg=json.load(open(root/'config.json'));meta=json.load(open(root/'data/catalogue_metadata.json'));start=time.perf_counter();rows=[]
 with ProcessPoolExecutor(max_workers=workers) as pool:
  for s in pool.map(one,[(str(root),m,cfg) for m in meta]):rows.extend(s);print(s[0]['catalogue'],'completed',flush=True)
 (root/'results/field_summary.json').write_text(json.dumps(rows,indent=2));(root/'results/field_runtime.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'workers':workers},indent=2));return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--workers',type=int,default=8);a=p.parse_args();run(a.root,a.workers)
