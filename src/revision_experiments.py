"""Additional, fixed-design earthquake forecast evaluations for version 2."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
 os.environ.setdefault(key,'1')
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import beta
from certificates import design,upper_mean,risk,count_boundary
from simulations import generate,wilson
METHODS=['GR_plugin','plugin','pointwise_rolling','pointwise_scan','bonferroni_scan','cs_d0','cs_d2e-06']

def prepare_scores(cfg):
 times,starts,ages,valid=design(cfg['events']);w=np.arange(256,8193,64);k=np.arange(513)
 kk=np.minimum(k[None,:],w[:,None]);nn=w[:,None]
 cp=np.where(kk>=nn,1.,beta.ppf(1-cfg['alpha'],kk+1,np.maximum(nn-kk,1)))
 bon=np.where(kk>=nn,1.,beta.ppf(1-cfg['alpha']/valid.sum(),kk+1,np.maximum(nn-kk,1)))
 upper=upper_mean(kk,nn)
 roll=np.minimum(times,512);kr=np.minimum(k[None,:],roll[:,None]);nr=roll[:,None]
 rc=np.where(kr>=nr,1.,beta.ppf(.95,kr+1,np.maximum(nr-kr,1)))
 return dict(times=times,starts=starts,ages=ages,valid=valid,age_index=np.clip((ages-256)//64,0,len(w)-1),cp=cp,bon=bon,upper=upper,rolling_cp=rc,rolling=roll)

def scores(y,mag,cfg,pr):
 times,starts,ages,valid=[pr[k] for k in ['times','starts','ages','valid']]
 cs=np.c_[np.zeros(len(y),dtype=np.int32),np.cumsum(y,axis=1,dtype=np.int32)]
 count=cs[:,times,None]-cs[:,None,starts]
 assert count[:,valid].max()<=512,'Expand the exact count lookup.'
 ind=np.clip(count,0,512);ai=pr['age_index'][None,:,:]
 ru=pr['upper'][ai,ind]
 q0=np.where(valid,ru,np.inf).min(2)
 qd=np.where(valid,ru+cfg['primary_drift']*(ages-1)/2,np.inf).min(2)
 pc=np.where(valid,pr['cp'][ai,ind],np.inf).min(2)
 pb=np.where(valid,pr['bon'][ai,ind],np.inf).min(2)
 w=pr['rolling'];cnt=cs[:,times]-cs[:,times-w]
 mr=np.c_[np.zeros(len(y)),np.cumsum(mag,axis=1)];mean=(mr[:,times]-mr[:,times-w])/w
 with np.errstate(divide='ignore'):gp=np.exp(-1.5/mean)
 cp=pr['rolling_cp'][np.arange(len(times))[None,:],cnt]
 return np.stack([risk(gp,0,10),risk(cnt/w,0,10),risk(cp,0,10),risk(pc,0,10),risk(pb,0,10),risk(q0,0,10),risk(qd,cfg['primary_drift'],10)],axis=-1)

def operating_one(task):
 root,case,phase,cutoffs,pr=task;root=Path(root);cfg=json.loads((root/'config.json').read_text());rev=json.loads((root/'revision_config.json').read_text())['simulation_operating_curves']
 reps=rev['calibration_per_scenario'] if phase=='calibration' else rev['test_per_scenario'];ci=cfg['cases'].index(case)
 rng=np.random.default_rng(np.random.SeedSequence([rev['seed'],ci,9101 if phase=='calibration' else 9102]))
 grid=np.unique(np.r_[0,np.geomspace(1e-4,.3,61),.1,1]);mins=[];nom=[];cal=[];safe_n=[];curve_sum=np.zeros((len(grid),7));curve_ss=np.zeros_like(curve_sum)
 for start in range(0,reps,rev['batch_size']):
  b=min(rev['batch_size'],reps-start);y,mag,true=generate(case,rng,b,cfg);v=scores(y,mag,cfg,pr)
  unsafe=true>.1+1e-12;safe=~unsafe;ns=safe.sum(1);safe_n.append(ns)
  mins.append(np.where(unsafe[:,:,None],v,np.inf).min(1))
  for cutoff,store in [(.1,nom),(np.asarray(cutoffs) if cutoffs is not None else .1,cal)]:
   yes=v<=cutoff;bad=yes&unsafe[:,:,None]
   store.append(np.stack([bad.any(1),yes.mean(1),(yes&safe[:,:,None]).sum(1)/np.maximum(ns[:,None],1),bad.mean(1)],axis=-1))
  if phase=='test':
   for j,c in enumerate(grid):
    u=((v<=c)&safe[:,:,None]).sum(1)/np.maximum(ns[:,None],1);curve_sum[j]+=u.sum(0);curve_ss[j]+=(u*u).sum(0)
 minimum=np.concatenate(mins);nominal=np.concatenate(nom);calibrated=np.concatenate(cal);ns=np.concatenate(safe_n)
 dest=root/'results';np.savez_compressed(dest/f'operating_{phase}_{case}.npz',minimum_unsafe_score=minimum,nominal=nominal,calibrated=calibrated,safe_checkpoints=ns)
 rows=[];curves=[]
 if phase=='test':
  for label,values in [('nominal',nominal),('risk_matched',calibrated)]:
   for j,m in enumerate(METHODS):
    z=values[:,j];k=int(z[:,0].sum());u=float(z[:,2].mean()) if ns.any() else None
    rows.append(dict(case=case,method=m,rule=label,threshold=.1 if label=='nominal' else float(cutoffs[j]),replications=reps,false_trajectories=k,false_probability=k/reps,false_ci=wilson(k,reps),certificate_fraction=float(z[:,1].mean()),safe_certificate_fraction=u,safe_certificate_se=float(z[:,2].std(ddof=1)/np.sqrt(reps)) if ns.any() else None))
  for k,c in enumerate(grid):
   for j,m in enumerate(METHODS):
    nbad=int((minimum[:,j]<=c).sum());curves.append(dict(case=case,method=m,threshold=float(c),false_probability=nbad/reps,safe_certificate_fraction=float(curve_sum[k,j]/reps) if ns.any() else None))
 print('Operating',phase,case,'complete',flush=True)
 return dict(case=case,minimum=minimum if phase=='calibration' else None,rows=rows,curves=curves)

def bvalue_one(task):
 root,index,bmin,duration=task;root=Path(root);cfg=json.loads((root/'config.json').read_text());rc=json.loads((root/'revision_config.json').read_text())['b_value_simulations'];reps=rc['replications_per_scenario'];n=cfg['events'];h=cfg['horizon'];a=rc['target_offset'];nu=rc['decrease']/duration
 bb=bmin+rc['decrease']-nu*np.clip(np.arange(n+h)-rc['onset'],0,duration);p=10**(-a*bb);derived=10**(-a*bmin)*(-np.expm1(-a*np.log(10)*nu))
 times,starts,ages,valid=design(n);real=1-np.prod(1-p[times[:,None]+np.arange(h)],axis=1);badtrue=real>.1+1e-12
 boundaries={name:np.where(valid,count_boundary(np.maximum(ages,1),d),-100000) for name,d in [('fixed',2e-6),('gr_derived',derived),('stationary',0.)]}
 rng=np.random.default_rng(np.random.SeedSequence([rc['seed'],index,9201]));stats={k:[] for k in boundaries};trace_data={}
 for start in range(0,reps,100):
  nr=min(100,reps-start);u=rng.random((nr,n+h));mag=-np.log(u)/(bb[None,:]*np.log(10));y=(mag[:,:n]>=a).astype(np.int32)
  cs=np.c_[np.zeros(nr,dtype=np.int32),np.cumsum(y,axis=1,dtype=np.int32)];counts=cs[:,times,None]-cs[:,None,starts]
  for name,bd in boundaries.items():
   yes=(counts<=bd[None,:,:]).any(2);wrong=yes&badtrue
   stats[name].append(np.c_[wrong.any(1),yes.mean(1),((yes&~badtrue).sum(1)/max(1,(~badtrue).sum()))])
  if start==0:trace_data=dict(b=bb,p=p,y=y[0],magnitude=mag[0,:n],time=times,true_risk=real)
 packed={name:np.concatenate(blocks) for name,blocks in stats.items()};np.savez_compressed(root/'results'/f'bvalue_{index}.npz',**packed,**trace_data)
 rows=[]
 for name,z in packed.items():
  k=int(z[:,0].sum());rows.append(dict(case=index,b_min=bmin,duration=duration,nu=nu,derived_delta=derived,method=name,replications=reps,false_trajectories=k,false_probability=k/reps,false_ci=wilson(k,reps),certificate_fraction=float(z[:,1].mean()),safe_certificate_fraction=float(z[:,2].mean()) if (~badtrue).any() else None,maximum_actual_increase=float(np.diff(p).max())))
 print('b-value',index,'complete',flush=True);return rows

def run(root,workers=8):
 root=Path(root).resolve();cfg=json.loads((root/'config.json').read_text());rc=json.loads((root/'revision_config.json').read_text());(root/'results').mkdir(exist_ok=True);start=time.perf_counter();pr=prepare_scores(cfg)
 with ProcessPoolExecutor(max_workers=workers) as pool:
  calibration=list(pool.map(operating_one,[(str(root),c,'calibration',None,pr) for c in rc['simulation_operating_curves']['scenarios']]))
  n=rc['simulation_operating_curves']['calibration_per_scenario'];rank=int(np.floor((n+1)*.05))
  thresholds=np.full(7,.1)
  for c in calibration:
   kth=np.sort(c['minimum'],axis=0)[rank-1];thresholds=np.minimum(thresholds,np.nextafter(kth,-np.inf))
  calibration_meta=dict(n_per_scenario=n,order_statistic_rank=rank,methods=METHODS,thresholds=thresholds.tolist(),risk_target=.05,quantile_ties='strictly below the selected score')
  (root/'results/operating_calibration.json').write_text(json.dumps(calibration_meta,indent=2))
  tested=list(pool.map(operating_one,[(str(root),c,'test',thresholds,pr) for c in rc['simulation_operating_curves']['scenarios']]))
  tasks=[(str(root),i,b,d) for i,(b,d) in enumerate((b,d) for b in rc['b_value_simulations']['floors'] for d in rc['b_value_simulations']['decline_durations'])]
  brows=list(pool.map(bvalue_one,tasks))
 (root/'results/operating_summary.json').write_text(json.dumps([r for v in tested for r in v['rows']],indent=2))
 (root/'results/operating_curves.json').write_text(json.dumps([r for v in tested for r in v['curves']],indent=2))
 (root/'results/bvalue_summary.json').write_text(json.dumps([r for v in brows for r in v],indent=2))
 (root/'results/revision_simulation_runtime.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,workers=workers),indent=2))
 print('New simulation experiments complete in',round(time.perf_counter()-start,2),'seconds',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--workers',type=int,default=8);a=p.parse_args();run(a.root,a.workers)
