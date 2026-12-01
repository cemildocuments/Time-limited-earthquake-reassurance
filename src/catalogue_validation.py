"""Chronological outcome scoring and prefix-only magnitude-drift diagnostics."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.stats import beta
from certificates import trace,risk
from field_replay import fit_models,one
from concurrent.futures import ProcessPoolExecutor

def gr_block(x,alpha=.05):
 n=len(x);bins=np.floor(np.maximum(x,0)/.1+1e-8).astype(int);s=int(bins.sum())
 q=s/(s+n);ql=float(beta.ppf(alpha/2,s,n)) if s else 0.;qu=float(beta.ppf(1-alpha/2,s+1,n))
 return dict(n=n,sum_bins=s,q=q,q_low=ql,q_high=qu,b=-np.log10(max(q,1e-300))/.1,b_low=-np.log10(qu)/.1,b_high=-np.log10(max(ql,1e-300))/.1)

def metrics(pred,outcome):
 p=np.clip(pred,1e-12,1-1e-12);z=outcome.astype(float)
 return dict(n=len(z),observed=int(z.sum()),predicted=float(pred.sum()),brier=float(((pred-z)**2).mean()),log_loss=float(-(z*np.log(p)+(1-z)*np.log1p(-p)).mean()),clipped=int(((pred<1e-12)|(pred>1-1e-12)).sum()))

def site(name):
 if name.startswith('FORGE'):return 'Utah FORGE'
 if name.startswith('PNR'):return 'Preston New Road'
 if name.startswith('SSFS'):return 'Soultz'
 if name.startswith('St1'):return 'Helsinki'
 return name

def bootstrap_difference(items,offset,block,seed=20261130,nboot=2000):
 rng=np.random.default_rng(np.random.SeedSequence([seed,round(offset*10),block,9301]));values=[]
 # Equal-site mean; within each site use circular blocks of consecutive checkpoints.
 for item in items:
  z=item[f'observed_a{offset:g}'].astype(float);p=item['point_bic'][:,int(offset*2-2)];q=item['point_prefix_gr'][:,int(offset*2-2)]
  diff=(p-z)**2-(q-z)**2;n=len(z)
  starts=rng.integers(0,n,size=(nboot,int(np.ceil(n/block))));ind=(starts[:,:,None]+np.arange(block))%n;ind=ind.reshape(nboot,-1)[:,:n]
  values.append(diff[ind].mean(1))
 avg=np.mean(values,axis=0)
 return dict(offset=offset,block_length=block,replications=nboot,mean_difference=float(np.mean([np.mean((v['point_bic'][:,int(offset*2-2)]-v[f'observed_a{offset:g}'])**2-(v['point_prefix_gr'][:,int(offset*2-2)]-v[f'observed_a{offset:g}'])**2) for v in items])),percentile_interval=np.quantile(avg,[.025,.975]).tolist(),interpretation='Descriptive within-site block-bootstrap interval, conditional on these six selected sites.')

def run(root,workers=8):
 root=Path(root);cfg=json.loads((root/'config.json').read_text());rev=json.loads((root/'revision_config.json').read_text())['catalogue_analysis'];meta=json.loads((root/'data/catalogue_metadata.json').read_text());start=time.perf_counter()
 dense_cfg=dict(cfg,field_checkpoint_stride=10,field_output_prefix='dense_field')
 with ProcessPoolExecutor(max_workers=workers) as pool:
  dense=list(pool.map(one,[(str(root.resolve()),m,dense_cfg) for m in meta]))
 (root/'results/dense_field_summary.json').write_text(json.dumps([r for v in dense for r in v],indent=2))
 selected={}
 for m in meta:
  name=site(m['id'])
  if name not in selected or m['n_selected']>selected[name]['n_selected']:selected[name]=m
 primary={v['id'] for v in selected.values()};scores=[];decisions=[];blocks=[];diagnostics=[];saved=[]
 for m in meta:
  key=m['id'];raw=np.load(root/'results'/f'dense_field_{key}.npz');arr={k:raw[k] for k in raw.files};mag=arr['magnitude'];times=arr['time'];mc=m['Mc'];offsets=cfg['field_offsets'];n=len(mag)
  baseline=fit_models(mag[:256]-mc,offsets)['gr'];point={name:1-(1-arr[f'model_{name}'])**10 for name in ['gr','tgr','bic']};point['empirical']=np.c_[*[arr[f'a{a:g}_plugin_risk'] for a in offsets]];point['prefix_gr']=np.broadcast_to(1-(1-baseline)**10,point['gr'].shape).copy()
  extra={f'point_{name}':p for name,p in point.items()};extra['time']=times;extra['catalogue']=np.array(key)
  for j,a in enumerate(offsets):
   z=arr[f'observed_a{a:g}'];extra[f'observed_a{a:g}']=z
   for name,p in point.items():scores.append(dict(catalogue=key,site=site(key),primary=key in primary,offset=a,method=name,**metrics(p[:,j],z)))
   rules={**{name:p[:,j]<=.1 for name,p in point.items()},'drift_bound':arr[f'a{a:g}_d2e-06_certificate'],'stationary_bound':arr[f'a{a:g}_d0_certificate'],'magnitude_guard':arr[f'a{a:g}_guard_risk']<=.1}
   for name,yes in rules.items():
    count=int(yes.sum());k=int(z[yes].sum());decisions.append(dict(catalogue=key,site=site(key),primary=key in primary,offset=a,method=name,checkpoints=len(z),issued=count,observed_after_issue=k,event_fraction_after_issue=k/count if count else None,observed_after_abstention=int(z[~yes].sum()),abstained=int((~yes).sum())))
  block_size=rev['block_size'];sequence=[]
  for st in range(0,n-block_size+1,block_size):
   fit=gr_block(mag[st:st+block_size]-mc);fit.update(catalogue=key,start=st,end=st+block_size,primary=key in primary)
   blocks.append(fit);sequence.append(fit)
  prefix=rev['prefix_length']
  if n>=prefix+rev['holdout_minimum']:
   nb=prefix//block_size;initial=[gr_block(mag[k*block_size:(k+1)*block_size]-mc,alpha=.05/nb) for k in range(nb)]
   keep=times>=prefix
   for j,a in enumerate(offsets):
    pp=np.array([b['q']**(a/.1) for b in initial]);low=np.array([b['q_low']**(a/.1) for b in initial]);up=np.array([b['q_high']**(a/.1) for b in initial])
    candidate=float(max(0,np.diff(pp).max())/block_size);expanded=float(max(0,(up[1:]-low[:-1]).max())/block_size)
    for name,d in [('point_diagnostic',candidate),('uncertainty_expanded',expanded),('fixed_primary',cfg['primary_drift'])]:
     tr=trace((mag>=mc+a-1e-10).astype(int),delta=d,alpha=.05/3,checkpoint_stride=10);mask=(tr['time']>=prefix)&(tr['time']<=n-10);yes=tr['certificate'][mask];z=arr[f'observed_a{a:g}'][keep]
     # Later non-overlapping-block point changes diagnose extrapolation only.
     later=np.array([b['q']**(a/.1) for b in sequence]);rates=np.maximum(0,np.diff(later))/block_size;future_rates=rates[nb-1:]
     diagnostics.append(dict(catalogue=key,primary=key in primary,offset=a,rule=name,delta=d,heldout_checkpoints=int(keep.sum()),issued=int(yes.sum()),observed_after_issue=int(z[yes].sum()),future_block_increases=len(future_rates),future_point_rates_above_diagnostic=int((future_rates>d).sum()),maximum_future_point_rate=float(future_rates.max()) if len(future_rates) else None,prefix_b_min=float(min(v['b'] for v in initial)),prefix_b_max=float(max(v['b'] for v in initial))))
     extra[f'prefix_a{a:g}_{name}_time']=tr['time'][mask];extra[f'prefix_a{a:g}_{name}_risk']=tr['risk'][mask]
  np.savez_compressed(root/'results'/f'validation_{key}.npz',**extra)
  if key in primary:saved.append(extra)
 summary=[]
 for a in offsets:
  for name in point:
   rr=[r for r in scores if r['primary'] and r['offset']==a and r['method']==name]
   summary.append(dict(offset=a,method=name,sites=len(rr),checkpoints=sum(v['n'] for v in rr),observed=sum(v['observed'] for v in rr),predicted=sum(v['predicted'] for v in rr),brier_equal_site=float(np.mean([v['brier'] for v in rr])),log_loss_equal_site=float(np.mean([v['log_loss'] for v in rr])),clipped=sum(v['clipped'] for v in rr)))
 uncertainty=[bootstrap_difference(saved,a,b) for a in offsets for b in [4,8]]
 for name,data in [('validation_scores',scores),('validation_decisions',decisions),('bvalue_blocks',blocks),('prefix_diagnostics',diagnostics),('validation_primary',summary),('validation_bootstrap',uncertainty)]:
  (root/'results'/f'{name}.json').write_text(json.dumps(data,indent=2))
 (root/'results/validation_selection.json').write_text(json.dumps({k:v['id'] for k,v in selected.items()},indent=2));(root/'results/validation_runtime.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,workers=workers),indent=2));print('Catalogue validation complete',len(primary),'primary sites;',len(diagnostics),'prefix comparisons.',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--workers',type=int,default=8);a=p.parse_args();run(a.root,a.workers)
