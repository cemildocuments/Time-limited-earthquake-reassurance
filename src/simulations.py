"""Seeded Monte Carlo and exact integer CPU/Metal certificate evaluation."""
import argparse,json,time,platform,sys
from pathlib import Path
import numpy as np
from scipy.stats import binom
from numba import njit
from certificates import design,count_boundary,critical_q

@njit
def feedback_draw(u,base,delta,onset):
    nr,n=u.shape;mag=np.empty_like(u);prob=np.empty_like(u)
    for r in range(nr):
        p=base
        for i in range(n):
            prob[r,i]=p;mag[r,i]=np.log(u[r,i])*1.5/np.log(p)
            if i>=onset:p=min(.04,p+delta*(1.+(u[r,i]<=p))/2.)
    return mag,prob

def generate(case,rng,batch,cfg):
    n=cfg['events'];h=cfg['horizon'];ii=np.arange(n+h);d=cfg['primary_drift']
    p=np.full(n+h,.0002)
    if case=='safe':p[:]=.001
    elif case=='boundary':p[:]=.0106
    elif case=='unsafe':p[:]=.015
    elif case in ['ramp','taper_ramp','missed_tail','magnitude_bias','magnitude_guard']:
        p=.0002+np.maximum(ii-8192,0)*d
    elif case=='recovery':p=np.where(ii<4096,.02,.001)
    elif case=='sawtooth':p=.0002+(ii%8192)*d
    elif case=='abrupt':p=np.where(ii<8192,.0002,.04)
    u=rng.random((batch,n+h))
    if case=='feedback':
        mag,pp=feedback_draw(u,.0002,d,4096)
        # Conditional next-horizon risk follows the no-exceedance path.
        tr=np.zeros((batch,n+1))
        times=design(n)[0]
        pr=pp[:,times]
        increments=np.maximum(times[:,None]+np.arange(h)-4096,0)-np.maximum(times[:,None]-4096,0)
        tr_at=1-np.prod(1-np.minimum(.04,pr[...,None]+d/2*increments),axis=-1)
        true=tr_at
    else:
        mag=np.log(u)*1.5/np.log(p)[None,:]
        if case=='taper_ramp':
            b=1.1;c=(-np.log(p)-b*np.log(10)*1.5)/np.expm1(1.5*np.log(10)*1.5)
            g=-np.log(u)/(b*np.log(10))
            e=np.log1p(-np.log(rng.random(u.shape))/c[None,:])/(1.5*np.log(10))
            mag=np.minimum(g,e)
        times=design(n)[0]
        true=np.broadcast_to(1-np.prod(1-p[times[:,None]+np.arange(h)],axis=1),(batch,len(times)))
    observed=mag[:,:n].copy()
    if case=='missed_tail':
        kill=(observed>=1.5)&(rng.random(observed.shape)<.75)
        # Event ledger remains fixed; target marks are misclassified.
        observed[kill]=0.
    if case in ['magnitude_bias','magnitude_guard']:observed-=.2
    target=1.3 if case=='magnitude_guard' else 1.5
    y=(observed>=target).astype(np.int32)
    return y,np.maximum(observed,0.),np.asarray(true)

def prepare(cfg):
    n=cfg['events'];h=cfg['horizon'];r=cfg['risk_tolerance'];alpha=cfg['alpha']
    times,starts,ages,valid=design(n);a=np.maximum(ages,1);k=len(starts)
    pstar=critical_q(0,h,r)
    def cp_boundary(error):
        # Largest integer k for which the one-sided exact upper limit <= pstar.
        v=binom.ppf(error,a,pstar).astype(int)
        return np.where(binom.cdf(v,a,pstar)<=error,v,v-1)
    mats={}
    mats['pointwise_scan']=cp_boundary(alpha)
    mats['bonferroni_scan']=cp_boundary(alpha/valid.sum())
    for d in cfg['drift_sensitivity']:
        mats[f'cs_d{d:g}']=count_boundary(a,d,h,r,alpha,k)
    for al in cfg['alpha_sensitivity']:
        mats[f'cs_alpha{al:g}']=count_boundary(a,cfg['primary_drift'],h,r,al,k)
    mats={key:np.where(valid,value,-100000).astype(np.int32) for key,value in mats.items()}
    roll=np.minimum(times,cfg['rolling_window']);before=times-roll
    kb=binom.ppf(alpha,roll,pstar).astype(int)
    kb=np.where(binom.cdf(kb,roll,pstar)<=alpha,kb,kb-1)
    return times,starts,ages,valid,mats,before,roll,kb,pstar

def evaluate(y,mag,cfg,prepared,backend='cpu'):
    times,starts,ages,valid,mats,before,roll,kb,pstar=prepared
    cs=np.c_[np.zeros(len(y),dtype=np.int32),np.cumsum(y,axis=1,dtype=np.int32)]
    if backend=='mps':
        import torch
        tcs=torch.as_tensor(cs,device='mps',dtype=torch.int32)
        cnt=tcs[:,torch.as_tensor(times,device='mps')][:,:,None]-tcs[:,torch.as_tensor(starts,device='mps')][:,None,:]
        decision={k:(cnt<=torch.as_tensor(v,device='mps')[None,:,:]).any(dim=2).cpu().numpy() for k,v in mats.items()}
    else:
        cnt=cs[:,times,None]-cs[:,None,starts]
        decision={k:np.any(cnt<=v[None,:,:],axis=2) for k,v in mats.items()}
    rc=cs[:,times]-cs[:,before]
    decision['plugin']=rc/roll<=pstar
    decision['pointwise_rolling']=rc<=kb
    sm=np.c_[np.zeros(len(y)),np.cumsum(mag,axis=1)]
    mn=(sm[:,times]-sm[:,before])/roll
    with np.errstate(divide='ignore'):gp=np.exp(-1.5/mn)
    decision['GR_plugin']=gp<=pstar
    return decision

def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    cen=(p+z*z/2/n)/den;half=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/den
    return [max(0.,cen-half),min(1.,cen+half)]

def run(cfg,out,backend='cpu',cases=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pr=prepare(cfg)
    allrows=[];start=time.perf_counter()
    for case_index,case in enumerate(cfg['cases']):
        if cases and case not in cases:continue
        rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],case_index,7001]));stats={};traces={};tt=time.perf_counter()
        for offset in range(0,cfg['replications'],cfg['batch_size']):
            b=min(cfg['batch_size'],cfg['replications']-offset)
            y,mag,true=generate(case,rng,b,cfg);dec=evaluate(y,mag,cfg,pr,backend)
            unsafe=true>cfg['risk_tolerance']+1e-12
            for method,yes in dec.items():
                bad=yes&unsafe;safe=~unsafe
                vals=np.c_[bad.any(1),yes.mean(1),bad.mean(1),
                           (yes&safe).sum(1)/np.maximum(safe.sum(1),1)]
                stats.setdefault(method,[]).append(vals)
            if offset==0:
                traces={'y':y[0],'magnitude':mag[0],'true_risk':true[0],'time':pr[0]}
                traces.update({f'decision_{k}':v[0] for k,v in dec.items()})
        packed={}
        for method,blocks in stats.items():
            vals=np.concatenate(blocks);packed[method]=vals;k=int(vals[:,0].sum());nn=len(vals)
            row=dict(case=case,method=method,replications=nn,false_trajectories=k,
                     false_probability=k/nn,false_ci=wilson(k,nn),certificate_fraction=float(vals[:,1].mean()),
                     false_fraction=float(vals[:,2].mean()),safe_certificate_fraction=float(vals[:,3].mean()),
                     certificate_se=float(vals[:,1].std(ddof=1)/np.sqrt(nn)))
            allrows.append(row)
        np.savez_compressed(out/f'paths_{case}.npz',**packed)
        np.savez_compressed(out/f'trace_{case}.npz',**traces)
        (out/'simulation_summary.json').write_text(json.dumps(allrows,indent=2))
        print(case,'seconds',round(time.perf_counter()-tt,2),[(x['method'],x['false_trajectories'],round(x['certificate_fraction'],3)) for x in allrows if x['case']==case and x['method'] in ['plugin','GR_plugin','pointwise_rolling','cs_d0','cs_d2e-06']],flush=True)
    (out/'simulation_runtime.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,backend=backend,python=sys.version,numpy=np.__version__,platform=platform.platform()),indent=2))
    return allrows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='config.json');p.add_argument('--out',default='results');p.add_argument('--backend',default='cpu',choices=['cpu','mps']);p.add_argument('--reps',type=int);p.add_argument('--cases',nargs='+');a=p.parse_args()
    cfg=json.load(open(a.config))
    if a.reps:cfg['replications']=a.reps
    run(cfg,a.out,a.backend,a.cases)
