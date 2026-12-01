"""Time-uniform upper bounds for a changing earthquake exceedance probability.
Original implementation, MIT License. All calculations use float64 on CPU.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta

THETA=np.geomspace(0.04,8.,24)

def risk(q,delta,horizon):
    q=np.asarray(q,dtype=float)
    p=np.minimum(1.,np.maximum(0.,q[...,None]+delta*np.arange(1,horizon+1)))
    with np.errstate(divide='ignore'):
        return -np.expm1(np.log1p(-p).sum(axis=-1))

def critical_q(delta,horizon,tolerance):
    if risk(0.,delta,horizon)>tolerance:return -1.
    return brentq(lambda q:float(risk(q,delta,horizon))-tolerance,0.,1.,xtol=1e-14)

def upper_mean(count,n,alpha=.05,n_starts=64,theta=THETA):
    count,n=np.broadcast_arrays(np.asarray(count,dtype=float),np.asarray(n,dtype=float))
    penalty=np.log(n_starts*len(theta)/alpha)
    out=np.full(count.shape,np.inf)
    for a in theta:
        out=np.minimum(out,(a*count+penalty)/(-np.expm1(-a)*n))
    return np.minimum(1.,out)

def count_boundary(ages,delta,horizon=10,tolerance=.1,alpha=.05,n_starts=64,lag=0):
    ages=np.asarray(ages,dtype=float)
    q=critical_q(delta,horizon,tolerance)
    bound=ages*(q-delta*((ages-1)/2+lag))
    penalty=np.log(n_starts*len(THETA)/alpha)
    c=np.max((bound[...,None]*(-np.expm1(-THETA))-penalty)/THETA,axis=-1)
    # A downward numerical margin preserves conservative integer decisions.
    return np.minimum(ages,np.floor(c-1e-10)).astype(np.int32)

def cp_upper(k,n,alpha=.05):
    k,n=np.broadcast_arrays(k,n)
    return np.where(k==n,1.,beta.ppf(1-alpha,k+1,np.maximum(n-k,1)))

def design(n=16384,stride=64,start_stride=256,min_age=256,max_age=8192):
    times=np.arange(min_age,n+1,stride,dtype=int)
    starts=np.arange(0,n,start_stride,dtype=int)
    ages=times[:,None]-starts[None,:]
    valid=(ages>=min_age)&(ages<=max_age)
    return times,starts,ages,valid

def trace(y,delta=1e-6,alpha=.05,n_budget=16384,horizon=10,tolerance=.1,checkpoint_stride=64):
    """Chronological replay. Starts and error budgets are fixed before outcomes."""
    y=np.asarray(y,dtype=int)
    times,starts,ages,valid=design(n_budget,stride=checkpoint_stride)
    times=times[times<=len(y)];ages=ages[:len(times)];valid=valid[:len(times)]
    cs=np.r_[0,np.cumsum(y)]
    counts=cs[times[:,None]]-cs[np.minimum(starts,len(y))[None,:]]
    u=upper_mean(counts,np.maximum(ages,1),alpha,len(starts))
    q=np.where(valid,u+delta*(ages-1)/2,np.inf)
    selected=np.argmin(q,axis=1)
    best=q[np.arange(len(times)),selected]
    rr=risk(np.minimum(best,1.),delta,horizon)
    expiry=np.zeros(len(times),dtype=int)
    for h in range(1,201):expiry+=risk(np.minimum(best,1.),delta,h)<=tolerance
    qc=critical_q(delta,horizon,tolerance)
    lifetime=np.where(best<=qc,np.floor((qc-best)/delta+1e-10),-1).astype(int) if delta>0 else np.where(best<=qc,-2,-1)
    return dict(time=times,q=best,risk=rr,window=ages[np.arange(len(times)),selected],expiry=expiry,lifetime=lifetime,
                certificate=(rr<=tolerance),count=counts[np.arange(len(times)),selected])
