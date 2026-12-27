"""Long-only allocation with explicit feasibility constraints."""
import numpy as np
from scipy.optimize import minimize,linprog

def _cov(c):
    c=np.asarray(c,float)
    if c.ndim!=2 or c.shape[0]!=c.shape[1] or not np.isfinite(c).all() or not np.allclose(c,c.T) or np.linalg.eigvalsh(c).min()<=0:
        raise ValueError("positive definite symmetric covariance required")
    return c

def shrink_cov(returns, shrinkage=.2):
    """Linear diagonal-target shrinkage; coefficient is user-specified."""
    x=np.asarray(returns,float)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all() or not 0<=shrinkage<=1: raise ValueError("invalid sample")
    c=np.atleast_2d(np.cov(x,rowvar=False))
    return (1-shrinkage)*c+shrinkage*np.diag(np.diag(c))

def optimize(cov,mean=None,target=None,max_weight=1.):
    c=_cov(cov); n=len(c)
    if not 1/n<=max_weight<=1: raise ValueError("infeasible cap")
    cons=[{"type":"eq","fun":lambda w:w.sum()-1}]
    if target is not None:
        m=np.asarray(mean,float)
        if m.shape!=(n,) or not np.isfinite(m).all(): raise ValueError("mean required")
        cons.append({"type":"ineq","fun":lambda w:w@m-target})
    scale=max(np.diag(c)); f=lambda w:float(w@c@w/scale)
    res=minimize(f,np.ones(n)/n,jac=lambda w:2*c@w/scale,bounds=[(0,max_weight)]*n,constraints=cons,method="SLSQP",options={"ftol":1e-12,"maxiter":1000})
    if not res.success or abs(res.x.sum()-1)>1e-6 or (target is not None and res.x@m<target-1e-7):
        raise ValueError("optimization failed: "+res.message)
    return res.x

def efficient_frontier(cov,mean,targets,max_weight=1.):
    c=_cov(cov); m=np.asarray(mean,float)
    return [{"target":float(t),"return":float(w@m),"volatility":float(np.sqrt(w@c@w)),"weights":w.tolist()}
            for t in targets for w in [optimize(c,m,t,max_weight)]]

def risk_parity(cov,budget=None):
    c=_cov(cov); n=len(c); b=np.ones(n)/n if budget is None else np.asarray(budget,float)
    if b.shape!=(n,) or not np.isfinite(b).all() or (b<=0).any(): raise ValueError("positive budgets")
    b=b/b.sum(); c=c/np.max(np.diag(c))
    res=minimize(lambda x:.5*x@c@x-b@np.log(x),np.ones(n),jac=lambda x:c@x-b/x,bounds=[(1e-10,None)]*n,method="L-BFGS-B",options={"ftol":1e-14,"gtol":1e-10})
    if not res.success: raise RuntimeError(res.message)
    return res.x/res.x.sum()

def risk_contributions(weights,cov):
    c=_cov(cov); w=np.asarray(weights,float)
    return w*(c@w)/(w@c@w)

def black_litterman(cov,market_weights,P,Q,omega,risk_aversion=2.5,tau=.05):
    c=_cov(cov); P=np.asarray(P,float); Q=np.asarray(Q,float); o=_cov(omega)
    w=np.asarray(market_weights,float)
    if w.shape!=(len(c),) or P.ndim!=2 or P.shape!=(len(Q),len(c)) or o.shape!=(len(Q),len(Q)) or risk_aversion<=0 or tau<=0: raise ValueError("incompatible views")
    pi=risk_aversion*c@w; prior=tau*c
    return pi+prior@P.T@np.linalg.solve(P@prior@P.T+o,Q-P@pi)

def min_cvar(returns,confidence=.95,max_weight=1.):
    """Rockafellar-Uryasev scenario linear program."""
    r=np.asarray(returns,float)
    if r.ndim!=2 or not len(r) or not np.isfinite(r).all(): raise ValueError("invalid scenarios")
    T,n=r.shape
    if not 0<confidence<1 or not 1/n<=max_weight<=1: raise ValueError("invalid constraint")
    obj=np.r_[np.zeros(n),1,np.ones(T)/(T*(1-confidence))]
    a=np.c_[-r,-np.ones(T),-np.eye(T)]
    res=linprog(obj,A_ub=a,b_ub=np.zeros(T),A_eq=[np.r_[np.ones(n),np.zeros(T+1)]],b_eq=[1],bounds=[(0,max_weight)]*n+[(None,None)]+[(0,None)]*T,method="highs")
    if not res.success: raise ValueError(res.message)
    return res.x[:n]
