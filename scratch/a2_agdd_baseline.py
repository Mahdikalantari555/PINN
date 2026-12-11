"""LEGACY exploratory two-coordinate kernel prototype; NOT protocol A2.\n\nUse phenology_aligned_baseline.py for the pixel-level DOY/DAE/AGDD arms. This\nmodule is retained only for historical experiments and its regression tests.\n"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class A2Model:
    center: np.ndarray
    scale: np.ndarray
    train_x: np.ndarray
    train_y: np.ndarray
    bandwidth: float
    max_neighbors: int
    tau_days: float
    stationary_sigma: float
    min_support: int
    train_years: tuple

def _vec(name, value, dtype=float):
    a = np.asarray(value, dtype=dtype)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return a

def _weighted_median(values, weights):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    return float(v[min(np.searchsorted(np.cumsum(w), .5*w.sum()), len(v)-1)])

def _parts(x, y):
    center = np.median(x, axis=0)
    q25, q75 = np.percentile(x, [25, 75], axis=0)
    scale = (q75-q25)/1.349
    fallback = np.std(x, axis=0)
    scale = np.where(scale > 1e-8, scale, np.where(fallback > 1e-8, fallback, 1.0))
    return center, scale, x, y

def _predict(parts, xq, bandwidth, max_neighbors, min_support):
    center, scale, train_x, train_y = parts
    x = (train_x-center)/scale
    q = (xq-center)/scale
    out = np.full(len(q), np.nan)
    for i, qi in enumerate(q):
        dist = np.sqrt(np.sum((x-qi)**2, axis=1))
        k = min(max_neighbors, len(dist))
        idx = np.argpartition(dist, k-1)[:k]
        idx = idx[np.argsort(dist[idx])]
        idx = idx[dist[idx] <= 3.0*bandwidth]
        if len(idx) < min_support:
            continue
        w = np.exp(-.5*(dist[idx]/bandwidth)**2)
        if w.sum() > 1e-12:
            out[i] = _weighted_median(train_y[idx], w)
    return out

def _pairs(dates, years, residuals):
    pairs=[]
    for year in sorted(set(years)):
        idx=np.flatnonzero((years==year)&np.isfinite(residuals))
        idx=idx[np.argsort(dates[idx])]
        for a,b in zip(idx[:-1],idx[1:]):
            dt=int((dates[b]-dates[a])/np.timedelta64(1,"D"))
            if dt>0: pairs.append((residuals[a],residuals[b],dt))
    return np.asarray(pairs,dtype=float).reshape(-1,3)

def _fit_ou(dates, years, residuals):
    r=residuals[np.isfinite(residuals)]
    if len(r)<12: raise ValueError("at least 12 cross-fitted training residuals required")
    sigma=1.4826*np.median(np.abs(r-np.median(r)))
    if not np.isfinite(sigma) or sigma<=1e-8: sigma=np.std(r,ddof=1)
    if not np.isfinite(sigma) or sigma<=1e-8: raise ValueError("OU residual variance is degenerate")
    p=_pairs(dates,years,residuals)
    if len(p)<6: raise ValueError("insufficient within-season residual pairs for OU fit")
    r0,r1,dt=p.T
    best=(np.inf,None)
    for tau in np.geomspace(2.,180.,80):
        phi=np.exp(-dt/tau)
        var=sigma**2*np.maximum(1.-phi**2,1e-6)
        loss=np.sum(np.log(var)+(r1-phi*r0)**2/var)
        if loss<best[0]: best=(float(loss),float(tau))
    return best[1],float(sigma),len(p)

def fit_a2(dates, values, agdd, dae, years, *, train_years,
           bandwidth=.65, max_neighbors=40, min_support=4):
    """Fit one pixel only. DAE must come from an independently verified emergence anchor."""
    dates=_vec("dates",dates,"datetime64[D]")
    values=_vec("values",values); agdd=_vec("agdd",agdd); dae=_vec("dae",dae)
    years=_vec("years",years,str); n=len(values)
    if not all(len(a)==n for a in (dates,agdd,dae,years)): raise ValueError("input lengths differ")
    if n==0 or np.isnat(dates).any() or not all(np.isfinite(a).all() for a in (values,agdd,dae)): raise ValueError("inputs must be finite, dates valid, and non-empty")
    if np.any(agdd<0) or np.any(dae<0): raise ValueError("AGDD and DAE must be non-negative")
    train_years=tuple(sorted(set(map(str,train_years))))
    if len(train_years)<3: raise ValueError("A2 requires at least three distinct training years")
    is_train=np.isin(years,train_years)
    if not np.any(~is_train): raise ValueError("no held-out evaluation years supplied")
    if not (.1<=bandwidth<=3.) or min_support<3 or max_neighbors<min_support: raise ValueError("invalid surface support settings")
    x=np.column_stack((agdd,dae))
    train_idx=np.flatnonzero(is_train)
    cf=np.full(n,np.nan)
    # Leave-one-year-out expected trajectory prevents self-reconstruction.
    for year in train_years:
        qi=train_idx[years[train_idx]==year]
        fi=train_idx[years[train_idx]!=year]
        if len(set(years[fi]))<2: continue
        cf[qi]=_predict(_parts(x[fi],values[fi]),x[qi],bandwidth,max_neighbors,min_support)
    residual=values-cf
    usable=is_train&np.isfinite(residual)
    tau,sigma,npairs=_fit_ou(dates[usable],years[usable],residual[usable])
    p=_parts(x[is_train],values[is_train])
    model=A2Model(p[0],p[1],p[2],p[3],bandwidth,max_neighbors,tau,sigma,min_support,train_years)
    return model,{"crossfit_residuals":residual,"crossfit_count":int(usable.sum()),"ou_pair_count":npairs}

def score_a2(model, dates, values, agdd, dae, years):
    """Score disjoint held-out years with causal OU innovations; never refit on test data."""
    dates=_vec("dates",dates,"datetime64[D]"); values=_vec("values",values)
    agdd=_vec("agdd",agdd); dae=_vec("dae",dae); years=_vec("years",years,str); n=len(values)
    if not all(len(a)==n for a in (dates,agdd,dae,years)): raise ValueError("evaluation input lengths differ")
    if set(years)&set(model.train_years): raise ValueError("evaluation years overlap training years")
    if n==0 or np.isnat(dates).any() or not all(np.isfinite(a).all() for a in (values,agdd,dae)): raise ValueError("evaluation inputs must be finite, dates valid, and non-empty")
    pred=_predict((model.center,model.scale,model.train_x,model.train_y),
                  np.column_stack((agdd,dae)),model.bandwidth,model.max_neighbors,model.min_support)
    resid=values-pred; score=np.full(n,np.nan)
    for year in sorted(set(years)):
        idx=np.flatnonzero(years==year); idx=idx[np.argsort(dates[idx])]
        prev_r=prev_date=None
        for j in idx:
            if not np.isfinite(resid[j]): continue
            if prev_r is None:
                innovation,var=resid[j],model.stationary_sigma**2
            else:
                dt=max(1,int((dates[j]-prev_date)/np.timedelta64(1,"D")))
                phi=np.exp(-dt/model.tau_days)
                innovation=resid[j]-phi*prev_r
                var=model.stationary_sigma**2*max(1.-phi**2,1e-6)
            score[j]=abs(innovation)/np.sqrt(var)
            prev_r,prev_date=resid[j],dates[j]
    return {"expected":pred,"residual":resid,"score":score,
            "tau_days":model.tau_days,"stationary_sigma":model.stationary_sigma}
