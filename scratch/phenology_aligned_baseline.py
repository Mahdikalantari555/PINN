"""Pixel-level multi-year DOY/DAE/AGDD aligned empirical baselines.

Each year contributes one interpolated curve, preventing years with denser acquisitions
from dominating the climatology. All fitting and OU calibration use training years only.
This is a method-faithful baseline engine, not yet a Zarr reader or a verified crop-anchor
provider; the caller must supply one pixel and audited per-season coordinates.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class AlignedBaseline:
    alignment: str
    grid: np.ndarray
    expected: np.ndarray
    between_year_scale: np.ndarray
    tau_days: float | None
    ou_sigma: float | None
    train_years: tuple
    min_support_years: int


def _validate_series(series_by_year):
    clean={}
    for year, record in series_by_year.items():
        dates=np.asarray(record["dates"],dtype="datetime64[D]")
        x=np.asarray(record["coordinate"],float)
        y=np.asarray(record["values"],float)
        if dates.ndim!=1 or x.ndim!=1 or y.ndim!=1 or not (len(dates)==len(x)==len(y)):
            raise ValueError(f"{year}: dates/coordinate/values must be aligned 1-D arrays")
        if len(y)<3 or np.isnat(dates).any() or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{year}: invalid or insufficient pixel observations")
        order=np.argsort(dates); dates,x,y=dates[order],x[order],y[order]
        if np.any(np.diff(dates).astype("timedelta64[D]").astype(int)<=0):
            raise ValueError(f"{year}: dates must be unique")
        if np.any(np.diff(x)<0):
            raise ValueError(f"{year}: alignment coordinate must be non-decreasing")
        if len(np.unique(x))<3: raise ValueError(f"{year}: fewer than three unique alignment coordinates")
        clean[str(year)]={"dates":dates,"coordinate":x,"values":y}
    return clean


def _interpolate(record, grid):
    x,y=record["coordinate"],record["values"]
    ux,inv=np.unique(x,return_inverse=True)
    uy=np.array([np.mean(y[inv==i]) for i in range(len(ux))])
    out=np.full(len(grid),np.nan)
    keep=(grid>=ux[0])&(grid<=ux[-1])
    out[keep]=np.interp(grid[keep],ux,uy)
    return out


def _baseline(records, years, grid, min_support):
    curves=np.array([_interpolate(records[y],grid) for y in years])
    count=np.isfinite(curves).sum(axis=0)
    safe_count=np.maximum(count,1)
    mean=np.nansum(curves,axis=0)/safe_count
    centered=np.where(np.isfinite(curves),curves-mean[None,:],0.0)
    spread=np.sqrt(np.sum(centered**2,axis=0)/np.maximum(count-1,1))
    unsupported=count<min_support
    mean[unsupported]=np.nan
    spread[unsupported]=np.nan
    return mean,spread,count


def _ou_pairs(records, residual_records):
    pairs=[]
    for year, residual in residual_records.items():
        rec=records[year]
        dates=rec["dates"]
        # Map residuals to original dates by stable sorted coordinate order.
        idx=np.argsort(dates)
        r=np.asarray(residual,float)[idx]
        d=dates[idx]
        for i in range(len(r)-1):
            if np.isfinite(r[i]) and np.isfinite(r[i+1]):
                dt=int((d[i+1]-d[i])/np.timedelta64(1,"D"))
                if dt>0: pairs.append((r[i],r[i+1],dt))
    return np.asarray(pairs,float).reshape(-1,3)


def _fit_ou(records, residual_records):
    all_r=np.concatenate([np.asarray(v,float)[np.isfinite(v)] for v in residual_records.values()])
    if len(all_r)<12: raise ValueError("OU fit needs at least 12 cross-fitted training residuals")
    sigma=1.4826*np.median(np.abs(all_r-np.median(all_r)))
    if not np.isfinite(sigma) or sigma<=1e-8: sigma=np.std(all_r,ddof=1)
    if not np.isfinite(sigma) or sigma<=1e-8: raise ValueError("OU residual variance is degenerate")
    pairs=_ou_pairs(records,residual_records)
    if len(pairs)<6: raise ValueError("OU fit needs at least six within-season residual pairs")
    r0,r1,dt=pairs.T
    best=(np.inf,None)
    for tau in np.geomspace(2.,180.,100):
        phi=np.exp(-dt/tau)
        var=sigma*sigma*np.maximum(1.-phi*phi,1e-6)
        loss=np.sum(np.log(var)+(r1-phi*r0)**2/var)
        if loss<best[0]: best=(float(loss),float(tau))
    return best[1],float(sigma)


def fit_aligned_baseline(series_by_year, *, train_years, alignment,
                         grid_size=256, min_training_years=3,
                         min_support_years=2, fit_ou=True):
    """Fit DOY, DAE or AGDD climatology for a single pixel.

    DAE/AGDD coordinates must already be reset at a per-season remote-sensing
    green-up/emergence anchor. The engine does not infer that anchor.
    """
    if alignment not in {"doy","dae","agdd"}: raise ValueError("alignment must be doy, dae, or agdd")
    records=_validate_series(series_by_year)
    train=tuple(sorted(set(map(str,train_years))))
    if len(train)<min_training_years: raise ValueError("insufficient distinct training years")
    if not set(train).issubset(records): raise ValueError("training year absent from series")
    test=set(records)-set(train)
    if not test: raise ValueError("no held-out year provided")
    lo=max(records[y]["coordinate"][0] for y in train)
    hi=min(records[y]["coordinate"][-1] for y in train)
    if hi<=lo: raise ValueError("training years have no common coordinate support")
    grid=np.linspace(lo,hi,int(grid_size))
    if len(grid)<16: raise ValueError("grid_size must be at least 16")
    residuals={}
    for year in train:
        other=[y for y in train if y!=year]
        if len(other)<min_support_years: raise ValueError("cross-fit leaves too few reference years")
        base,_,_=_baseline(records,other,grid,min_support_years)
        rec=records[year]
        pred=np.interp(rec["coordinate"],grid,base,left=np.nan,right=np.nan)
        residuals[year]=rec["values"]-pred
    tau=sigma=None
    if fit_ou:
        tau,sigma=_fit_ou(records,residuals)
    expected,spread,count=_baseline(records,train,grid,min_support_years)
    if np.isfinite(expected).sum()<16: raise ValueError("too little supported baseline coordinate range")
    return AlignedBaseline(alignment,grid,expected,spread,tau,sigma,train,min_support_years),{
        "crossfit_residuals":residuals,
        "crossfit_count":int(sum(np.isfinite(v).sum() for v in residuals.values())),
        "training_years":list(train),
        "heldout_years":sorted(test),
        "grid_supported_fraction":float(np.mean(count>=min_support_years)),
    }


def score_aligned_baseline(model, record, *, year):
    """Score one held-out pixel season; raw anomaly and OU extension stay separate."""
    if str(year) in model.train_years: raise ValueError("held-out year overlaps training years")
    dates=np.asarray(record["dates"],dtype="datetime64[D]")
    x=np.asarray(record["coordinate"],float); y=np.asarray(record["values"],float)
    if dates.ndim!=1 or x.ndim!=1 or y.ndim!=1 or not(len(dates)==len(x)==len(y)):
        raise ValueError("evaluation arrays must be aligned one-dimensional arrays")
    if len(y)<3 or np.isnat(dates).any() or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("evaluation arrays must be finite and contain at least three observations")
    order=np.argsort(dates); dates,x,y=dates[order],x[order],y[order]
    if np.any(np.diff(dates).astype("timedelta64[D]").astype(int)<=0):
        raise ValueError("evaluation dates must be unique")
    if np.any(np.diff(x)<0) or len(np.unique(x))<3:
        raise ValueError("evaluation alignment coordinate must be non-decreasing with at least three unique values")
    expected=np.interp(x,model.grid,model.expected,left=np.nan,right=np.nan)
    spread=np.interp(x,model.grid,np.nan_to_num(model.between_year_scale,nan=0.0),left=np.nan,right=np.nan)
    residual=y-expected
    z=np.divide(residual,spread,out=np.full(len(y),np.nan),where=np.isfinite(spread)&(spread>1e-8))
    raw_score=np.abs(z)
    ou_score=np.full(len(y),np.nan)
    if model.tau_days is not None and model.ou_sigma is not None:
        prev_r=prev_date=None
        for i in range(len(y)):
            if not np.isfinite(residual[i]): continue
            if prev_r is None:
                innovation,var=residual[i],model.ou_sigma**2
            else:
                dt=max(1,int((dates[i]-prev_date)/np.timedelta64(1,"D")))
                phi=np.exp(-dt/model.tau_days)
                innovation=residual[i]-phi*prev_r
                var=model.ou_sigma**2*max(1.-phi*phi,1e-6)
            ou_score[i]=abs(innovation)/np.sqrt(var)
            prev_r,prev_date=residual[i],dates[i]
    return {"dates":dates,"expected":expected,"residual":residual,
            "between_year_z":z,"raw_residual_score":raw_score,
            "ou_innovation_score":ou_score,"alignment":model.alignment,"year":str(year)}
