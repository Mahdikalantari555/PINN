"""Within-season WISE-style green-up candidates for sparse HLS pixel series.

Implements the published HLS parameterization as a transparent research adapter.
Outputs are remote-sensing green-up proxies, NOT field-verified emergence dates.
"""
from __future__ import annotations
import numpy as np


def _ema(x, span, *, reset_after_missing=45):
    x=np.asarray(x,float); out=np.full(x.shape,np.nan)
    alpha=2.0/(float(span)+1.0); state=np.nan; missing=0
    for i,v in enumerate(x):
        if not np.isfinite(v):
            missing+=1
            if missing>reset_after_missing: state=np.nan
            continue
        missing=0
        state=v if not np.isfinite(state) else alpha*v+(1-alpha)*state
        out[i]=state
    return out


def _local_poly_daily(dates, values, *, max_window_days=45, min_samples=4, degree=2):
    dates=np.asarray(dates,dtype="datetime64[D]")
    values=np.asarray(values,float)
    if dates.ndim!=1 or values.ndim!=1 or len(dates)!=len(values) or len(values)<min_samples:
        raise ValueError("WISE requires aligned one-dimensional dates/values and enough observations")
    if np.isnat(dates).any() or not np.isfinite(values).all():
        raise ValueError("WISE input dates and values must be valid and finite")
    order=np.argsort(dates); dates=dates[order]; values=values[order]
    day=(dates-dates[0]).astype(int)
    if np.any(np.diff(day)<=0): raise ValueError("WISE dates must be unique")
    target=np.arange(day[0],day[-1]+1)
    out=np.full(len(target),np.nan)
    for k,t in enumerate(target):
        idx=np.flatnonzero(np.abs(day-t)<=max_window_days)
        if len(idx)<min_samples: continue
        deg=min(int(degree),len(idx)-1)
        x=(day[idx]-t).astype(float)/max(1,max_window_days)
        w=np.maximum(1.0-np.abs(x)**3,1e-4)
        coef=np.polyfit(x,values[idx],deg,w=np.sqrt(w))
        residual=values[idx]-np.polyval(coef,x)
        med=np.median(residual)
        mad=1.4826*np.median(np.abs(residual-med))
        if mad>1e-8:
            keep=np.abs(residual-med)<=3.0*mad
            if keep.sum()>=min_samples:
                coef=np.polyfit(x[keep],values[idx][keep],min(deg,int(keep.sum())-1),w=np.sqrt(w[keep]))
        out[k]=np.polyval(coef,0.0)
    return dates[0]+target.astype("timedelta64[D]"),out


def detect_greenups(dates, ndvi, *, max_window_days=45, min_samples=4,
                    macd_threshold=0.01, macd_div_threshold=0.0,
                    momentum_threshold=0.01, min_event_separation_days=45):
    """Return all supported WISE-like green-up events and daily diagnostic series.

    HLS study settings: local SG window ±45 d, >=4 samples, MACD(5,10),
    MACD-divergence EMA(5), MACD threshold 0.01, divergence threshold 0,
    green-up momentum threshold 0.01. The 7-day VI increase test is enforced.
    """
    day,vi=_local_poly_daily(dates,ndvi,max_window_days=max_window_days,min_samples=min_samples)
    finite=np.isfinite(vi)
    if finite.sum()<14:
        return {"events":[],"dates":day,"vi":vi,"macd":np.full(len(vi),np.nan),
                "macd_div":np.full(len(vi),np.nan),"status":"insufficient_daily_support"}
    macd=_ema(vi,5)-_ema(vi,10)
    div=macd-_ema(macd,5)
    # A missing stretch is not silently interpolated for trend confirmation.
    events=[]
    up=np.flatnonzero((macd[1:]>macd_threshold)&(macd[:-1]<=macd_threshold))+1
    div_cross=np.flatnonzero((div[1:]>macd_div_threshold)&
                             (div[:-1]<=macd_div_threshold))+1
    last=-10**9
    for confirm in up:
        if confirm-last<min_event_separation_days: continue
        candidates=div_cross[(div_cross<confirm)&(div_cross>max(last,0))]
        if len(candidates)==0: continue
        # The earliest divergence transition in the confirmed uptrend is the candidate.
        green=int(candidates[0])
        if green<7 or not np.isfinite(vi[green-7:green+1]).all(): continue
        sma_now=float(np.mean(vi[green-6:green+1]))
        sma_prev=float(np.mean(vi[green-7:green]))
        if sma_now<=sma_prev: continue
        end=confirm+1
        pos=np.maximum(macd[green:end],0.0)
        momentum=float(np.sum(pos)/max(1,end-green))
        if momentum<momentum_threshold: continue
        events.append({"greenup_date":str(day[green]),"greenup_index":green,
                       "confirmation_date":str(day[confirm]),"momentum":momentum,
                       "macd_at_confirmation":float(macd[confirm]),
                       "anchor_semantics":"remote_sensing_greenup_proxy_not_verified_emergence"})
        last=green
    return {"events":events,"dates":day,"vi":vi,"macd":macd,"macd_div":div,
            "status":"ok" if events else "no_supported_greenup"}
