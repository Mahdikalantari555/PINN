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
    """Daily local-polynomial gap fill with an adaptive ±window and spike rejection."""
    dates=np.asarray(dates,dtype="datetime64[D]")
    values=np.asarray(values,float)
    if dates.ndim!=1 or values.ndim!=1 or len(dates)!=len(values) or len(values)<min_samples:
        raise ValueError("WISE requires aligned one-dimensional dates/values and enough observations")
    if np.isnat(dates).any() or np.isinf(values).any() or np.isfinite(values).sum()<min_samples:
        raise ValueError("WISE input dates must be valid and observations must contain enough finite values")
    if max_window_days<1 or min_samples<4:
        raise ValueError("WISE window must be positive and minimum samples must be at least four")
    order=np.argsort(dates); dates=dates[order]; values=values[order]
    day=(dates-dates[0]).astype(int)
    if np.any(np.diff(day)<=0): raise ValueError("WISE dates must be unique")
    target=np.arange(day[0],day[-1]+1)
    out=np.full(len(target),np.nan)
    for k,t in enumerate(target):
        distance=np.abs(day-t)
        finite_idx=np.flatnonzero(np.isfinite(values))
        radius=int(np.partition(distance[finite_idx],min_samples-1)[min_samples-1])
        if radius>max_window_days: continue
        idx=np.flatnonzero(distance<=radius)
        valid=np.isfinite(values[idx])
        x=(day[idx][valid]-t).astype(float)/radius
        y=values[idx][valid]
        deg=min(int(degree),len(x)-1)
        coef=np.polyfit(x,y,deg)
        residual=y-np.polyval(coef,x)
        err_sd=float(np.std(residual,ddof=1)) if len(residual)>1 else 0.0
        if err_sd>1e-8:
            keep=np.abs(residual-np.mean(residual))<=3.0*err_sd
            if keep.sum()>=min_samples:
                coef=np.polyfit(x[keep],y[keep],min(deg,int(keep.sum())-1))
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
        # Refine the divergence transition to the first point that also passes
        # the published 7-day VI-increase test.
        green=None
        for crossing in candidates:
            for candidate in range(int(crossing),int(confirm)):
                if candidate<7 or not np.isfinite(vi[candidate-7:candidate+1]).all():
                    continue
                sma_now=float(np.mean(vi[candidate-6:candidate+1]))
                sma_prev=float(np.mean(vi[candidate-7:candidate]))
                if sma_now>sma_prev:
                    green=candidate
                    break
            if green is not None: break
        if green is None: continue
        # Momentum is accumulated through the latest available date in this season.
        pos=np.maximum(macd[green:],0.0)
        momentum=float(np.sum(pos)/max(1,len(macd)-green))
        if momentum<momentum_threshold: continue
        events.append({"greenup_date":str(day[green]),"greenup_index":green,
                       "confirmation_date":str(day[confirm]),"momentum":momentum,
                       "macd_at_confirmation":float(macd[confirm]),
                       "anchor_semantics":"remote_sensing_greenup_proxy_not_verified_emergence"})
        last=green
    return {"events":events,"dates":day,"vi":vi,"macd":macd,"macd_div":div,
            "status":"ok" if events else "no_supported_greenup"}

def _local_poly_daily_matrix(dates, values, *, max_window_days=45, min_samples=4, degree=2):
    """Vectorized adaptive local-polynomial gap fill for [observation,pixel] NDVI."""
    dates=np.asarray(dates,dtype="datetime64[D]")
    y=np.asarray(values,float)
    if dates.ndim!=1 or y.ndim!=2 or y.shape[0]!=len(dates):
        raise ValueError("matrix WISE expects dates[n_obs] and values[n_obs,n_pixels]")
    if len(dates)<min_samples or np.isnat(dates).any() or np.isinf(y).any():
        raise ValueError("matrix WISE dates or observations are invalid")
    if max_window_days<1 or min_samples<4:
        raise ValueError("WISE window must be positive and minimum samples must be at least four")
    order=np.argsort(dates); dates=dates[order]; y=y[order]
    day=(dates-dates[0]).astype(int)
    if np.any(np.diff(day)<=0): raise ValueError("WISE dates must be unique")
    target=np.arange(day[0],day[-1]+1)
    nobs,npx=y.shape
    out=np.full((len(target),npx),np.nan)
    finite=np.isfinite(y)
    eye=np.eye(degree+1)
    for k,t in enumerate(target):
        distance=np.abs(day-t)
        distance_matrix=np.where(finite,distance[:,None],max_window_days+1)
        radius_px=np.partition(distance_matrix,min_samples-1,axis=0)[min_samples-1,:].astype(float)
        done=radius_px<=max_window_days
        if not done.any(): continue
        selected=finite&(distance[:,None]<=radius_px[None,:])&done[None,:]
        radius_px[~done]=1.0
        x=(day[:,None]-t)/np.maximum(radius_px[None,:],1.0)
        X=np.stack([x**p for p in range(degree+1)],axis=2)
        def solve(mask, eligible):
            w=mask.astype(float)
            A=np.einsum("mpi,mpj,mp->pij",X,X,w,optimize=True)
            b=np.einsum("mpi,mp,mp->pi",X,w,np.nan_to_num(y),optimize=True)
            A+=1e-10*eye[None,:,:]
            coef=np.full((npx,degree+1),np.nan)
            coef[eligible]=np.linalg.solve(A[eligible],b[eligible,:,None])[:,:,0]
            return coef
        coef=solve(selected,done)
        residual=y-np.einsum("mpi,pi->mp",X,np.nan_to_num(coef),optimize=True)
        residual[~selected]=np.nan
        count=selected.sum(axis=0)
        mean=np.nansum(residual,axis=0)/np.maximum(count,1)
        centered=np.where(selected,residual-mean[None,:],0.0)
        err_sd=np.sqrt(np.sum(centered**2,axis=0)/np.maximum(count-1,1))
        keep=selected&((np.abs(residual-mean[None,:])<=3.0*np.maximum(err_sd[None,:],1e-8))|
                       (err_sd[None,:]<=1e-8))
        refit=keep.sum(axis=0)>=min_samples
        if refit.any():
            coef[refit]=solve(keep,refit)[refit]
        out[k]=coef[:,0]
    return dates[0]+target.astype("timedelta64[D]"),out

def _ema_matrix(x, span, *, reset_after_missing=45):
    x=np.asarray(x,float); out=np.full(x.shape,np.nan)
    alpha=2.0/(float(span)+1.0)
    state=np.full(x.shape[1],np.nan); missing=np.zeros(x.shape[1],dtype=int)
    for i in range(x.shape[0]):
        valid=np.isfinite(x[i])
        missing[~valid]+=1
        state[missing>reset_after_missing]=np.nan
        missing[valid]=0
        fresh=valid&~np.isfinite(state)
        ongoing=valid&np.isfinite(state)
        state[fresh]=x[i,fresh]
        state[ongoing]=alpha*x[i,ongoing]+(1-alpha)*state[ongoing]
        out[i,valid]=state[valid]
    return out


def detect_greenups_matrix(dates, ndvi_matrix, **kwargs):
    """Batch WISE-style detection; returns event lists indexed by pixel column."""
    max_window_days=kwargs.pop("max_window_days",45)
    min_samples=kwargs.pop("min_samples",4)
    macd_threshold=kwargs.pop("macd_threshold",.01)
    macd_div_threshold=kwargs.pop("macd_div_threshold",0.0)
    momentum_threshold=kwargs.pop("momentum_threshold",.01)
    min_sep=kwargs.pop("min_event_separation_days",45)
    day,vi=_local_poly_daily_matrix(dates,ndvi_matrix,max_window_days=max_window_days,
                                    min_samples=min_samples)
    macd=_ema_matrix(vi,5)-_ema_matrix(vi,10)
    div=macd-_ema_matrix(macd,5)
    results=[]
    for p in range(vi.shape[1]):
        m,d,v=macd[:,p],div[:,p],vi[:,p]
        up=np.flatnonzero((m[1:]>macd_threshold)&(m[:-1]<=macd_threshold))+1
        dc=np.flatnonzero((d[1:]>macd_div_threshold)&(d[:-1]<=macd_div_threshold))+1
        events=[]; last=-10**9
        for confirm in up:
            if confirm-last<min_sep: continue
            candidates=dc[(dc<confirm)&(dc>max(last,0))]
            if not len(candidates): continue
            green=None
            for crossing in candidates:
                for candidate in range(int(crossing),int(confirm)):
                    if candidate<7 or not np.isfinite(v[candidate-7:candidate+1]).all():
                        continue
                    if np.mean(v[candidate-6:candidate+1])>np.mean(v[candidate-7:candidate]):
                        green=candidate
                        break
                if green is not None: break
            if green is None: continue
            pos=np.maximum(m[green:],0.0)
            momentum=float(np.sum(pos)/max(1,len(m)-green))
            if momentum<momentum_threshold: continue
            events.append({"greenup_date":str(day[green]),"greenup_index":green,
                           "confirmation_date":str(day[confirm]),"momentum":momentum,
                           "anchor_semantics":"remote_sensing_greenup_proxy_not_verified_emergence"})
            last=green
        results.append(events)
    return {"events_by_pixel":results,"dates":day,"vi":vi,"macd":macd,"macd_div":div}



def _local_poly_trailing_daily_matrix(dates, values, *, max_window_days=45,
                                      min_samples=4, degree=2):
    """Past-only local-polynomial reconstruction for online green-up detection."""
    dates=np.asarray(dates,dtype="datetime64[D]")
    y=np.asarray(values,float)
    if dates.ndim!=1 or y.ndim!=2 or y.shape[0]!=len(dates):
        raise ValueError("online WISE expects dates[n_obs] and values[n_obs,n_pixels]")
    if len(dates)<min_samples or np.isnat(dates).any() or np.isinf(y).any():
        raise ValueError("online WISE dates or observations are invalid")
    if max_window_days<1 or min_samples<4:
        raise ValueError("online WISE window must be positive and minimum samples at least four")
    order=np.argsort(dates); dates=dates[order]; y=y[order]
    day=(dates-dates[0]).astype(int)
    if np.any(np.diff(day)<=0): raise ValueError("online WISE dates must be unique")
    target=np.arange(day[0],day[-1]+1)
    nobs,npx=y.shape
    out=np.full((len(target),npx),np.nan)
    finite=np.isfinite(y)
    eye=np.eye(degree+1)
    for k,t in enumerate(target):
        lag=t-day
        selected=finite&(lag[:,None]>=0)&(lag[:,None]<=max_window_days)
        eligible=selected.sum(axis=0)>=min_samples
        if not eligible.any(): continue
        selected &= eligible[None,:]
        x=np.broadcast_to(((day-t)/float(max_window_days))[:,None],(nobs,npx))
        X=np.stack([x**power for power in range(degree+1)],axis=2)
        def solve(mask,fit_pixels):
            w=mask.astype(float)
            A=np.einsum("mpi,mpj,mp->pij",X,X,w,optimize=True)
            b=np.einsum("mpi,mp->pi",X,w*np.nan_to_num(y),optimize=True)
            A+=1e-10*eye[None,:,:]
            coef=np.full((npx,degree+1),np.nan)
            coef[fit_pixels]=np.linalg.solve(A[fit_pixels],b[fit_pixels,:,None])[:,:,0]
            return coef
        coef=solve(selected,eligible)
        residual=y-np.einsum("mpi,pi->mp",X,np.nan_to_num(coef),optimize=True)
        residual[~selected]=np.nan
        count=selected.sum(axis=0)
        mean=np.nansum(residual,axis=0)/np.maximum(count,1)
        centered=np.where(selected,residual-mean[None,:],0.0)
        sd=np.sqrt(np.sum(centered**2,axis=0)/np.maximum(count-1,1))
        keep=selected&((np.abs(residual-mean[None,:])<=3*np.maximum(sd[None,:],1e-8))|
                       (sd[None,:]<=1e-8))
        refit=keep.sum(axis=0)>=min_samples
        if refit.any(): coef[refit]=solve(keep,refit)[refit]
        out[k]=coef[:,0]
    return dates[0]+target.astype("timedelta64[D]"),out


def detect_greenups_online_matrix(dates, ndvi_matrix, *, max_window_days=45,
                                  min_samples=4, macd_threshold=.01,
                                  macd_div_threshold=0.0, momentum_threshold=.01,
                                  min_event_separation_days=45):
    """Past-only green-up candidates; a distinct online extension, not published WISE."""
    day,vi=_local_poly_trailing_daily_matrix(dates,ndvi_matrix,
        max_window_days=max_window_days,min_samples=min_samples)
    macd=_ema_matrix(vi,5)-_ema_matrix(vi,10)
    div=macd-_ema_matrix(macd,5)
    results=[]
    for p in range(vi.shape[1]):
        m,d,v=macd[:,p],div[:,p],vi[:,p]
        up=np.flatnonzero((m[1:]>macd_threshold)&(m[:-1]<=macd_threshold))+1
        dc=np.flatnonzero((d[1:]>macd_div_threshold)&(d[:-1]<=macd_div_threshold))+1
        events=[]; last=-10**9
        for confirm in up:
            if confirm-last<min_event_separation_days: continue
            candidates=dc[(dc<confirm)&(dc>max(last,0))&
                          ((confirm-dc)<=max_window_days)]
            green=None
            for crossing in candidates:
                for candidate in range(int(crossing),int(confirm)):
                    if candidate<7 or not np.isfinite(v[candidate-7:candidate+1]).all():
                        continue
                    if np.mean(v[candidate-6:candidate+1])>np.mean(v[candidate-7:candidate]):
                        green=candidate; break
                if green is not None: break
            if green is None: continue
            # Causal momentum uses only the candidate-to-confirmation interval.
            momentum=float(np.max(np.maximum(m[green:confirm+1],0.0)))
            if momentum<momentum_threshold: continue
            events.append({"greenup_date":str(day[green]),"greenup_index":green,
                "confirmation_date":str(day[confirm]),"momentum":momentum,
                "anchor_semantics":"causal_trailing_polynomial_greenup_proxy_not_verified_emergence",
                "anchor_mode":"online_trailing"})
            last=green
        results.append(events)
    return {"events_by_pixel":results,"dates":day,"vi":vi,"macd":macd,
            "macd_div":div,"status":"ok" if any(results) else "no_supported_greenup"}
