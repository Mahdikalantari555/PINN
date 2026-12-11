"""Array-level adapter for irregular HLS + Sentinel-1 pixel sequences.

This is deliberately not a Zarr reader or a physical forcing derivation. Inputs
must already be QA-masked, harmonized per sensor, and normalized using training
statistics only. APAR and temperature response must come from a separately
reviewed operator; the adapter only aligns them to acquisition intervals.
"""
from __future__ import annotations
import numpy as np

def _dates(values,name):
    arr=np.asarray(values,dtype="datetime64[D]")
    if arr.ndim!=1 or arr.size==0 or np.isnat(arr).any():
        raise ValueError(f"{name} must be a non-empty one-dimensional date axis")
    if np.any(np.diff(arr).astype("timedelta64[D]").astype(int)<=0):
        raise ValueError(f"{name} must be strictly increasing and unique")
    return arr

def _feature_tensor(values,mask,dates,name):
    x=np.asarray(values,dtype=np.float32)
    if x.ndim!=3 or x.shape[0]!=len(dates) or x.shape[1]<1 or x.shape[2]<1:
        raise ValueError(f"{name} must have shape [time,pixel,feature]")
    m=np.isfinite(x) if mask is None else np.asarray(mask,dtype=bool)&np.isfinite(x)
    if m.shape!=x.shape: raise ValueError(f"{name}_mask must match feature tensor shape")
    return x,m

def _forcing_matrix(values,n_dates,n_pixels,name,default=None):
    if values is None:
        if default is None: raise ValueError(f"{name} is required")
        return np.full((n_dates,n_pixels),default,dtype=np.float32)
    a=np.asarray(values,dtype=np.float32)
    if a.shape==(n_dates,): a=np.broadcast_to(a[:,None],(n_dates,n_pixels)).copy()
    if a.shape!=(n_dates,n_pixels): raise ValueError(f"{name} must have shape [date] or [date,pixel]")
    return a

def prepare_multisensor_chunk(*,hls_dates,hls_features,s1_dates,s1_features,
                              forcing_dates,apar_interval,temperature_response,
                              hls_feature_names,s1_feature_names,
                              hls_feature_mask=None,s1_feature_mask=None,
                              senescence_gate=None,pixel_mask=None):
    """Pack one pixel chunk into model tensors without deriving physical inputs.

    HLS L30/S30 must already be collapsed to one common optical observation per
    date. S1 dates are separate observations. Same-day HLS and S1 become two
    zero-gap updates; interval forcing is applied exactly once, on the first
    event of that date. APAR is integrated since the previous unique date.
    """
    hd=_dates(hls_dates,"hls_dates") if len(hls_dates) else np.asarray([],dtype="datetime64[D]")
    sd=_dates(s1_dates,"s1_dates") if len(s1_dates) else np.asarray([],dtype="datetime64[D]")
    if not len(hd) and not len(sd): raise ValueError("at least one sensor date is required")
    hls,hmask=_feature_tensor(hls_features,hls_feature_mask,hd,"hls_features") if len(hd) else (None,None)
    s1,smask=_feature_tensor(s1_features,s1_feature_mask,sd,"s1_features") if len(sd) else (None,None)
    if len(hd) and len(sd) and hls.shape[1]!=s1.shape[1]: raise ValueError("HLS and S1 pixel counts must match")
    n_pixels=hls.shape[1] if hls is not None else s1.shape[1]
    hnames=tuple(hls_feature_names); snames=tuple(s1_feature_names)
    if (hls is not None and len(hnames)!=hls.shape[-1]) or (s1 is not None and len(snames)!=s1.shape[-1]):
        raise ValueError("feature names must match feature dimensions")
    if set(hnames)&set(snames): raise ValueError("HLS and S1 feature names must be distinct")
    pm=np.ones(n_pixels,dtype=bool) if pixel_mask is None else np.asarray(pixel_mask,dtype=bool)
    if pm.shape!=(n_pixels,): raise ValueError("pixel_mask must have shape [pixel]")
    unique=np.unique(np.concatenate([hd,sd]))
    fd=_dates(forcing_dates,"forcing_dates")
    if not np.array_equal(fd,unique): raise ValueError("forcing_dates must exactly equal the sorted sensor-date union")
    apar=_forcing_matrix(apar_interval,len(fd),n_pixels,"apar_interval")
    ft=_forcing_matrix(temperature_response,len(fd),n_pixels,"temperature_response")
    gate=_forcing_matrix(senescence_gate,len(fd),n_pixels,"senescence_gate",default=0.)
    if np.any(np.isfinite(apar)&(apar<0)): raise ValueError("APAR must be non-negative")
    if np.any(np.isfinite(ft)&((ft<0)|(ft>1))): raise ValueError("temperature_response must be in [0,1]")
    if np.any(np.isfinite(gate)&((gate<0)|(gate>1))): raise ValueError("senescence_gate must be in [0,1]")
    hmap={d:i for i,d in enumerate(hd)}; smap={d:i for i,d in enumerate(sd)}; fmap={d:i for i,d in enumerate(fd)}
    events=[]
    for d in unique:
        if d in hmap: events.append((d,0,"HLS",hmap[d]))
        if d in smap: events.append((d,1,"S1",smap[d]))
    n_events=len(events); n_features=len(hnames)+len(snames)
    obs=np.full((n_pixels,n_events,n_features),np.nan,dtype=np.float32)
    fm=np.zeros_like(obs,dtype=bool); om=np.zeros((n_pixels,n_events),dtype=bool)
    sensor_ids=np.zeros((n_pixels,n_events),dtype=np.int64)
    dt=np.zeros((n_pixels,n_events),dtype=np.float32)
    forcing=np.zeros((n_pixels,n_events,3),dtype=np.float32)
    forcing_mask=np.zeros((n_pixels,n_events,3),dtype=bool)
    previous_date=None; seen_date=set()
    for j,(date,sensor_id,sensor,idx) in enumerate(events):
        sensor_ids[:,j]=sensor_id
        if date not in seen_date:
            day_index=fmap[date]
            delta=0 if previous_date is None else int((date-previous_date).astype("timedelta64[D]").astype(int))
            dt[:,j]=delta
            if previous_date is not None:
                forcing[:,j,0]=np.nan_to_num(apar[day_index],nan=0.)
                forcing[:,j,1]=np.nan_to_num(ft[day_index],nan=1.)
                forcing[:,j,2]=np.nan_to_num(gate[day_index],nan=0.)
                forcing_mask[:,j,0]=np.isfinite(apar[day_index])
                forcing_mask[:,j,1]=np.isfinite(ft[day_index])
                forcing_mask[:,j,2]=np.isfinite(gate[day_index])
            previous_date=date; seen_date.add(date)
        else:
            dt[:,j]=0.; forcing[:,j,:]=[0.,1.,0.]; forcing_mask[:,j,:]=True
        if sensor=="HLS":
            obs[:,j,:len(hnames)]=hls[idx]
            fm[:,j,:len(hnames)]=hmask[idx]&pm[:,None]
        else:
            start=len(hnames); obs[:,j,start:]=s1[idx]; fm[:,j,start:]=smask[idx]&pm[:,None]
        om[:,j]=fm[:,j,:].any(axis=-1)
    obs[~fm]=np.nan
    return {"observations":obs,"forcing":forcing,"dt_days":dt,
            "observation_mask":om,"feature_mask":fm,"forcing_mask":forcing_mask,
            "sensor_ids":sensor_ids,"event_dates":np.asarray([e[0] for e in events]),
            "event_sensors":np.asarray([e[2] for e in events]),
            "feature_names":hnames+snames,"pixel_mask":pm,
            "claim_boundary":"array alignment only; no Zarr I/O, QA decoding, APAR/fAPAR derivation, or physical validation"}
