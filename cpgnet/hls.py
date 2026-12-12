"""Read-only HLS L30/S30 pixel-chunk extractor for the audited MPC Zarr schema.

The caller supplies an already projected/eroded ROI mask. This module does not
open paths, alter the archive, infer georeferencing, or derive physical forcing.
"""
from __future__ import annotations
import numpy as np

L30_BANDS=("blue","green","red","nir08","swir16","swir22","lwir11")
S30_BANDS=("blue","green","red","nir08","nir08a","rededge05","rededge06","rededge07","swir16","swir22")
FEATURE_NAMES=("blue","green","red","nir08","swir16","swir22","ndvi","savi","evi2","ndmi","rededge06")

def _ratio(a,b):
    out=np.full(a.shape,np.nan,dtype=np.float32)
    ok=np.isfinite(a)&np.isfinite(b)&(np.abs(b)>1e-6)
    out[ok]=a[ok]/b[ok]
    return out

def _qa_invalid(raw_fmask):
    qa=np.where(np.isfinite(raw_fmask),raw_fmask,255).astype(np.uint8)
    return ((qa==255)|(((qa>>1)&1)!=0)|(((qa>>2)&1)!=0)|
            (((qa>>3)&1)!=0)|(((qa>>5)&1)!=0)|(((qa>>4)&1)!=0))

def extract_hls_pixel_chunk(zarr_root,*,roi_mask,pixel_indices=None):
    """Return collapsed HLS features [date,pixel,feature] and masks.

    Assumes groups L30/S30; data [time,band,y,x], fmask [time,y,x], time
    coordinate, and floating reflectance already sr_scaled. Same-day L30/S30
    observations are fused per pixel/feature using a valid-value mean (the
    median for two values), preventing duplicate temporal steps. L30 thermal
    brightness temperature is not used as LST. S30 rededge06 is optional.
    """
    roi=np.asarray(roi_mask,dtype=bool)
    if roi.ndim!=2 or not roi.any(): raise ValueError("roi_mask must be a non-empty 2-D boolean mask")
    flat=np.flatnonzero(roi.ravel()) if pixel_indices is None else np.asarray(pixel_indices,dtype=int)
    if flat.ndim!=1 or flat.size==0 or np.any(flat<0) or np.any(flat>=roi.size):
        raise ValueError("pixel_indices must be a non-empty valid flattened index array")
    if not np.all(roi.ravel()[flat]): raise ValueError("pixel_indices must refer only to ROI pixels")
    yx=roi.shape; sensor_scenes=[]
    for sensor,bands in (("L30",L30_BANDS),("S30",S30_BANDS)):
        if sensor not in zarr_root: raise ValueError(f"missing {sensor} group")
        group=zarr_root[sensor]
        for key in ("data","fmask","time"):
            if key not in group: raise ValueError(f"{sensor} missing {key}")
        data=group["data"]; qa=group["fmask"]; shape=tuple(data.shape); qshape=tuple(qa.shape)
        if len(shape)!=4 or shape[1]!=len(bands) or shape[2:]!=yx:
            raise ValueError(f"{sensor}/data must be [time,{len(bands)},{yx[0]},{yx[1]}], got {shape}")
        if qshape!=(shape[0],*yx): raise ValueError(f"{sensor}/fmask shape mismatch: {qshape}")
        times=np.asarray(group["time"][:]).astype("datetime64[D]")
        if times.shape!=(shape[0],) or np.isnat(times).any(): raise ValueError(f"{sensor} time axis invalid")
        if np.any(np.diff(times).astype("timedelta64[D]").astype(int)<=0):
            raise ValueError(f"{sensor} dates must be strictly increasing and unique")
        for i,date in enumerate(times):
            valid_qa=~_qa_invalid(np.asarray(qa[i])) & roi
            raw=np.asarray(data[i])
            if not np.issubdtype(raw.dtype,np.floating):
                raise ValueError(f"{sensor}/data must be floating sr_scaled reflectance; no implicit scaling")
            by={name:raw[j].ravel()[flat].astype(np.float32) for j,name in enumerate(bands)}
            common={name:np.isfinite(by[name])&valid_qa.ravel()[flat] for name in
                    ("blue","green","red","nir08","swir16","swir22")}
            feat=np.full((flat.size,len(FEATURE_NAMES)),np.nan,dtype=np.float32)
            mask=np.zeros_like(feat,dtype=bool)
            for j,name in enumerate(FEATURE_NAMES[:6]):
                if name in by:
                    feat[:,j]=by[name]; mask[:,j]=common[name]
            red,nir,swir=by["red"],by["nir08"],by["swir16"]
            core=common["red"]&common["nir08"]&common["swir16"]
            vals=(_ratio(nir-red,nir+red),1.5*_ratio(nir-red,nir+red+.5),
                  2.5*_ratio(nir-red,nir+2.4*red+1.),_ratio(nir-swir,nir+swir))
            for j,val in enumerate(vals,start=6):
                feat[:,j]=val; mask[:,j]=core&np.isfinite(val)
            if sensor=="S30" and "rededge06" in by:
                feat[:,-1]=by["rededge06"]
                mask[:,-1]=np.isfinite(by["rededge06"])&valid_qa.ravel()[flat]
            sensor_scenes.append((date,feat,mask,sensor))
    if not sensor_scenes: raise ValueError("no HLS scenes available")
    dates=np.unique(np.asarray([x[0] for x in sensor_scenes],dtype="datetime64[D]"))
    features=np.full((len(dates),flat.size,len(FEATURE_NAMES)),np.nan,dtype=np.float32)
    masks=np.zeros_like(features,dtype=bool)
    for ti,date in enumerate(dates):
        same=[x for x in sensor_scenes if x[0]==date]
        stack=np.stack([np.where(m,f,0.) for _,f,m,_ in same],axis=0)
        count=np.stack([m for _,_,m,_ in same],axis=0).sum(axis=0)
        med=np.divide(stack.sum(axis=0),count,out=np.full_like(stack[0],np.nan),where=count>0)
        features[ti]=med; masks[ti]=count>0
    return {"dates":dates,"features":features,"feature_mask":masks,
            "feature_names":FEATURE_NAMES,"pixel_indices":flat,
            "claim_boundary":"HLS Zarr read-only extractor; requires externally verified ROI mask; no APAR/fAPAR, LST or stress retrieval"}
