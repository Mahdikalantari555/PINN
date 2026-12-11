"""Sentinel-1 RTC gamma-nought pixel-chunk adapter.

Consumes already co-registered arrays, not raw GRD. The local archive's
metadata is not yet verified, so units, scale, offset and NoData are mandatory.
"""
from __future__ import annotations
import numpy as np

S1_FEATURE_NAMES=("vv_gamma0_linear","vh_gamma0_linear","vv_db","vh_db","vv_minus_vh_db","vv_div_vh_linear")

def extract_s1_pixel_chunk(*,dates,vv,vh,quality_mask,roi_mask,pixel_indices=None,
                           units,scale_factor,add_offset,nodata=-32768.):
    """Return [date,pixel,feature] RTC features after explicit metadata checks.

    units must be gamma0_linear. Inputs must already be resampled/co-registered
    to the HLS/ROI grid. quality_mask=True means valid (not layover/shadow/invalid).
    No resampling, calibration or GRD conversion occurs here.
    """
    if units!="gamma0_linear": raise ValueError("S1 input must be linear Gamma-nought; dB/raw GRD is not accepted")
    if not np.isfinite(scale_factor) or scale_factor<=0 or not np.isfinite(add_offset):
        raise ValueError("explicit positive scale_factor and finite add_offset are required")
    d=np.asarray(dates,dtype="datetime64[D]")
    if d.ndim!=1 or d.size==0 or np.isnat(d).any() or np.any(np.diff(d).astype("timedelta64[D]").astype(int)<=0):
        raise ValueError("S1 dates must be non-empty, strictly increasing and unique")
    roi=np.asarray(roi_mask,dtype=bool)
    if roi.ndim!=2 or not roi.any(): raise ValueError("roi_mask must be non-empty 2-D boolean mask")
    raw_vv=np.asarray(vv); raw_vh=np.asarray(vh); qa=np.asarray(quality_mask,dtype=bool)
    expected=(len(d),*roi.shape)
    if raw_vv.shape!=expected or raw_vh.shape!=expected or qa.shape!=expected:
        raise ValueError(f"VV, VH and quality_mask must have shape {expected}")
    if not np.issubdtype(raw_vv.dtype,np.floating) or not np.issubdtype(raw_vh.dtype,np.floating):
        raise ValueError("S1 RTC arrays must be floating point; integer DN is not accepted")
    flat=np.flatnonzero(roi.ravel()) if pixel_indices is None else np.asarray(pixel_indices,dtype=int)
    if flat.ndim!=1 or flat.size==0 or np.any(flat<0) or np.any(flat>=roi.size) or not np.all(roi.ravel()[flat]):
        raise ValueError("pixel_indices must be valid flattened ROI indices")
    rv=raw_vv.reshape(len(d),-1)[:,flat].astype(np.float32)
    rh=raw_vh.reshape(len(d),-1)[:,flat].astype(np.float32)
    q=qa.reshape(len(d),-1)[:,flat]&roi.ravel()[flat][None,:]
    valid=q&np.isfinite(rv)&np.isfinite(rh)&(rv!=nodata)&(rh!=nodata)
    vv_lin=rv*scale_factor+add_offset; vh_lin=rh*scale_factor+add_offset
    valid &= (vv_lin>0)&(vh_lin>0)
    vv_db=np.full_like(vv_lin,np.nan); vh_db=np.full_like(vh_lin,np.nan)
    vv_db[valid]=10*np.log10(vv_lin[valid]); vh_db[valid]=10*np.log10(vh_lin[valid])
    features=np.stack([vv_lin,vh_lin,vv_db,vh_db,vv_db-vh_db,vv_lin/vh_lin],axis=-1).astype(np.float32)
    mask=np.repeat(valid[:,:,None],len(S1_FEATURE_NAMES),axis=-1)
    features[~mask]=np.nan
    return {"dates":d,"features":features,"feature_mask":mask,
            "feature_names":S1_FEATURE_NAMES,"pixel_indices":flat,
            "claim_boundary":"linear Gamma-nought RTC array adapter only; no file reading, resampling, terrain correction or stress attribution"}
