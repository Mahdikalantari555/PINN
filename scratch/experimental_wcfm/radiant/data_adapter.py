"""Read-only adapters for standardized HLS zarr arrays and optional S1 tokens."""
from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np
from .data import TokenBatch,validate_token_batch
from .solar import solar_angles_noaa


REQUIRED_WEATHER=("Rs","Tmin","Tmax","Tmean","P","ET0","u2")

def _dates(values):
    out=[]
    for v in values:
        try: out.append(np.datetime_as_string(np.datetime64(v,"D"),unit="D"))
        except Exception: out.append(str(v)[:10])
    return np.asarray(out,dtype="U10")


def token_batch_from_hls_zarr(path,group_name,pixel_yx,*,band_names,daily_dates,weather,
                               weather_units,weather_provenance,utc_hours,latitude_deg,longitude_deg,
                               archive_sha256,manifest_verified=False,pixel_masked=False):
    """Build one pixel sequence from read-only HLS arrays.

    Required group contract: `data[time,band,y,x]`, `fmask[time,y,x]`, time and
    band coordinate arrays. Pixel indices MUST already pass the farm geometry/
    erosion mask; this adapter refuses implicit ROI assignment. HLS reflectance
    is expected pre-scaled to dimensionless values. lwir11 is prohibited here.
    """
    if not manifest_verified or len(archive_sha256)!=64: raise ValueError("verified archive manifest/hash required")
    if not pixel_masked: raise ValueError("pass a farm-masked/eroded pixel only")
    if "lwir11" in {str(x).lower() for x in band_names}: raise ValueError("lwir11 is TOA BT and not an optical reflectance band")
    try: import zarr
    except ImportError as exc: raise RuntimeError("zarr is required for HLS zarr ingestion") from exc
    root=zarr.open_group(str(path),mode="r")
    if group_name not in root: raise KeyError(f"missing sensor group {group_name!r}")
    grp=root[group_name]
    for key in ("data","fmask"):
        if key not in grp: raise KeyError(f"missing {group_name}/{key}")
    data=grp["data"]; fmask=grp["fmask"]
    dims=data.attrs.get("_ARRAY_DIMENSIONS")
    if dims is not None and list(dims)!=["time","band","y","x"]: raise ValueError("HLS data dimensions must be time,band,y,x")
    times=_dates(grp["time"][:] if "time" in grp else root["time"][:])
    scene_key="item_id" if "item_id" in grp else ("scene_id" if "scene_id" in grp else None)
    if scene_key is None: raise ValueError("scene/item identifiers are required for acquisition provenance")
    raw_scenes=np.asarray(grp[scene_key][:]).astype("U128")
    if raw_scenes.shape!=(len(times),) or np.any(raw_scenes==""): raise ValueError("scene identifiers must align with HLS times")
    bands=tuple(str(v).lower() for v in (grp["bands"][:] if "bands" in grp else grp.attrs.get("bands",[])))
    requested=tuple(str(x).lower() for x in band_names)
    if not bands or any(b not in bands for b in requested): raise ValueError("requested band names absent from zarr coordinate")
    bi=[bands.index(b) for b in requested]
    y,x=map(int,pixel_yx)
    if not (0<=y<data.shape[2] and 0<=x<data.shape[3]): raise IndexError("pixel outside zarr grid")
    refl=np.asarray(data[:,bi,y,x],dtype=np.float32).T
    qa_source=np.asarray(fmask[:,y,x])
    if not np.isfinite(qa_source).all() or np.any((qa_source<0)|(qa_source>255)) or np.any(qa_source!=np.floor(qa_source)):
        raise ValueError("fmask must contain finite uint8-compatible bit fields")
    qa_raw=qa_source.astype(np.uint8)
    if refl.shape!=(len(times),len(requested)) or qa_raw.shape!=(len(times),): raise ValueError("unexpected HLS array shape")
    good=qa_raw!=255  # only nodata is removed; cloud/shadow observations remain.
    refl=refl[good]; times=times[good]; qa_raw=qa_raw[good]; scene_ids=raw_scenes[good]
    if not np.isfinite(refl).all() or np.any((refl<-.2)|(refl>1.5)):
        raise ValueError("HLS data do not look like pre-scaled reflectance; verify archive scale metadata")
    daily_dates=_dates(daily_dates); date_to_idx={d:i for i,d in enumerate(daily_dates)}
    if len(set(daily_dates))!=len(daily_dates) or len(daily_dates)<2: raise ValueError("daily weather dates must be unique and continuous")
    if any(t not in date_to_idx for t in times): raise ValueError("HLS acquisition date outside daily forcing")
    w=np.stack([np.asarray(weather[k],dtype=np.float32) for k in REQUIRED_WEATHER],axis=-1)
    if w.shape!=(len(daily_dates),7) or not np.isfinite(w).all(): raise ValueError("complete finite 7-driver weather grid required")
    if tuple(weather_units.get(k) for k in REQUIRED_WEATHER)!=("MJ m-2 d-1","degC","degC","degC","mm d-1","mm d-1","m s-1"):
        raise ValueError("weather units/provenance contract mismatch")
    wp=dict(weather_provenance or {})
    w_hash=hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest()
    if not wp.get("source") or wp.get("sha256")!=w_hash or not wp.get("et0_method"):
        raise ValueError("weather source, exact array SHA-256 and ET0 method provenance are required")
    if wp.get("coverage_start")!=str(daily_dates[0]) or wp.get("coverage_end")!=str(daily_dates[-1]):
        raise ValueError("weather provenance coverage must exactly match the supplied daily grid")
    raw_dates=_dates(grp["time"][:] if "time" in grp else root["time"][:])
    if len(utc_hours)==len(raw_dates): utc_hours=np.asarray(utc_hours)[good]
    if len(utc_hours)!=len(times): raise ValueError("utc_hours must align with original or non-nodata acquisitions")
    doy=np.array([int(np.datetime64(t).astype("datetime64[D]").astype(int)%365)+1 for t in times])
    sun,az=solar_angles_noaa(doy,np.asarray(utc_hours,float),latitude_deg,longitude_deg)
    n=len(times); sid=0 if group_name.upper()=="L30" else 1
    qa=np.stack([((qa_raw>>bit)&1).astype(np.float32) for bit in range(8)],axis=-1)
    batch=TokenBatch(refl[None],np.full((1,n),sid),np.array([[date_to_idx[t] for t in times]]),qa[None],
        np.ones((1,n,len(requested)),bool),np.ones((1,n),bool),w[None],np.ones((1,*w.shape),bool),dict(weather_units),
        pixel_id=np.asarray([f"{group_name}:{y}:{x}"]),scene_id=scene_ids[None],
        sun_zenith_deg=np.asarray(sun,dtype=np.float32)[None],view_zenith_deg=np.zeros((1,n),np.float32),
        relative_azimuth_deg=np.asarray(az,dtype=np.float32)[None],
        metadata={"reflectance_unit":"1","source_zarr":str(path),"archive_sha256":archive_sha256,
                  "sensor":group_name,"pixel_yx":[y,x],"daily_dates":daily_dates.tolist(),
                  "weather_provenance":wp,"weather_array_sha256":w_hash,"fmask_nodata_removed":True,
                  "cloud_pixels_retained":True,"qa_schema":["cirrus","cloud","adjacent","shadow","snow","water","reserved6","reserved7"],
                  "column_names":list(requested)})
    return validate_token_batch(batch)


def merge_s1_tokens(optical:TokenBatch,dates,vv_vh_db,incidence_deg,*,source_sha256):
    """Append provenance-declared S1 acquisition tokens, converting dB to linear power."""
    validate_token_batch(optical)
    if optical.reflectance.shape[0]!=1: raise ValueError("merge_s1_tokens currently accepts one pixel sequence")
    if len(source_sha256)!=64: raise ValueError("S1 source hash required")
    d=_dates(dates); vv=np.asarray(vv_vh_db,dtype=float); inc=np.asarray(incidence_deg,dtype=float)
    if vv.shape!=(len(d),2) or inc.shape!=(len(d),) or not np.isfinite(vv).all() or not np.isfinite(inc).all():
        raise ValueError("S1 arrays/date/angle shape mismatch or non-finite")
    daily_dates=np.asarray(optical.metadata.get("daily_dates",[])) if optical.metadata else np.array([])
    # Reconstruct daily date mapping from explicit supplied metadata; refuse day-index guessing.
    if not len(daily_dates): raise ValueError("optical token metadata must include daily_dates before S1 alignment")
    dd=_dates(daily_dates); index={day:i for i,day in enumerate(dd)}
    if any(day not in index for day in d): raise ValueError("S1 dates outside weather forcing")
    linear=np.power(10.0,vv/10.0).astype(np.float32)
    if np.any(linear<=0): raise ValueError("S1 linear power must be positive")
    nopt=optical.reflectance.shape[1]; k=optical.reflectance.shape[-1]; q=optical.qa.shape[-1]
    refl=np.concatenate((optical.reflectance,np.zeros((1,len(d),k),np.float32)),axis=1)
    rm=np.concatenate((optical.reflectance_mask,np.zeros((1,len(d),k),bool)),axis=1)
    sid=np.concatenate((optical.sensor_id,np.full((1,len(d)),2,np.int64)),axis=1)
    day=np.concatenate((optical.day_index,np.array([[index[x] for x in d]],np.int64)),axis=1)
    qa=np.concatenate((optical.qa,np.zeros((1,len(d),q),np.float32)),axis=1)
    token=np.concatenate((optical.token_mask,np.ones((1,len(d)),bool)),axis=1)
    sarr=np.full((1,nopt+len(d),2),np.nan,np.float32); sm=np.zeros((1,nopt+len(d)),bool)
    sarr[0,nopt:]=linear; sm[0,nopt:]=True
    # Non-S1 placeholder angles are never used in the SAR loss; preserve their validity separately in metadata.
    incall=np.full((1,nopt+len(d)),40.,np.float32); incall[0,nopt:]=inc
    zen=np.concatenate((optical.sun_zenith_deg,np.zeros((1,len(d)),np.float32)),axis=1)
    view=np.concatenate((optical.view_zenith_deg,np.zeros((1,len(d)),np.float32)),axis=1)
    az=np.concatenate((optical.relative_azimuth_deg,np.zeros((1,len(d)),np.float32)),axis=1)
    meta=dict(optical.metadata or {}); meta.update({"s1_source_sha256":source_sha256,"s1_unit":"linear_power",
        "s1_db_to_linear":"10**(dB/10)","column_names":list(meta.get("column_names",[]))+["s1_vv","s1_vh"]})
    batch=TokenBatch(refl,sid,day,qa,rm,token,optical.weather,optical.weather_mask,optical.weather_units,
        s1_vv_vh=sarr,s1_mask=sm,incidence_deg=incall,sun_zenith_deg=zen,view_zenith_deg=view,
        relative_azimuth_deg=az,metadata=meta)
    return validate_token_batch(batch,require_s1=True,require_incidence=True)
