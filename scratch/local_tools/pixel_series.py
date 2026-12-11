#!/usr/bin/env python
"""Extract read-only, per-pixel HLS NDVI/EVI2 cubes for phenology-aligned baselines."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

CALIBRATION_MIN_PAIRS = 500
CALIBRATION_MIN_DUAL_DATES = 5
CALIBRATION_SLOPE_BOUNDS = (0.5, 1.5)
CALIBRATION_MAX_RMSE = 0.05

try:
    from .common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                         atomic_savez_compressed, evi2, field_mask, git_sha, load_roi, open_zarr, qa_invalid,
                         sha256_file, utc_now, validate_zarr_grid, write_json)
except ImportError:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                        atomic_savez_compressed, evi2, field_mask, git_sha, load_roi, open_zarr, qa_invalid,
                        sha256_file, utc_now, validate_zarr_grid, write_json)


def _dates(values, sensor):
    import pandas as pd
    out=pd.to_datetime(values).to_numpy(dtype="datetime64[D]")
    if len(out)==0 or np.isnat(out).any() or np.any(np.diff(out).astype("timedelta64[D]").astype(int)<=0):
        raise ValueError(f"{sensor}: empty, invalid, duplicate, or unordered date axis")
    return out


def _robust_affine(source,target,*,min_pairs=CALIBRATION_MIN_PAIRS,max_iter=6):
    """Fit target ~= slope*source + intercept using training-only Huber IRLS."""
    x=np.asarray(source,float).ravel(); y=np.asarray(target,float).ravel()
    valid=np.isfinite(x)&np.isfinite(y)
    x=x[valid]; y=y[valid]
    if len(x)<min_pairs:
        return {"status":"insufficient_pairs","n_pairs":int(len(x))}
    X=np.column_stack((x,np.ones_like(x)))
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    for _ in range(max_iter):
        residual=y-X@beta
        center=float(np.median(residual))
        scale=1.4826*float(np.median(np.abs(residual-center)))
        if not np.isfinite(scale) or scale<1e-8: break
        u=np.abs(residual-center)/(1.345*scale)
        weights=np.ones_like(u)
        tail=u>1.0
        weights[tail]=1.0/u[tail]
        lhs=X.T@(weights[:,None]*X)
        rhs=X.T@(weights*y)
        beta=np.linalg.solve(lhs+np.eye(2)*1e-10,rhs)
    residual=y-X@beta
    rmse=float(np.sqrt(np.mean(residual**2)))
    mae=float(np.mean(np.abs(residual)))
    bias=float(np.mean(residual))
    slope,intercept=map(float,beta)
    metrics={"slope":slope,"intercept":intercept,"n_pairs":int(len(x)),
             "rmse":rmse,"mae":mae,"bias":bias}
    if not (CALIBRATION_SLOPE_BOUNDS[0]<=slope<=CALIBRATION_SLOPE_BOUNDS[1]):
        return {"status":"rejected_slope",**metrics}
    if not np.isfinite(rmse) or rmse>CALIBRATION_MAX_RMSE:
        return {"status":"rejected_rmse",**metrics}
    return {"status":"accepted",**metrics}


def extract_field_pixel_cube(z, geometry, *, erode_m=60.0, min_valid_observations=8,
                             grid_shape=None, reflectance_scale=1.0,
                             calibration_end_date="2025-01-01",min_calibration_pairs=CALIBRATION_MIN_PAIRS,
                             min_calibration_dates=CALIBRATION_MIN_DUAL_DATES):
    """Extract pixel indices after training-period S30-to-L30 red/NIR harmonization.

    S30 is mapped to the L30 reflectance domain using same-day, same-pixel clear
    observations strictly before calibration_end_date. If support is insufficient
    or the affine fit is implausible, S30 is excluded rather than silently blended.
    """
    if reflectance_scale<=0 or not np.isfinite(reflectance_scale):
        raise ValueError("reflectance scale must be finite and positive")
    cutoff=np.datetime64(calibration_end_date,"D")
    if np.isnat(cutoff): raise ValueError("calibration_end_date must be a valid date")
    if min_calibration_pairs<20: raise ValueError("min_calibration_pairs must be >= 20")
    if min_calibration_dates<1: raise ValueError("min_calibration_dates must be >= 1")
    if grid_shape is None: grid_shape=validate_zarr_grid(z)
    mask=field_mask(geometry,erode_m=erode_m,shape=grid_shape)
    rr,cc=np.where(mask)
    if len(rr)<9: raise ValueError("fewer than nine field pixels remain after erosion")

    sensor_records={}
    all_dates=[]
    for sensor,bands in (("L30",L30_BANDS),("S30",S30_BANDS)):
        if sensor not in z: raise ValueError(f"Zarr missing {sensor}")
        group=z[sensor]; data=group["data"]; fmask=group["fmask"]
        for band in ("red","nir08"):
            if band not in bands: raise ValueError(f"{sensor} missing required band {band}")
        dates=_dates(group["time"][:],sensor)
        if data.shape[0]!=len(dates) or fmask.shape[0]!=len(dates):
            raise ValueError(f"{sensor}: date/data/Fmask lengths differ")
        sensor_records[sensor]={"data":data,"fmask":fmask,"dates":dates,
                                "red_idx":bands.index("red"),"nir_idx":bands.index("nir08")}
        all_dates.extend(dates.tolist())

    dates=np.array(sorted(set(all_dates)),dtype="datetime64[D]")
    date_index={d:i for i,d in enumerate(dates)}
    shape=(len(dates),len(rr))
    obs={}
    for sensor,rec in sensor_records.items():
        red=np.full(shape,np.nan,dtype=np.float32)
        nir=np.full(shape,np.nan,dtype=np.float32)
        valid=np.zeros(shape,dtype=bool)
        for ti,day in enumerate(rec["dates"]):
            di=date_index[day]
            r=np.asarray(rec["data"][ti,rec["red_idx"],:,:],dtype=np.float32)[rr,cc]*reflectance_scale
            n=np.asarray(rec["data"][ti,rec["nir_idx"],:,:],dtype=np.float32)[rr,cc]*reflectance_scale
            qa=np.asarray(rec["fmask"][ti,:,:])[rr,cc]
            good=(~qa_invalid(qa,include_water=True)&np.isfinite(r)&np.isfinite(n)&
                  (r>0)&(n>0)&(r<2)&(n<2))
            red[di,good]=r[good]; nir[di,good]=n[good]; valid[di,good]=True
        obs[sensor]={"red":red,"nir":nir,"valid":valid}

    # Estimate sensor transfer on pre-test same-day pixel pairs only. No held-out
    # acquisition contributes to the calibration coefficients.
    common=np.intersect1d(sensor_records["L30"]["dates"],sensor_records["S30"]["dates"])
    train_common=common[common<cutoff]
    l30_map={d:i for i,d in enumerate(dates)}
    calibration={}
    for band in ("red","nir"):
        src=[]; dst=[]
        for day in train_common:
            i=l30_map[day]
            valid=obs["L30"]["valid"][i]&obs["S30"]["valid"][i]
            if valid.any():
                src.append(obs["S30"][band][i,valid])
                dst.append(obs["L30"][band][i,valid])
        pair_count=int(sum(len(part) for part in src))
        if len(train_common)<min_calibration_dates:
            fit={"status":"insufficient_dates","n_pairs":pair_count,"n_dates":int(len(train_common))}
        elif src:
            fit=_robust_affine(np.concatenate(src),np.concatenate(dst),min_pairs=min_calibration_pairs)
            fit["n_dates"]=int(len(train_common))
        else:
            fit={"status":"insufficient_pairs","n_pairs":0,"n_dates":int(len(train_common))}
        calibration[band]=fit

    seasonal_residuals={}
    for band in ("red","nir"):
        fit=calibration[band]
        by_year={}
        if "slope" in fit:
            for day in train_common:
                i=l30_map[day]
                valid=obs["L30"]["valid"][i]&obs["S30"]["valid"][i]
                if not valid.any(): continue
                residual=(fit["slope"]*obs["S30"][band][i,valid]+fit["intercept"]-
                          obs["L30"][band][i,valid])
                year=str(day)[:4]
                by_year.setdefault(year,[]).append(np.asarray(residual,float))
        seasonal_residuals[band]={}
        for year,parts in by_year.items():
            values=np.concatenate(parts)
            seasonal_residuals[band][year]={"n_pairs":int(len(values)),
                "bias":float(np.mean(values)),"mae":float(np.mean(np.abs(values))),
                "rmse":float(np.sqrt(np.mean(values**2)))}

    s30_enabled=all(calibration[b]["status"]=="accepted" for b in ("red","nir"))
    if s30_enabled:
        for band in ("red","nir"):
            fit=calibration[band]
            values=obs["S30"][band]
            valid=obs["S30"]["valid"]
            values[valid]=fit["slope"]*values[valid]+fit["intercept"]
        transformed_valid=obs["S30"]["valid"]
        transformed=(obs["S30"]["red"]>0)&(obs["S30"]["nir"]>0)&(obs["S30"]["red"]<2)&(obs["S30"]["nir"]<2)
        obs["S30"]["valid"]=transformed_valid&transformed
    else:
        # Keep only L30 dates when S30 cannot be harmonized. Retaining S30-only
        # empty dates would distort cadence and dilute the WISE momentum window.
        l30_indices=np.array([l30_map[d] for d in sensor_records["L30"]["dates"]],dtype=int)
        obs["L30"]={key:value[l30_indices] for key,value in obs["L30"].items()}
        dates=sensor_records["L30"]["dates"].copy()
        shape=(len(dates),len(rr))
        obs.pop("S30")

    ndvi_sum=np.zeros(shape,dtype=np.float64); evi2_sum=np.zeros(shape,dtype=np.float64)
    counts=np.zeros(shape,dtype=np.uint8)
    for sensor,rec in obs.items():
        valid=rec["valid"]
        red=rec["red"]; nir=rec["nir"]
        den=nir+red
        good=valid&np.isfinite(red)&np.isfinite(nir)&(np.abs(den)>1e-9)
        nd=np.full(shape,np.nan,dtype=np.float32); ev=np.full(shape,np.nan,dtype=np.float32)
        nd[good]=(nir[good]-red[good])/den[good]
        ev[good]=evi2(red[good],nir[good])
        good&=np.isfinite(nd)&np.isfinite(ev)
        ndvi_sum[good]+=nd[good]; evi2_sum[good]+=ev[good]
        counts[good]+=1

    valid_counts=np.sum(counts>0,axis=0)
    keep=valid_counts>=int(min_valid_observations)
    observed_dates=dates[np.any(counts>0,axis=1)]
    gap_days=np.diff(observed_dates.astype("datetime64[D]").astype(int))
    cadence={"median_revisit_days":float(np.median(gap_days)) if len(gap_days) else None,
             "p90_revisit_days":float(np.percentile(gap_days,90)) if len(gap_days) else None,
             "max_revisit_days":int(np.max(gap_days)) if len(gap_days) else None,
             "fraction_gaps_over_45d":float(np.mean(gap_days>45)) if len(gap_days) else None,
             "n_dates_with_valid_pixels":int(len(observed_dates))}
    if int(keep.sum())<9:
        raise ValueError(f"only {int(keep.sum())} pixels have >= {min_valid_observations} valid observations")
    ndvi=np.divide(ndvi_sum,counts,out=np.full(shape,np.nan),where=counts>0).astype(np.float32)[:,keep]
    ev=np.divide(evi2_sum,counts,out=np.full(shape,np.nan),where=counts>0).astype(np.float32)[:,keep]
    rc=np.column_stack((rr[keep],cc[keep])).astype(np.int16)
    return {"dates":dates.astype("datetime64[D]").astype(str),"pixel_rc":rc,
            "pixel_id":(rc[:,0].astype(np.int32)*grid_shape[1]+rc[:,1]),
            "ndvi":ndvi,"evi2":ev,"valid_count":counts[:,keep],
            "metadata":{"n_pixels_roi":int(len(rr)),"n_pixels_retained":int(keep.sum()),
                "n_dates":int(len(dates)),"cadence":cadence,
                "valid_observations_per_pixel":{"q05":float(np.percentile(valid_counts[keep],5)),
                    "median":float(np.median(valid_counts[keep])),"q95":float(np.percentile(valid_counts[keep],95))},
                "sensor_date_counts":{s:int(len(v["dates"])) for s,v in sensor_records.items()},
                "sensor_harmonization":{"reference":"L30","calibration_cutoff":str(cutoff),
                    "s30_enabled":bool(s30_enabled),"fits":calibration,
                    "n_training_dual_dates":int(len(train_common)),
                    "seasonal_residuals_by_year":seasonal_residuals,
                    "method":"same-day same-pixel Huber affine S30-to-L30 fit on training dates only",
                    "min_pairs":int(min_calibration_pairs),"min_dual_dates":int(min_calibration_dates),
                    "slope_bounds":list(CALIBRATION_SLOPE_BOUNDS),
                    "max_rmse":CALIBRATION_MAX_RMSE,
                    "fallback":"exclude S30 when either band fit lacks support or fails plausibility"},
                "erode_m":float(erode_m),"reflectance_scale":float(reflectance_scale),
                "index_definition":"NDVI=(NIR-RED)/(NIR+RED); EVI2=2.5*(NIR-RED)/(NIR+2.4*RED+1)",
                "same_day_sensor_merge":"arithmetic mean after training-only S30-to-L30 red/NIR harmonization",
                "qa":"exclude Fmask fill, cloud, cloud-adjacent, shadow, snow and water",
                "grid_shape":list(grid_shape)}}

def build(zarr_path,roi_path,out_dir,*,fields=None,erode_m=60.0,min_valid_observations=8,
          reflectance_scale=1.0,calibration_end_date="2025-01-01",
          min_calibration_pairs=CALIBRATION_MIN_PAIRS,
          min_calibration_dates=CALIBRATION_MIN_DUAL_DATES):
    z=open_zarr(zarr_path); grid=validate_zarr_grid(z); roi=load_roi(roi_path)
    if fields is not None:
        wanted={int(x) for x in fields}
        roi=roi[roi["OGC_FID"].astype(int).isin(wanted)]
    if roi.empty: raise ValueError("no requested ROI fields found")
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for _,row in roi.iterrows():
        fid=int(row["OGC_FID"])
        cube=extract_field_pixel_cube(z,row.geometry,erode_m=erode_m,
                                      min_valid_observations=min_valid_observations,
                                      grid_shape=grid,reflectance_scale=reflectance_scale,
                                      calibration_end_date=calibration_end_date,
                                      min_calibration_pairs=min_calibration_pairs,
                                      min_calibration_dates=min_calibration_dates)
        path=out/f"field_{fid}_pixels.npz"
        atomic_savez_compressed(path,dates=cube["dates"],pixel_rc=cube["pixel_rc"],
                            pixel_id=cube["pixel_id"],ndvi=cube["ndvi"],evi2=cube["evi2"],
                            valid_count=cube["valid_count"])
        records.append({"field":fid,"file":path.name,"sha256":sha256_file(path),**cube["metadata"]})
        print(f"[pixels] field {fid}: {cube['metadata']['n_pixels_retained']} pixels × {cube['metadata']['n_dates']} dates")
    manifest={"created_utc":utc_now(),"git_sha":git_sha(),"zarr":str(zarr_path),
              "roi":str(roi_path),"roi_sha256":sha256_file(roi_path),
              "grid":{"shape":list(grid),"crs":"EPSG:32639",
                      "transform":[30.0,0.0,237678.54041693156,0.0,-30.0,3435895.7293585395]},
              "fields":records,"read_only":True,
              "claim_level":"pixel-level optical inputs only; no verified emergence, stress labels, or anomaly claims"}
    write_json(out/"pixel_series_manifest.json",manifest)
    return manifest


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zarr",default=DEFAULT_ZARR); ap.add_argument("--roi",default=DEFAULT_ROI)
    ap.add_argument("--out-dir",default=str(DEFAULT_OUT/"pixel_series"))
    ap.add_argument("--fields",default=None); ap.add_argument("--erode-m",type=float,default=60.0)
    ap.add_argument("--min-valid-observations",type=int,default=8)
    ap.add_argument("--reflectance-scale",type=float,default=1.0)
    args=ap.parse_args(argv)
    fields=None if not args.fields else [int(x) for x in args.fields.split(",")]
    try:
        result=build(args.zarr,args.roi,args.out_dir,fields=fields,erode_m=args.erode_m,
                     min_valid_observations=args.min_valid_observations,
                     reflectance_scale=args.reflectance_scale)
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}",file=sys.stderr); return 2
    print(json.dumps({"fields":len(result["fields"]),"manifest":str(Path(args.out_dir)/"pixel_series_manifest.json")},indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
