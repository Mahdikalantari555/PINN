#!/usr/bin/env python
"""Extract read-only, per-pixel HLS NDVI/EVI2 cubes for phenology-aligned baselines."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

try:
    from .common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                         evi2, field_mask, git_sha, load_roi, open_zarr, qa_invalid,
                         sha256_file, utc_now, validate_zarr_grid, write_json)
except ImportError:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                        evi2, field_mask, git_sha, load_roi, open_zarr, qa_invalid,
                        sha256_file, utc_now, validate_zarr_grid, write_json)


def _dates(values, sensor):
    import pandas as pd
    out=pd.to_datetime(values).to_numpy(dtype="datetime64[D]")
    if len(out)==0 or np.isnat(out).any() or np.any(np.diff(out).astype("timedelta64[D]").astype(int)<=0):
        raise ValueError(f"{sensor}: empty, invalid, duplicate, or unordered date axis")
    return out


def extract_field_pixel_cube(z, geometry, *, erode_m=60.0, min_valid_observations=8,
                             grid_shape=None, reflectance_scale=1.0):
    """Return one field's [date,pixel] NDVI/EVI2 cube, combining same-day sensors.

    The reflectance scale is explicit and recorded; default 1.0 matches the current
    field-timeseries implementation. QA-invalid pixels are excluded before indices.
    """
    if reflectance_scale<=0 or not np.isfinite(reflectance_scale):
        raise ValueError("reflectance_scale must be finite and positive")
    if grid_shape is None:
        grid_shape=validate_zarr_grid(z)
    mask=field_mask(geometry,erode_m=erode_m,shape=grid_shape)
    rr,cc=np.where(mask)
    if len(rr)<9: raise ValueError("fewer than nine field pixels remain after erosion")
    all_dates=[]
    sensor_records={}
    for sensor,bands in (("L30",L30_BANDS),("S30",S30_BANDS)):
        if sensor not in z: raise ValueError(f"Zarr missing {sensor}")
        group=z[sensor]
        data=group["data"]; fmask=group["fmask"]
        required=("red","nir08")
        missing=[b for b in required if b not in bands]
        if missing: raise ValueError(f"{sensor} missing required bands {missing}")
        dates=_dates(group["time"][:],sensor)
        if data.shape[0]!=len(dates) or fmask.shape[0]!=len(dates):
            raise ValueError(f"{sensor}: date/data/Fmask lengths differ")
        sensor_records[sensor]=(data,fmask,dates,bands.index("red"),bands.index("nir08"))
        all_dates.extend(dates.tolist())
    dates=np.array(sorted(set(all_dates)),dtype="datetime64[D]")
    date_index={d:i for i,d in enumerate(dates)}
    shape=(len(dates),len(rr))
    ndvi_sum=np.zeros(shape,dtype=np.float64); evi2_sum=np.zeros(shape,dtype=np.float64)
    counts=np.zeros(shape,dtype=np.uint8)
    for sensor,(data,fmask,sd,ri,ni) in sensor_records.items():
        for ti,day in enumerate(sd):
            di=date_index[day]
            red=np.asarray(data[ti,ri,:,:],dtype=np.float32)[rr,cc]*reflectance_scale
            nir=np.asarray(data[ti,ni,:,:],dtype=np.float32)[rr,cc]*reflectance_scale
            qa=np.asarray(fmask[ti,:,:])[rr,cc]
            valid=(~qa_invalid(qa,include_water=True)&np.isfinite(red)&np.isfinite(nir)&
                   (red>0)&(nir>0)&(red<2)&(nir<2))
            if not valid.any(): continue
            nd=np.full(len(rr),np.nan,dtype=np.float32)
            ev=np.full(len(rr),np.nan,dtype=np.float32)
            den=nir+red
            ok=valid&(np.abs(den)>1e-9)
            nd[ok]=(nir[ok]-red[ok])/den[ok]
            ev[valid]=evi2(red[valid],nir[valid])
            good=valid&np.isfinite(nd)&np.isfinite(ev)
            ndvi_sum[di,good]+=nd[good]
            evi2_sum[di,good]+=ev[good]
            counts[di,good]+=1
    valid_counts=np.sum(counts>0,axis=0)
    keep=valid_counts>=int(min_valid_observations)
    gap_days=np.diff(dates.astype("datetime64[D]").astype(int))
    cadence={"median_revisit_days":float(np.median(gap_days)) if len(gap_days) else None,
             "p90_revisit_days":float(np.percentile(gap_days,90)) if len(gap_days) else None,
             "max_revisit_days":int(np.max(gap_days)) if len(gap_days) else None,
             "fraction_gaps_over_45d":float(np.mean(gap_days>45)) if len(gap_days) else None}
    if int(keep.sum())<9:
        raise ValueError(f"only {int(keep.sum())} pixels have >= {min_valid_observations} valid observations")
    ndvi=np.divide(ndvi_sum,counts,out=np.full(shape,np.nan),where=counts>0).astype(np.float32)[:,keep]
    ev=np.divide(evi2_sum,counts,out=np.full(shape,np.nan),where=counts>0).astype(np.float32)[:,keep]
    rc=np.column_stack((rr[keep],cc[keep])).astype(np.int16)
    return {"dates":dates.astype("datetime64[D]").astype(str),
            "pixel_rc":rc,"pixel_id":(rc[:,0].astype(np.int32)*grid_shape[1]+rc[:,1]),
            "ndvi":ndvi,"evi2":ev,"valid_count":counts[:,keep],
            "metadata":{"n_pixels_roi":int(len(rr)),"n_pixels_retained":int(keep.sum()),
                        "n_dates":int(len(dates)),"cadence":cadence,
                        "valid_observations_per_pixel":{"q05":float(np.percentile(valid_counts[keep],5)),
                                                        "median":float(np.median(valid_counts[keep])),
                                                        "q95":float(np.percentile(valid_counts[keep],95))},
                        "sensor_date_counts":{s:int(len(v[2])) for s,v in sensor_records.items()},
                        "erode_m":float(erode_m),"reflectance_scale":float(reflectance_scale),
                        "index_definition":"NDVI=(NIR-RED)/(NIR+RED); EVI2=2.5*(NIR-RED)/(NIR+2.4*RED+1)",
                        "same_day_sensor_merge":"arithmetic mean over valid L30/S30 pixel observations",
                        "qa":"exclude Fmask fill, cloud, cloud-adjacent, shadow, snow and water",
                        "grid_shape":list(grid_shape)}}


def build(zarr_path,roi_path,out_dir,*,fields=None,erode_m=60.0,min_valid_observations=8,
          reflectance_scale=1.0):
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
                                      grid_shape=grid,reflectance_scale=reflectance_scale)
        path=out/f"field_{fid}_pixels.npz"
        np.savez_compressed(path,dates=cube["dates"],pixel_rc=cube["pixel_rc"],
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
