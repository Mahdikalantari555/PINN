#!/usr/bin/env python
"""
Per-field masked channel time series from the local HLS zarr (read-only).

Outputs long CSV rows: field, sensor, date, red, nir08, swir16, (lwir11→BT_K)|(rededge06→RENDVI),
SAVI, EVI2, NDMI, valid_frac. Raw channels only — NO fitted stress claim.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from .common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                         atomic_write_csv, evi2, field_mask, git_sha, load_roi, l30_bt_k, ndmi, open_zarr, sha256_file, validate_zarr_grid,
                         qa_invalid, rendvi, savi, shared_source_band, utc_now, write_json)
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                        atomic_write_csv, evi2, field_mask, git_sha, load_roi, l30_bt_k, ndmi, open_zarr, sha256_file, validate_zarr_grid,
                        qa_invalid, rendvi, savi, shared_source_band, utc_now, write_json)


def field_series(z, roi_row, bands, sensor_idx, erode_m=60.0, grid_shape=None):
    mask = field_mask(roi_row.geometry, erode_m=erode_m, shape=grid_shape)
    n_px = int(mask.sum())
    if n_px < 9:
        return None
    data = z[sensor_idx]["data"]
    fm_arr = z[sensor_idx]["fmask"]
    import pandas as pd
    times = pd.to_datetime(z[sensor_idx]["time"][:])
    need = ["red", "nir08", "swir16"] + (["lwir11"] if sensor_idx == "L30" else ["rededge06"])
    bidx = {b: bands.index(shared_source_band(sensor_idx, b)) for b in need}
    rows = []
    for i, t in enumerate(times):
        inv = qa_invalid(fm_arr[i], include_water=True)
        # per-band valid masks
        band_arrays = {}
        band_valid = {}
        for b, bi in bidx.items():
            band = data[i, bi]
            v = mask & ~inv & np.isfinite(band) & (band > 0)
            band_arrays[b] = band
            band_valid[b] = v
        # a pixel is usable for an index only when every band that index
        # needs is valid on that same pixel (no median-of-bands shortcut).
        valid_core = band_valid["red"] & band_valid["nir08"] & band_valid["swir16"]
        n_valid = int(valid_core.sum())
        if n_valid == 0:
            red = nir = swir = float("nan")
            ndvi = savi_v = evi2_v = ndmi_v = float("nan")
            valid_frac = 0.0
        else:
            red_arr = band_arrays["red"][valid_core]
            nir_arr = band_arrays["nir08"][valid_core]
            swir_arr = band_arrays["swir16"][valid_core]
            red = float(np.median(red_arr))
            nir = float(np.median(nir_arr))
            swir = float(np.median(swir_arr))
            ndvi_arr = (nir_arr - red_arr) / np.where(np.abs(nir_arr + red_arr) > 1e-9, nir_arr + red_arr, np.nan)
            savi_arr = savi(red_arr, nir_arr)
            evi2_arr = evi2(red_arr, nir_arr)
            ndmi_arr = ndmi(nir_arr, swir_arr)
            ndvi = float(np.nanmedian(ndvi_arr)) if np.isfinite(ndvi_arr).any() else float("nan")
            savi_v = float(np.nanmedian(savi_arr)) if np.isfinite(savi_arr).any() else float("nan")
            evi2_v = float(np.nanmedian(evi2_arr)) if np.isfinite(evi2_arr).any() else float("nan")
            ndmi_v = float(np.nanmedian(ndmi_arr)) if np.isfinite(ndmi_arr).any() else float("nan")
            valid_frac = float(n_valid / n_px)
        rec = {"date": str(t.date()), "red": red, "nir08": nir, "swir16": swir,
               "NDVI": ndvi, "SAVI": savi_v, "EVI2": evi2_v, "NDMI": ndmi_v,
               "valid_frac": valid_frac,
               "ndvi_valid_frac": valid_frac, "savi_valid_frac": valid_frac,
               "evi2_valid_frac": valid_frac, "ndmi_valid_frac": valid_frac,
               "n_pixels_valid": n_valid, "n_pixels_2px": n_px}
        if sensor_idx == "L30":
            lw = band_arrays.get("lwir11")
            lw_valid = band_valid.get("lwir11")
            if lw is not None and lw_valid is not None and lw_valid.any():
                rec["BT_K"] = float(l30_bt_k(np.array([np.median(lw[lw_valid])]))[0])
            else:
                rec["BT_K"] = float("nan")
        else:
            re_arr = band_arrays.get("rededge06")
            re_valid = band_valid.get("rededge06")
            if re_arr is not None and re_valid is not None and (valid_core & re_valid).any():
                re_px = re_arr[valid_core & re_valid]
                red_px = band_arrays["red"][valid_core & re_valid]
                rec["RENDVI"] = float(np.nanmedian(rendvi(red_px, re_px))) if re_px.size else float("nan")
            else:
                rec["RENDVI"] = float("nan")
        rows.append(rec)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zarr", default=DEFAULT_ZARR)
    ap.add_argument("--roi", default=DEFAULT_ROI)
    ap.add_argument("--fields", default=None, help="comma OGC_FID list; default: all")
    ap.add_argument("--max-fields", type=int, default=None)
    ap.add_argument("--erode-m", type=float, default=60.0)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT / "field_timeseries"))
    args = ap.parse_args(argv)
    import pandas as pd
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = open_zarr(args.zarr)
    grid_shape = validate_zarr_grid(z)
    roi = load_roi(args.roi)
    sel = roi
    if args.fields:
        wanted = {int(x) for x in args.fields.split(",")}
        sel = roi[roi["OGC_FID"].astype(int).isin(wanted)]
    if args.max_fields:
        sel = sel.head(args.max_fields)
    long_rows, summary = [], []
    for _, row in sel.iterrows():
        fid = int(row["OGC_FID"])
        for sensor, bands in (("L30", L30_BANDS), ("S30", S30_BANDS)):
            rows = field_series(z, row, bands, sensor, args.erode_m, grid_shape=grid_shape)
            if rows is None:
                print(f"[skip] field {fid} {sensor}: <9 px after erosion")
                continue
            for rec in rows:
                rec.update({"field": fid, "sensor": sensor})
                long_rows.append(rec)
            vf = [r["valid_frac"] for r in rows if r["valid_frac"] is not None]
            summary.append({"field": fid, "sensor": sensor, "n_scenes": len(rows),
                            "valid_frac_median": float(np.median(vf)) if vf else None,
                            "valid_frac_q05": float(np.percentile(vf, 5)) if vf else None})
            print(f"[ok] field {fid} {sensor}: {len(rows)} scenes")
    df = pd.DataFrame(long_rows)
    if df.empty:
        raise SystemExit(
            "No field time-series rows were extracted. Check ROI/grid alignment, "
            "erosion distance, Zarr bands, and QA masks; refusing to emit an empty CSV."
        )
    csv_path = out_dir / "field_timeseries.csv"
    atomic_write_csv(df, csv_path, index=False)
    summary_path = out_dir / "field_summary.csv"
    atomic_write_csv(pd.DataFrame(summary), summary_path, index=False)
    write_json(out_dir / "run_manifest.json", {
        "created_utc": utc_now(), "git_sha": git_sha(), "zarr": args.zarr, "roi": args.roi,
        "erode_m": args.erode_m, "fields": sorted(df["field"].unique().tolist()) if len(df) else [],
        "n_rows": int(len(df)), "csv": str(csv_path), "csv_sha256": sha256_file(csv_path),
        "summary_csv": str(summary_path), "summary_sha256": sha256_file(summary_path),
        "claim_level": "[design-only] raw channels — NOT a stress claim",
    })
    print(f"[csv] {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
