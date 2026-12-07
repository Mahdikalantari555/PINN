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
                         evi2, field_mask, git_sha, load_roi, l30_bt_k, ndmi, open_zarr,
                         qa_invalid, rendvi, savi, utc_now, write_json)
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                        evi2, field_mask, git_sha, load_roi, l30_bt_k, ndmi, open_zarr,
                        qa_invalid, rendvi, savi, utc_now, write_json)


def field_series(z, roi_row, bands, sensor_idx, erode_m=60.0):
    mask = field_mask(roi_row.geometry, erode_m=erode_m)
    n_px = int(mask.sum())
    if n_px < 9:
        return None
    data = z[sensor_idx]["data"]
    fm_arr = z[sensor_idx]["fmask"]
    import pandas as pd
    times = pd.to_datetime(z[sensor_idx]["time"][:])
    need = ["red", "nir08", "swir16"] + (["lwir11"] if sensor_idx == "L30" else ["rededge06"])
    bidx = {b: bands.index(b) for b in need}
    rows = []
    for i, t in enumerate(times):
        inv = qa_invalid(fm_arr[i], include_water=True)
        vals = {}
        valid_frac = None
        for b, bi in bidx.items():
            band = data[i, bi]
            valid = mask & ~inv & np.isfinite(band) & (band > 0)
            vals[b] = float(np.median(band[valid])) if valid.any() else float("nan")
            if b == "nir08":
                valid_frac = float(valid.sum() / n_px)
        red, nir, swir = vals["red"], vals["nir08"], vals["swir16"]
        rec = {"date": str(t.date()), "red": red, "nir08": nir, "swir16": swir,
               "SAVI": float(savi(np.array([red]), np.array([nir]))[0]),
               "EVI2": float(evi2(np.array([red]), np.array([nir]))[0]),
               "NDMI": float(ndmi(np.array([nir]), np.array([swir]))[0]),
               "valid_frac": valid_frac, "n_pixels_2px": n_px}
        if sensor_idx == "L30":
            rec["BT_K"] = float(l30_bt_k(np.array([vals["lwir11"]]))[0]) if np.isfinite(vals["lwir11"]) else float("nan")
        else:
            rec["RENDVI"] = float(rendvi(np.array([red]), np.array([vals["rededge06"]]))[0])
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
            rows = field_series(z, row, bands, sensor, args.erode_m)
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
    csv_path = out_dir / "field_timeseries.csv"
    df.to_csv(csv_path, index=False)
    pd.DataFrame(summary).to_csv(out_dir / "field_summary.csv", index=False)
    write_json(out_dir / "run_manifest.json", {
        "created_utc": utc_now(), "git_sha": git_sha(), "zarr": args.zarr, "roi": args.roi,
        "erode_m": args.erode_m, "fields": sorted(df["field"].unique().tolist()) if len(df) else [],
        "n_rows": int(len(df)), "claim_level": "[design-only] raw channels — NOT a stress claim",
    })
    print(f"[csv] {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
