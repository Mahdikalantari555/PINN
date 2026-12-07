#!/usr/bin/env python
"""
L30 lwir11 brightness-temperature QC: per-field per-scene BT medians + monthly climatology.
Read-only; conversion identical to cycles/local_zarr_qc.py. NOT a ΔT/stress claim.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, field_mask,
                         git_sha, load_roi, l30_bt_k, open_zarr, qa_invalid, utc_now, write_json)
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, field_mask,
                        git_sha, load_roi, l30_bt_k, open_zarr, qa_invalid, utc_now, write_json)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zarr", default=DEFAULT_ZARR)
    ap.add_argument("--roi", default=DEFAULT_ROI)
    ap.add_argument("--fields", default=None, help="comma OGC_FID list; default: all")
    ap.add_argument("--max-fields", type=int, default=None)
    ap.add_argument("--erode-m", type=float, default=60.0)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT / "thermal_bt"))
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args(argv)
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
    lwir = L30_BANDS.index("lwir11")
    data, fm_arr = z["L30"]["data"], z["L30"]["fmask"]
    times = pd.to_datetime(z["L30"]["time"][:])
    rows = []
    for _, row in sel.iterrows():
        fid = int(row["OGC_FID"])
        mask = field_mask(row.geometry, erode_m=args.erode_m)
        n_px = int(mask.sum())
        if n_px < 9:
            print(f"[skip] field {fid}: {n_px} px")
            continue
        for i, t in enumerate(times):
            bt = l30_bt_k(data[i, lwir])
            valid = mask & ~qa_invalid(fm_arr[i], include_water=True) & np.isfinite(bt) & (data[i, lwir] > 0)
            if valid.any():
                rows.append({"field": fid, "date": str(t.date()), "month": int(t.month),
                             "bt_median_k": float(np.median(bt[valid])),
                             "valid_frac": float(valid.sum() / n_px)})
        print(f"[ok] field {fid}")
    df = pd.DataFrame(rows)
    csv_path = out_dir / "bt_timeseries.csv"
    df.to_csv(csv_path, index=False)
    if len(df):
        monthly = df.groupby(["field", "month"])["bt_median_k"].median().reset_index()
        monthly.to_csv(out_dir / "bt_monthly_by_field.csv", index=False)
        write_json(out_dir / "run_manifest.json", {
            "created_utc": utc_now(), "git_sha": git_sha(), "zarr": args.zarr, "roi": args.roi,
            "erode_m": args.erode_m, "fields": sorted(df["field"].unique().tolist()),
            "claim_level": "[design-only] BT QC — NOT a ΔT/stress claim"})
        if not args.no_png:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                piv = monthly.pivot(index="field", columns="month", values="bt_median_k")
                fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(piv) + 1)))
                im = ax.imshow(piv.values, aspect="auto", cmap="inferno")
                ax.set_xticks(range(12)); ax.set_xticklabels(list("JFMAMJJASOND"))
                ax.set_yticks(range(len(piv))); ax.set_yticklabels([str(i) for i in piv.index], fontsize=7)
                ax.set_xlabel("month"); ax.set_ylabel("field")
                ax.set_title("Monthly median L30 BT (K) — raw QC, not ΔT", fontsize=10)
                fig.colorbar(im, ax=ax, label="BT (K)")
                fig.savefig(out_dir / "bt_monthly_heatmap.png", dpi=150, bbox_inches="tight")
                print(f"[png] {out_dir / 'bt_monthly_heatmap.png'}")
            except Exception as e:
                print(f"[warn] PNG skipped: {e}")
    print(f"[csv] {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
