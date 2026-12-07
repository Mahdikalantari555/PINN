#!/usr/bin/env python
"""
57 same-day L30/S30 pair diagnostics: per-band r/bias/MAE global + per date; optional PNGs.
Read-only; follows cycles/local_zarr_qc.py scaling/masking conventions.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .common import DEFAULT_OUT, DEFAULT_ZARR, L30_BANDS, S30_BANDS, SHARED_OPTICAL, open_zarr, qa_invalid, write_json
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import DEFAULT_OUT, DEFAULT_ZARR, L30_BANDS, S30_BANDS, SHARED_OPTICAL, open_zarr, qa_invalid, write_json


def same_day_pairs(l30_times, s30_times):
    l = pd.Series(pd.to_datetime(l30_times).date, index=range(len(l30_times)))
    s = pd.Series(pd.to_datetime(s30_times).date, index=range(len(s30_times)))
    return pd.merge(l.reset_index().rename(columns={"index": "l30_idx", 0: "date"}),
                    s.reset_index().rename(columns={"index": "s30_idx", 0: "date"}), on="date")


def band_pair_stats(z, merged, band):
    li, si = L30_BANDS.index(band), S30_BANDS.index(band)
    l30_data, s30_data = z["L30"]["data"], z["S30"]["data"]
    l30_fm, s30_fm = z["L30"]["fmask"], z["S30"]["fmask"]
    all_l, all_s, per_date = [], [], []
    for _, row in merged.iterrows():
        i, j = int(row["l30_idx"]), int(row["s30_idx"])
        a, b = l30_data[i, li], s30_data[j, si]
        inv = qa_invalid(l30_fm[i]) | qa_invalid(s30_fm[j])
        valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & ~inv
        if valid.sum() > 100:
            av, bv = a[valid].ravel(), b[valid].ravel()
            all_l.append(av); all_s.append(bv)
            if len(av) > 2:
                per_date.append({"date": str(row["date"]),
                                 "r": float(np.corrcoef(av, bv)[0, 1]),
                                 "bias_s30_minus_l30": float(np.mean(bv - av)),
                                 "mae": float(np.mean(np.abs(bv - av))),
                                 "n": int(valid.sum())})
    if not all_l:
        return {"band": band, "error": "insufficient valid pixels"}
    a, b = np.concatenate(all_l), np.concatenate(all_s)
    return {"band": band, "r_global": float(np.corrcoef(a, b)[0, 1]),
            "bias_s30_minus_l30": float(np.mean(b - a)),
            "mae_global": float(np.mean(np.abs(b - a))),
            "n_pixels_total": int(a.size), "per_date": per_date}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zarr", default=DEFAULT_ZARR)
    ap.add_argument("--bands", default=",".join(SHARED_OPTICAL))
    ap.add_argument("--max-points", type=int, default=150_000)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT / "dual_sensor_scatter"))
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = open_zarr(args.zarr)
    merged = same_day_pairs(z["L30"]["time"][:], z["S30"]["time"][:])
    print(f"[info] same-day pairs: {len(merged)}")
    rows = []
    for band in [b for b in args.bands.split(",") if b]:
        stats = band_pair_stats(z, merged, band)
        stats["n_dual_dates"] = int(len(merged))
        rows.append(stats)
        print(f"[ok] {band}: {stats}")
    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "per_date"} for r in rows])
    flat.to_csv(out_dir / "dual_sensor_stats.csv", index=False)
    write_json(out_dir / "dual_sensor_stats.json", rows)
    if not args.no_png:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            for r in rows:
                if "per_date" not in r:
                    continue
                pd.DataFrame(r["per_date"]).to_csv(out_dir / f"per_date_{r['band']}.csv", index=False)
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.scatter([p["r"] for p in r["per_date"]], [p["bias_s30_minus_l30"] for p in r["per_date"]],
                           s=14, alpha=0.75)
                ax.set_xlabel("per-date Pearson r")
                ax.set_ylabel("S30 − L30 median bias")
                ax.set_title(f"{r['band']} same-day pairs (n={len(r['per_date'])})", fontsize=10)
                fig.savefig(out_dir / f"pair_scatter_{r['band']}.png", dpi=150, bbox_inches="tight")
                plt.close(fig)
        except Exception as e:
            print(f"[warn] PNG skipped: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
