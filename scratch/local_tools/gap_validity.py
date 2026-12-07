#!/usr/bin/env python
"""Gap (Δt) diagnostics for L30/S30 times: stats, >45 d windows, optional PNG."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .common import DEFAULT_OUT, DEFAULT_ZARR, dt_days, open_zarr, utc_now, git_sha, write_json, write_text
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import DEFAULT_OUT, DEFAULT_ZARR, dt_days, open_zarr, utc_now, git_sha, write_json, write_text


def sensor_gap(times, sensor):
    dt = dt_days(times)
    bins = [0, 5, 10, 15, 20, 30, 45, 60, 90, 180, 10000]
    hist, _ = np.histogram(dt, bins=bins)
    gt45_idx = np.where(dt > 45)[0]
    windows = [{"after_scene": int(i + 1), "from": str(times[i].date()),
                "to": str(times[i + 1].date()), "dt_days": int(dt[i])} for i in gt45_idx]
    return {"sensor": sensor, "n_scenes": int(len(times)),
            "date_min": str(times.min().date()), "date_max": str(times.max().date()),
            "dt_min": int(dt.min()) if len(dt) else None,
            "dt_median": float(np.median(dt)) if len(dt) else None,
            "dt_max": int(dt.max()) if len(dt) else None,
            "dt_gt45_frac": float(np.mean(dt > 45)) if len(dt) else None,
            "hist_counts": hist.tolist(), "hist_bins": bins,
            "gt45_windows": windows}


def to_markdown(results):
    lines = ["# Acquisition-Gap Diagnostics (read-only)", "", f"**Created:** {utc_now()}  ",
             f"**Claim level:** [design-only] gap QC — NOT a diagnostic", ""]
    for r in results:
        lines.append(f"## {r['sensor']}: {r['n_scenes']} scenes, {r['date_min']} → {r['date_max']}")
        lines.append(f"- Δt min={r['dt_min']} d, median={r['dt_median']} d, max={r['dt_max']} d, "
                     f"frac>45d={r['dt_gt45_frac']:.4f}")
        lines.append(f"- hist bins={r['hist_bins']} counts={r['hist_counts']}")
        lines.append(f"- >45 d windows: {len(r['gt45_windows'])}")
        for w in r["gt45_windows"][:20]:
            lines.append(f"  - {w['from']} → {w['to']} ({w['dt_days']} d)")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zarr", default=DEFAULT_ZARR)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT / "gap_validity"))
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = open_zarr(args.zarr)
    results = [sensor_gap(pd.to_datetime(z[s]["time"][:]), s) for s in ["L30", "S30"]]
    write_json(out_dir / "gap_stats.json", results)
    write_text(out_dir / "gap_report.md", to_markdown(results))
    if not args.no_png:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
            for ax, r in zip(axes, results):
                ax.hist(np.repeat(np.arange(len(r["hist_counts"])), r["hist_counts"]),
                        bins=np.arange(len(r["hist_counts"]) + 1) - 0.5, color="tab:blue", edgecolor="white")
                ax.set_xticks(range(len(r["hist_bins"]) - 1))
                ax.set_xticklabels([f"{r['hist_bins'][i]}-{r['hist_bins'][i+1]}" for i in range(len(r["hist_bins"]) - 1)], rotation=45, fontsize=8)
                ax.set_title(f"{r['sensor']} Δt histogram (frac>45d={r['dt_gt45_frac']:.3f})", fontsize=9)
            axes[0].set_ylabel("count")
            fig.savefig(out_dir / "gap_histogram.png", dpi=150, bbox_inches="tight")
            print(f"[png] {out_dir / 'gap_histogram.png'}")
        except Exception as e:
            print(f"[warn] PNG skipped: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
