#!/usr/bin/env python
"""
Cycle/reset segmentation for HLS field time series — [design-only] [unvalidated].

Detects post-harvest resets from SAVI drops (robust z + absolute threshold), optionally
confirmed by an NDTI-style SWIR/red signature. Outputs *candidate* cycles only; NOT ground
truth (no field confirmations exist). Ambiguous cases are flagged, not silently merged.

Run: python scratch/cycle_reset.py --csv scratch/results/local_run/timeseries/field_timeseries.csv
Outputs (git-ignored): cycles.csv, segmentation_report.md, run_manifest.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools.common import utc_now, git_sha  # noqa: E402


def robust_z(x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) + 1e-8
    return (x - med) / (1.4826 * mad)


def smooth(y, window=11):
    y = np.asarray(y, dtype=float)
    window = int(window) | 1
    if len(y) < window:
        window = len(y) | 1
    if window < 3:
        return y.copy()
    pad = window // 2
    yp = np.pad(y, pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(yp, kernel, mode="valid")


def swir_rise_ratio(swir, event_index, pre_span=(-15, -3), post_span=(3, 15)):
    """
    Fractional SWIR16 rise across a detected reset: mean(post)/mean(pre) - 1.
    Positive values are consistent with canopy removal exposing senesced/dry soil.
    Indicative helper only — NOT a standalone harvest confirmation.
    Returns NaN when windows are empty or pre-mean is non-positive.
    """
    swir = np.asarray(swir, dtype=float)
    i = int(event_index)
    pre = swir[max(0, i + pre_span[0]):max(0, i + pre_span[1] + 1)]
    post = swir[min(len(swir), i + post_span[0]):min(len(swir), i + post_span[1] + 1)]
    pre = pre[np.isfinite(pre)]
    post = post[np.isfinite(post)]
    if pre.size == 0 or post.size == 0:
        return float("nan")
    m_pre = float(np.mean(pre))
    if m_pre <= 1e-9:
        return float("nan")
    return float(np.mean(post) / m_pre - 1.0)


def ndti(swir16, red):
    swir16 = np.asarray(swir16, dtype=float)
    red = np.asarray(red, dtype=float)
    den = swir16 + red
    return np.where(np.abs(den) > 1e-9, (swir16 - red) / den, np.nan)


def interpolate_daily(times, values):
    days = (times - times[0]).astype("timedelta64[D]").astype(int)
    grid = np.arange(days.min(), days.max() + 1)
    yi = np.interp(grid, days, values)
    return grid, yi, days


def detect_resets(days_grid, y_smooth, ndti_smooth=None, abs_drop=0.08, z_drop=1.8):
    dy = np.diff(y_smooth)
    dz = robust_z(dy)
    cand = np.where((dy < -abs_drop) | (dz < -z_drop))[0] + 1  # index in grid of new low
    if len(cand) == 0:
        return []
    # merge candidates within 30 days, keep the deepest point
    events, cur = [], [int(cand[0])]
    for c in cand[1:]:
        if c - cur[-1] <= 30:
            cur.append(int(c))
        else:
            events.append(min(cur, key=lambda i: y_smooth[i]))
            cur = [int(c)]
    events.append(min(cur, key=lambda i: y_smooth[i]))
    out = []
    for i in events:
        drop = float(y_smooth[i - 1] - y_smooth[i]) if i > 0 else float("nan")
        confirmed = False
        conf = "low"
        if ndti_smooth is not None:
            nz = robust_z(ndti_smooth)
            confirmed = bool(nz[i] > 0.5)
        if drop >= 2 * abs_drop and confirmed:
            conf = "high"
        elif drop >= abs_drop or confirmed:
            conf = "medium"
        out.append({"day_index": int(i), "date_offset_days": int(days_grid[i]),
                    "savi_drop": drop, "ndti_confirmed": bool(confirmed), "confidence": conf})
    return out


def segment_cycles(times, savi, swir=None, red=None,
                   abs_drop=0.08, z_drop=1.8, min_cycle_days=45, smooth_window=11):
    times = pd.to_datetime(pd.Series(times)).to_numpy()
    y = np.asarray(savi, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return []
    order = np.argsort(times)
    times, y = times[order], y[order]
    if swir is not None:
        swir = np.asarray(swir, dtype=float)[order]
        red = np.asarray(red, dtype=float)[order]
        ndt = ndti(swir, red)
    else:
        ndt = None
    grid, yi, _ = interpolate_daily(times, y)
    ys = smooth(yi, smooth_window)
    ndt_s = smooth(np.interp(grid, (times - times[0]).astype("timedelta64[D]").astype(int), ndt), smooth_window) if ndt is not None else None
    span = grid[-1] - grid[0] + 1
    yr = np.nanmax(ys) - np.nanmin(ys)
    events = detect_resets(grid, ys, ndt_s, abs_drop=abs_drop, z_drop=z_drop)
    # boundaries: cycle starts at a post-reset minimum, ends just before next reset
    bounds = [0] + [e["day_index"] + 1 for e in events]
    bounds_end = [e["day_index"] for e in events] + [len(grid) - 1]
    cycles = []
    for cid, (b0, b1) in enumerate(zip(bounds, bounds_end)):
        if b1 - b0 + 1 < min_cycle_days:
            continue
        seg = ys[b0:b1 + 1]
        peak_idx = int(np.nanargmax(seg)) + b0
        edge_conf = events[cid]["confidence"] if cid < len(events) else "low"
        conf = edge_conf if edge_conf != "low" else ("medium" if cid < len(events) else "low")
        cycles.append({"cycle_id": int(cid),
                       "start_day": int(grid[b0]), "end_day": int(grid[b1]),
                       "start_date": str(pd.Timestamp(times[0]) + pd.Timedelta(days=int(grid[b0])))[:10],
                       "end_date": str(pd.Timestamp(times[0]) + pd.Timedelta(days=int(grid[b1])))[:10],
                       "n_days": int(b1 - b0 + 1),
                       "savi_peak": float(ys[peak_idx]),
                       "savi_range": float(np.nanmax(seg) - np.nanmin(seg)),
                       "method": "reset_detect",
                       "confidence": conf})
    if not cycles:
        if span >= 720 and yr >= 0.10:
            # explicit fallback: annual windows, always flagged low confidence
            start = pd.Timestamp(times[0])
            year0 = start.year
            cycles = []
            cid = 0
            for year in range(year0, pd.Timestamp(times[-1]).year + 1):
                a = (pd.Timestamp(f"{year}-01-01") - start).days
                b = (pd.Timestamp(f"{year}-12-31") - start).days
                a, b = max(0, a), min(span - 1, b)
                if b - a + 1 >= min_cycle_days:
                    cycles.append({"cycle_id": cid, "start_day": int(a), "end_day": int(b),
                                   "start_date": str(start + pd.Timedelta(days=int(a)))[:10],
                                   "end_date": str(start + pd.Timedelta(days=int(b)))[:10],
                                   "n_days": int(b - a + 1), "savi_peak": float(np.nanmax(ys[a:b + 1])),
                                   "savi_range": float(np.nanmax(ys[a:b + 1]) - np.nanmin(ys[a:b + 1])),
                                   "method": "fallback_annual", "confidence": "low"})
                    cid += 1
        else:
            cycles = [{"cycle_id": 0, "start_day": 0, "end_day": int(span - 1),
                       "start_date": str(pd.Timestamp(times[0]).date()),
                       "end_date": str(pd.Timestamp(times[-1]).date()),
                       "n_days": int(span), "savi_peak": float(np.nanmax(ys)),
                       "savi_range": float(yr), "method": "single_cycle", "confidence": "low"}]
    for c in cycles:
        c["n_reset_events"] = int(len(events))
        c["claim_level"] = "[design-only] [unvalidated] candidate cycles — not ground truth"
    return cycles


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="field_timeseries.csv from local_tools")
    ap.add_argument("--sensor", default="L30", choices=["L30", "S30"])
    ap.add_argument("--fields", default=None)
    ap.add_argument("--out-dir", default="scratch/results/local_run/cycles")
    ap.add_argument("--min-cycle-days", type=int, default=45)
    ap.add_argument("--abs-drop", type=float, default=0.08)
    ap.add_argument("--z-drop", type=float, default=1.8)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv, parse_dates=["date"])
    df = df[df["sensor"].str.upper() == args.sensor.upper()]
    if args.fields:
        keep = {int(x) for x in args.fields.split(",")}
        df = df[df["field"].isin(keep)]
    rows = []
    for fid, g in df.groupby("field"):
        g = g.sort_values("date").dropna(subset=["SAVI"])
        if len(g) < 8:
            continue
        kw = {}
        if args.sensor.upper() == "L30" and {"swir16", "red"} <= set(g.columns):
            kw = {"swir": g["swir16"].to_numpy(float), "red": g["red"].to_numpy(float)}
        for c in segment_cycles(g["date"].to_numpy(), g["SAVI"].to_numpy(float),
                                min_cycle_days=args.min_cycle_days,
                                abs_drop=args.abs_drop, z_drop=args.z_drop, **kw):
            c.update({"field": int(fid), "sensor": args.sensor.upper()})
            rows.append(c)
    cyc = pd.DataFrame(rows)
    csv_path = out_dir / "cycles.csv"
    cyc.to_csv(csv_path, index=False)
    (out_dir / "segmentation_report.md").write_text(
        "# Cycle Segmentation — candidates only\n\n"
        f"**Created:** {utc_now()}  **git_sha:** `{git_sha()}`  "
        "**Claim level:** `[design-only]` `[unvalidated]` — candidate cycles, NOT ground truth.\n\n"
        f"- sensor={args.sensor}, fields={cyc['field'].nunique() if len(cyc) else 0}, cycles={len(cyc)}\n"
        f"- method counts: {cyc['method'].value_counts().to_dict() if len(cyc) else {}}\n"
        f"- confidence counts: {cyc['confidence'].value_counts().to_dict() if len(cyc) else {}}\n"
        "- Ambiguous resets must be flagged; do not silently merge. Harvest-vs-stress remains a G4 question.\n",
        encoding="utf-8")
    (out_dir / "run_manifest.json").write_text(
        pd.Series({"created_utc": utc_now(), "git_sha": git_sha(), "csv": args.csv,
                   "n_cycles": int(len(cyc))}).to_json(indent=2), encoding="utf-8")
    print(f"[csv] {csv_path}  ({len(cyc)} candidate cycles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
