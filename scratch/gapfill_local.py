#!/usr/bin/env python
"""E1b proposal: thermal-time local regression beats calendar interpolation?

Held-out 2025 real HLS NDVI is reconstructed from same-year neighbours using a
locally weighted regression in thermal time (AGDD since 1 Jan) versus the same
regression in calendar days and the global two-neighbour interpolation baseline.
No same-day optical data; no training labels; purely observational. [L2 ceiling]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch"))
from gapfill_experiment import load_series, metrics, sha256  # noqa: E402

K_NEIGHBOURS = 12
BANDWIDTH_GDD = 160.0
BANDWIDTH_DAYS = 14.0
TEST_YEAR = 2025


def local_predict(xq, x, y, bandwidth, degree=1):
    """Locally weighted least squares; returns NaN if fewer than degree+2 points."""
    if x.size < degree + 2:
        return np.nan
    d = (x - xq) / bandwidth
    w = np.exp(-0.5 * d ** 2)
    keep = w > 1e-6
    if keep.sum() < degree + 2:
        idx = np.argsort(np.abs(d))[:degree + 2]
        x, y, w = x[idx], y[idx], np.ones(len(idx))
    X = np.vander(x - xq, degree + 1, increasing=True)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return float(coef[0])


def run(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    series, weather = load_series(ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv",
                                  ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz")
    records = []
    for fid, g in series.groupby("field"):
        if fid not in weather:
            continue
        daily = weather[fid]["agdd"]
        # thermal coordinate resets at each 1 Jan (crop-year thermal time)
        agdd_year = {}
        for d, a in daily.items():
            if d[5:] == "01-01":
                agdd_year[d[:4]] = a
        g = g.reset_index(drop=True)
        g["agdd"] = [daily.get(d, np.nan) for d in g.date.dt.strftime("%Y-%m-%d")]
        g["year_start"] = [agdd_year.get(str(d.year), np.nan) for d in g.date]
        g["agdd_year"] = g["agdd"] - g["year_start"]
        nd = g["NDVI"].to_numpy(float)
        good = np.isfinite(nd) & np.isfinite(g["agdd_year"].to_numpy(float))
        dates = g["date"].dt.strftime("%Y-%m-%d").tolist()
        yrs = g["date"].dt.year.to_numpy()
        ay = g["agdd_year"].to_numpy(float)
        for i in np.flatnonzero(good):
            if yrs[i] != TEST_YEAR:
                continue
            same = good & (yrs == yrs[i])
            same[i] = False
            cand = np.flatnonzero(same)
            if cand.size < 6:
                continue
            # nearest in thermal time and in calendar days, same field-year only
            near_gdd = cand[np.argsort(np.abs(ay[cand] - ay[i]))[:K_NEIGHBOURS]]
            near_day = cand[np.argsort(np.abs(np.array([(pd.Timestamp(dates[j]) - pd.Timestamp(dates[i])).days
                                                       for j in cand])))[:K_NEIGHBOURS]]
            xg, yg = ay[near_gdd], nd[near_gdd]
            xd = np.array([(pd.Timestamp(dates[j]) - pd.Timestamp(dates[i])).days for j in near_day], float)
            yd = nd[near_day]
            cal = local_predict(ay[i], xg, yg, BANDWIDTH_GDD)
            day_loc = local_predict(0.0, xd, yd, BANDWIDTH_DAYS)
            # global two-neighbour interpolation from E1 for reference
            idx = np.flatnonzero(good)
            prev = idx[idx < i]; nxt = idx[idx > i]
            if prev.size and nxt.size:
                p, n = prev[-1], nxt[0]
                dt = (pd.Timestamp(dates[n]) - pd.Timestamp(dates[p])).days
                if 0 < dt <= 60:
                    w = (pd.Timestamp(dates[i]) - pd.Timestamp(dates[p])).days / dt
                    glob = float(nd[p] + w * (nd[n] - nd[p]))
                else:
                    glob = np.nan
            else:
                glob = np.nan
            records.append({"field": int(fid), "date": dates[i], "year": int(yrs[i]),
                            "ndvi": float(nd[i]), "thermal_local": cal,
                            "calendar_local": day_loc, "calendar_global": glob,
                            "agdd_year": float(ay[i])})
    df = pd.DataFrame(records)
    df = df[np.isfinite(df["ndvi"]) & np.isfinite(df["thermal_local"]) & np.isfinite(df["calendar_global"])].copy()
    if df.empty:
        raise SystemExit("[FATAL] no E1b predictions generated")
    out = {"claim": "[L2 — interpolation of an observed index; not stress detection]",
           "config": {"K": K_NEIGHBOURS, "bandwidth_GDD": BANDWIDTH_GDD,
                      "bandwidth_days": BANDWIDTH_DAYS, "test_year": TEST_YEAR},
           "data": {"n": int(len(df)), "n_fields": int(df.field.nunique()),
                    "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()},
           "metrics": {k: metrics(df["ndvi"], df[k]) for k in
                       ("calendar_global", "calendar_local", "thermal_local")}}
    df.to_csv(out_dir / "e1b_predictions_2025.csv", index=False)
    (out_dir / "e1b_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["metrics"], indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, key in zip(axes, ("calendar_global", "thermal_local")):
        m = out["metrics"][key]
        ax.scatter(df.ndvi, df[key], s=8, alpha=0.35)
        lim = [float(min(df.ndvi.min(), df[key].min())), float(max(df.ndvi.max(), df[key].max()))]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(f"{key}\nMAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} R2={m['R2']:.3f}")
        ax.set_xlabel("observed NDVI 2025"); ax.set_ylabel("predicted")
    fig.suptitle("E1b — thermal-time local regression vs calendar interpolation")
    fig.tight_layout(); fig.savefig(out_dir / "fig_e1b_thermal_vs_calendar.png", dpi=130)
    plt.close(fig)
    state_path = out_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state.setdefault("completed", []).append("E1b_thermal_local_regression")
    state["e1b"] = {"thermal_local_MAE": out["metrics"]["thermal_local"]["MAE"],
                    "calendar_global_MAE": out["metrics"]["calendar_global"]["MAE"],
                    "delta_MAE": out["metrics"]["calendar_global"]["MAE"] - out["metrics"]["thermal_local"]["MAE"]}
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "scratch/results/gapfill"))
    run(Path(ap.parse_args().out_dir))
