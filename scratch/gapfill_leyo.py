#!/usr/bin/env python
"""E1c: TRUE leave-year-out (LOYO) paired test of calendar vs thermal-time NDVI gap-fill.

For each held-out year, ALL observations of that year are removed from the
neighbour pool; targets come only from the held-out year. Target itself is
always hidden. This is the LOYO protocol; the previous implementation did
NOT exclude the held-out year and was mislabelled LOYO.
Claim: [L2] interpolation of a real observed index, not stress detection.
"""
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
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch"))
from gapfill_experiment import load_series, metrics  # noqa: E402

MAX_GAP = 60
BINS = [("<=15", 1, 15), ("16-30", 16, 30), ("31-60", 31, 60)]


def loyo_rows(series, weather, max_gap=MAX_GAP):
    """Return one row per (field, held-out-year target) with neighbours from
    OTHER years only. Pure function over a series/weather pair; testable."""
    rec = []
    years = sorted(series["date"].dt.year.unique().tolist())
    for held_year in years:
        for fid, g in series.groupby("field"):
            if fid not in weather:
                continue
            g = g.reset_index(drop=True)
            w = weather[fid]["agdd"]
            dates = g.date.dt.strftime("%Y-%m-%d").tolist()
            agdd = np.array([w.get(d, np.nan) for d in dates], float)
            nd = g.NDVI.to_numpy(float)
            yrs = g["date"].dt.year.to_numpy(int)
            ok = np.isfinite(nd) & np.isfinite(agdd)
            nbr = np.flatnonzero(ok & (yrs != held_year))
            dts = pd.to_datetime(g.date)
            targets = np.flatnonzero(ok & (yrs == held_year))
            for i in targets:
                left = nbr[nbr < i]
                right = nbr[nbr > i]
                if left.size == 0 or right.size == 0:
                    continue
                p, n = int(left[-1]), int(right[0])
                gap = (dts.iloc[n] - dts.iloc[p]).days
                if gap <= 0 or gap > max_gap:
                    continue
                a_total = agdd[n] - agdd[p]
                if not np.isfinite(a_total) or a_total <= 0:
                    continue
                w_cal = (dts.iloc[i] - dts.iloc[p]).days / gap
                w_th = (agdd[i] - agdd[p]) / a_total
                if not np.isfinite(w_th):
                    continue
                rec.append({"field": int(fid), "year": int(held_year), "gap": gap,
                            "obs": nd[i], "cal": nd[p] + w_cal * (nd[n] - nd[p]),
                            "th": nd[p] + w_th * (nd[n] - nd[p])})
    return pd.DataFrame(rec)


def main():
    out = ROOT / "scratch/results/gapfill"
    out.mkdir(parents=True, exist_ok=True)
    series, weather = load_series(ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv",
                                  ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz")
    df = loyo_rows(series, weather, MAX_GAP)
    if df.empty:
        report = {"claim": "[L2] TRUE LOYO paired check, real HLS NDVI, no stress claim",
                  "config": {"max_gap_days": MAX_GAP, "bins": BINS},
                  "data": {"n": 0, "n_fields": 0, "years": [], "note": "no valid rows: cross-year gaps exceed max_gap_days; AGDD is cumulative, so true LOYO on this calendar is infeasible at the <=60 d protocol"},
                  "overall": None, "by_gap": {}, "by_year": {}, "paired_tests": {}}
        (out / "leyo_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    df["ae_cal"] = (df.cal - df.obs).abs()
    df["ae_th"] = (df.th - df.obs).abs()
    df["delta_ae"] = df.ae_cal - df.ae_th  # >0 means thermal is better
    report = {"claim": "[L2] LOYO paired check, real HLS NDVI, no stress claim",
              "config": {"max_gap_days": MAX_GAP, "bins": BINS},
              "data": {"n": len(df), "n_fields": int(df.field.nunique()),
                       "years": sorted(df.year.unique().tolist()),
                       "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()},
              "overall": {"calendar": metrics(df.obs, df.cal), "thermal_AGDD": metrics(df.obs, df.th)},
              "by_gap": {}, "by_year": {}, "paired_tests": {}}
    rng = np.random.default_rng(0)
    for lab, lo, hi in BINS:
        s = df[(df.gap >= lo) & (df.gap <= hi)]
        if s.empty:
            continue
        d = s.delta_ae.to_numpy()
        boot = np.array([rng.choice(d, size=d.size, replace=True).mean() for _ in range(2000)])
        try:
            p_wil = float(wilcoxon(d, zero_method="wilcox").pvalue)
        except Exception:
            p_wil = None
        report["by_gap"][lab] = {
            "n": int(len(s)), "calendar": metrics(s.obs, s.cal), "thermal_AGDD": metrics(s.obs, s.th),
            "paired_delta_MAE": float(d.mean()),
            "delta_MAE_CI95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "wilcoxon_p": p_wil,
            "thermal_better_frac": float((d > 0).mean()),
        }
    for y, s in df.groupby("year"):
        report["by_year"][str(y)] = {"n": int(len(s)), "calendar": metrics(s.obs, s.cal)["MAE"],
                                     "thermal_AGDD": metrics(s.obs, s.th)["MAE"]}
    df.to_csv(out / "leyo_predictions.csv", index=False)
    (out / "leyo_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "by_gap": report["by_gap"],
                      "by_year": report["by_year"]}, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = list(report["by_gap"])
    cal = [report["by_gap"][l]["calendar"]["MAE"] for l in labs]
    th = [report["by_gap"][l]["thermal_AGDD"]["MAE"] for l in labs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(labs))
    axes[0].bar(x - 0.19, cal, 0.38, label="calendar days")
    axes[0].bar(x + 0.19, th, 0.38, label="thermal time (AGDD)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"{l} (n={report['by_gap'][l]['n']})" for l in labs])
    axes[0].set_ylabel("MAE (NDVI)"); axes[0].legend(); axes[0].set_title("LOYO 2020–2025 — MAE by gap length")
    yrs = sorted(report["by_year"])
    axes[1].plot(yrs, [report["by_year"][y]["calendar"] for y in yrs], "o-", label="calendar")
    axes[1].plot(yrs, [report["by_year"][y]["thermal_AGDD"] for y in yrs], "s-", label="AGDD")
    axes[1].set_ylabel("MAE (NDVI)"); axes[1].legend(); axes[1].set_title("LOYO — MAE by held-out year")
    fig.suptitle("Real HLS NDVI gap-fill — paired LOYO check [L2]")
    fig.tight_layout(); fig.savefig(out / "fig_leyo_gap_and_year.png", dpi=130)
    plt.close(fig)
    statep = out / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {}
    state.setdefault("completed", []).append("E1c_LOYO_paired")
    state["leyo"] = {l: {"n": v["n"], "calendar_MAE": v["calendar"]["MAE"],
                          "thermal_MAE": v["thermal_AGDD"]["MAE"],
                          "delta_MAE": v["paired_delta_MAE"], "wilcoxon_p": v["wilcoxon_p"]}
                     for l, v in report["by_gap"].items()}
    statep.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
