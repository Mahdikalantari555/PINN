#!/usr/bin/env python
"""E3: S1 integration into E1/E2 baselines.

Hypothesis: S1 VV/VH per-orbit features improve NDVI gap-fill, especially
for 16-60 day gaps where optical interpolation degrades.

Baseline to beat: calendar interpolation MAE 0.020262 (2025 holdout).
Data: HLS-derived field_timeseries.csv + Stage-1 tensor + declared Stage-2 S1.
Provenance: scratch/s1_provenance.json (written before first S1 read).
Claim: [L1/L2] prediction of observed NDVI only; no stress claim.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch"))
from gapfill_experiment import (
    load_series, build_rows, metrics, sha256, E1_FEATURES, E2_FEATURES
)
from pinn_gapfill import paired_delta

S1_PATH = ROOT / "scratch/results/gapfill/s1_features.csv"
S1_PROV = ROOT / "scratch/s1_provenance.json"
OUT_DIR = ROOT / "scratch/results/gapfill"
SEED = 0
TEST_YEAR = 2025


def merge_s1(rows, s1_path):
    """Merge S1 features per field/date, nearest within 6 days, per-orbit retained."""
    if not s1_path.exists():
        raise SystemExit(f"[FATAL] S1 features not found: {s1_path}. Run extract_s1_features.py first.")
    s1 = pd.read_csv(s1_path)
    s1["date"] = pd.to_datetime(s1["date"])
    rows["date_dt"] = pd.to_datetime(rows["date"])
    # merge_asof per field, nearest within 6 days
    rows = pd.merge_asof(
        rows.sort_values("date_dt"),
        s1.sort_values("date"),
        left_on="date_dt", right_on="date",
        by="field", direction="nearest",
        tolerance=pd.Timedelta(days=6),
        suffixes=("", "_s1")
    )
    rows["s1_dt"] = (rows.date_dt - rows.date_s1).dt.days.astype(float)
    rows["s1_missing"] = rows["s1_vv_db"].isna().astype(float)
    # fill missing S1 with 0 but flagged
    for c in ["s1_vv_db", "s1_vh_db", "s1_vh_minus_vv_db"]:
        rows[c] = rows[c].fillna(0.0)
    return rows


def prepare_features(df, feature_cols, train_idx):
    """Standardize from TRAIN rows only."""
    tr = df.iloc[train_idx]
    x = df[feature_cols].to_numpy(float)
    med = np.nanmedian(tr[feature_cols].to_numpy(float), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x = np.where(np.isfinite(x), x, med)
    mu = np.nanmean(x[train_idx], axis=0)
    sd = np.nanstd(x[train_idx], axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (x - mu) / sd, sd


def evaluate_ridge(df, train_idx, test_idx, feature_cols, target="ndvi"):
    X, _ = prepare_features(df, feature_cols, train_idx)
    y = df[target].to_numpy(float)
    model = Ridge(alpha=10.0).fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    return metrics(y[test_idx], pred), pred


def evaluate_hgb(df, train_idx, test_idx, feature_cols, target="ndvi"):
    X, _ = prepare_features(df, feature_cols, train_idx)
    y = df[target].to_numpy(float)
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_depth=5,
        min_samples_leaf=10, random_state=SEED
    ).fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    return metrics(y[test_idx], pred), pred


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    # Verify provenance
    if not S1_PROV.exists():
        raise SystemExit("[FATAL] S1 provenance not found. Must declare before first read.")
    with open(S1_PROV) as f:
        prov = json.load(f)
    print(f"[S1 provenance] stage_label={prov.get('stage_label')} source_root={prov.get('source_root')}")

    # Load base data
    series, weather = load_series(
        ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv",
        ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"
    )
    rows = build_rows(series, weather)
    rows["cal_minus_th"] = rows["cal_pred"] - rows["th_pred"]

    # Merge S1
    rows_s1 = merge_s1(rows, S1_PATH)
    n_s1_matched = rows_s1["s1_missing"].eq(0).sum()
    print(f"[S1 merge] rows={len(rows_s1)}, S1-matched={n_s1_matched} ({n_s1_matched/len(rows_s1)*100:.1f}%)")

    # Feature sets
    base_cols = E1_FEATURES + E2_FEATURES + ["cal_minus_th"]
    s1_cols = base_cols + ["s1_vv_db", "s1_vh_db", "s1_vh_minus_vv_db", "s1_dt", "s1_missing",
                           "s1_platform", "s1_orbit_state", "s1_relative_orbit"]

    # One-hot encode S1 categorical
    for cat in ["s1_platform", "s1_orbit_state"]:
        dummies = pd.get_dummies(rows_s1[cat], prefix=cat)
        rows_s1 = pd.concat([rows_s1, dummies], axis=1)
        s1_cols.extend(dummies.columns.tolist())

    # Train/test split (leave-year-out 2025)
    tr = np.flatnonzero(rows_s1.year.to_numpy() < TEST_YEAR)
    te = np.flatnonzero(rows_s1.year.to_numpy() == TEST_YEAR)
    y = rows_s1.ndvi.to_numpy()

    # Calendar and AGDD baselines (no S1, same as E1)
    cal_mae = metrics(y[te], rows_s1.cal_pred.to_numpy()[te])
    agdd_mae = metrics(y[te], rows_s1.th_pred.to_numpy()[te])

    results = {
        "claim": "[L1/L2] NDVI gap-fill with declared Stage-2 S1 features; NO stress claim",
        "source": "scratch/s1_provenance.json (S1 GRD VV/VH, per-orbit, nearest ±6d)",
        "data": {
            "n_total": int(len(rows_s1)), "n_train": int(len(tr)), "n_test": int(len(te)),
            "n_fields": int(rows_s1.field.nunique()), "test_year": TEST_YEAR,
            "s1_matched_frac": float(n_s1_matched / len(rows_s1)),
            "git_sha": "ea97d10",  # will be overwritten
            "series_sha256": sha256(ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv"),
            "tensor_sha256": sha256(ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"),
            "s1_sha256": sha256(S1_PATH)
        },
        "baselines_no_S1": {"calendar": cal_mae, "thermal_AGDD": agdd_mae},
        "with_S1": {}
    }

    # Ridge with S1
    ridge_s1, pred_ridge_s1 = evaluate_ridge(rows_s1, tr, te, s1_cols)
    results["with_S1"]["ridge"] = ridge_s1
    # HGB with S1
    hgb_s1, pred_hgb_s1 = evaluate_hgb(rows_s1, tr, te, s1_cols)
    results["with_S1"]["hgb"] = hgb_s1

    # Paired delta vs calendar
    results["paired_vs_calendar"] = {
        "ridge": paired_delta(y[te], rows_s1.cal_pred.to_numpy()[te], pred_ridge_s1),
        "hgb": paired_delta(y[te], rows_s1.cal_pred.to_numpy()[te], pred_hgb_s1)
    }

    # By gap bins
    results["by_gap"] = {}
    gap_days = rows_s1.gap_days.to_numpy()
    for lab, lo, hi in [("<=15", 1, 15), ("16-30", 16, 30), ("31-60", 31, 60)]:
        m = (gap_days >= lo) & (gap_days <= hi)
        if m.sum() == 0:
            continue
        results["by_gap"][lab] = {"n": int(m.sum()),
            "calendar": metrics(y[m], rows_s1.cal_pred.to_numpy()[m]),
            "ridge_S1": metrics(y[m], pred_ridge_s1[m]),
            "hgb_S1": metrics(y[m], pred_hgb_s1[m]),
            "paired_vs_calendar": {
                "ridge": paired_delta(y[m], rows_s1.cal_pred.to_numpy()[m], pred_ridge_s1[m]),
                "hgb": paired_delta(y[m], rows_s1.cal_pred.to_numpy()[m], pred_hgb_s1[m])}}

    # LOFO ridge with S1
    lofo = []
    for fid in sorted(rows_s1.field.unique()):
        itr = np.flatnonzero((rows_s1.field.to_numpy() != fid) & (rows_s1.year.to_numpy() < TEST_YEAR))
        ite = np.flatnonzero(rows_s1.field.to_numpy() == fid)
        if len(itr) < 50 or len(ite) == 0:
            continue
        m, p = evaluate_ridge(rows_s1, itr, ite, s1_cols)
        lofo.append({"field": int(fid), "n": int(len(ite)), "MAE": m["MAE"], "R2": m["R2"]})
    if lofo:
        lf = pd.DataFrame(lofo)
        results["lofo_ridge_S1"] = {"n_fields": len(lf),
            "MAE_mean": float(lf.MAE.mean()), "MAE_std": float(lf.MAE.std()),
            "R2_mean": float(lf.R2.mean()), "per_field": lofo}

    # Git SHA
    try:
        import subprocess
        results["data"]["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        pass

    # Save
    out_json = out / "e3_s1_integration_metrics.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({
        "baselines_no_S1": {"calendar": cal_mae["MAE"], "AGDD": agdd_mae["MAE"]},
        "with_S1": {"ridge_MAE": ridge_s1["MAE"], "hgb_MAE": hgb_s1["MAE"]},
        "paired_vs_calendar": {
            "ridge_delta": results["paired_vs_calendar"]["ridge"]["delta_MAE"],
            "ridge_CI": results["paired_vs_calendar"]["ridge"]["CI95"],
            "hgb_delta": results["paired_vs_calendar"]["hgb"]["delta_MAE"],
            "hgb_CI": results["paired_vs_calendar"]["hgb"]["CI95"]},
        "by_gap": {k: {"n": v["n"],
            "cal_MAE": v["calendar"]["MAE"], "ridge_MAE": v["ridge_S1"]["MAE"],
            "hgb_MAE": v["hgb_S1"]["MAE"]} for k, v in results["by_gap"].items()}
    }, indent=2))

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # MAE by gap
    fig, ax = plt.subplots(figsize=(8, 4.6))
    gaps = list(results["by_gap"].keys())
    x = np.arange(len(gaps))
    cal = [results["by_gap"][g]["calendar"]["MAE"] for g in gaps]
    rdg = [results["by_gap"][g]["ridge_S1"]["MAE"] for g in gaps]
    hgb = [results["by_gap"][g]["hgb_S1"]["MAE"] for g in gaps]
    ax.bar(x - 0.25, cal, 0.2, label="calendar")
    ax.bar(x, rdg, 0.2, label="ridge+S1")
    ax.bar(x + 0.25, hgb, 0.2, label="HGB+S1")
    for i, g in enumerate(gaps):
        ax.text(i, max(cal[i], rdg[i], hgb[i]), f"n={results['by_gap'][g]['n']}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{g} d" for g in gaps])
    ax.set_ylabel("MAE (NDVI)"); ax.legend(); ax.set_title("E3: S1 integration — MAE by gap length (2025 holdout)")
    fig.tight_layout(); fig.savefig(out / "fig_e3_s1_by_gap.png", dpi=130); plt.close(fig)

    # Paired delta forest plot
    fig, ax = plt.subplots(figsize=(8, 4.6))
    models = ["ridge", "hgb"]
    for i, m in enumerate(models):
        d = results["paired_vs_calendar"][m]
        ax.errorbar(d["delta_MAE"], i, xerr=[[d["delta_MAE"] - d["CI95"][0]], [d["CI95"][1] - d["delta_MAE"]]],
                    fmt="o", capsize=4, label=f"{m} (better_frac={d['better_frac']:.2f})")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
    ax.set_xlabel("ΔMAE (model - calendar); <0 = model better")
    ax.set_title("E3: S1 models paired vs calendar (2025 holdout)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "fig_e3_s1_paired_delta.png", dpi=130); plt.close(fig)

    # Update state.json
    statep = out / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {}
    state["completed"] = list(set(state.get("completed", []) + ["E3_S1_integration_E1E2"]))
    state["e3_s1"] = {
        "ridge_MAE": ridge_s1["MAE"], "hgb_MAE": hgb_s1["MAE"],
        "calendar_MAE": cal_mae["MAE"],
        "ridge_vs_cal_delta": results["paired_vs_calendar"]["ridge"]["delta_MAE"],
        "ridge_vs_cal_CI": results["paired_vs_calendar"]["ridge"]["CI95"],
        "hgb_vs_cal_delta": results["paired_vs_calendar"]["hgb"]["delta_MAE"],
        "hgb_vs_cal_CI": results["paired_vs_calendar"]["hgb"]["CI95"],
        "lofo_ridge_S1_MAE_mean": results.get("lofo_ridge_S1", {}).get("MAE_mean"),
        "S1_matched_frac": results["data"]["s1_matched_frac"]}
    statep.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())