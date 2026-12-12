#!/usr/bin/env python
"""E5: Physics-constrained learned model with GDD monotonic growth prior.

Hypothesis: A model constrained by monotonic NDVI growth w.r.t. AGDD during
the vegetative phase will beat calendar interpolation on medium/long gaps.

Baseline to beat: calendar interpolation MAE 0.01916 (2025 holdout).
Data: HLS-derived field_timeseries.csv + Stage-1 tensor (AGDD).
Claim: [L2] prediction of observed NDVI only; no stress claim.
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch"))
from gapfill_experiment import (
    load_series, build_rows, metrics,
    sha256, SEED, MAX_GAP_DAYS, TEST_YEAR, E1_FEATURES
)
from pinn_gapfill import paired_delta

DEFAULT_TS = ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv"
DEFAULT_TENSOR = ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"
OUT_DIR = ROOT / "scratch/results/gapfill"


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


def fit_isotonic_agdd(train_df, test_df, agdd_col="agdd_t"):
    """Isotonic regression on AGDD -> NDVI (monotonic growth prior)."""
    x_tr = train_df[agdd_col].to_numpy(float)
    y_tr = train_df["ndvi"].to_numpy(float)
    x_te = test_df[agdd_col].to_numpy(float)
    ok = np.isfinite(x_tr) & np.isfinite(y_tr)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(x_tr[ok], y_tr[ok])
    return iso.predict(x_te)


def fit_ridge_monotone(df, train_idx, test_idx, feature_cols, agdd_col_idx, lambda_mono=1.0):
    """Ridge with soft monotonicity penalty on AGDD feature."""
    X, sd = prepare_features(df, feature_cols, train_idx)
    y = df["ndvi"].to_numpy(float)
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    from scipy.optimize import minimize

    n_features = X_tr.shape[1]
    def loss(w):
        pred = X_tr @ w
        mse = np.mean((pred - y_tr) ** 2)
        ridge = 10.0 * np.sum(w ** 2)
        agdd_tr = X_tr[:, agdd_col_idx]
        order = np.argsort(agdd_tr)
        pred_sorted = pred[order]
        grad = np.diff(pred_sorted) / np.maximum(np.diff(agdd_tr[order]), 1e-8)
        mono_pen = lambda_mono * np.mean(np.maximum(0, -grad) ** 2)
        return mse + ridge + mono_pen

    w0 = np.zeros(n_features)
    res = minimize(loss, w0, method="L-BFGS-B", options={"maxiter": 500})
    w_opt = res.x
    pred_te = X_te @ w_opt
    return metrics(y_te, pred_te), pred_te


def fit_hgb_with_prior(df, train_idx, test_idx, feature_cols):
    """HGB with AGDD monotonicity via feature engineering."""
    X, sd = prepare_features(df, feature_cols, train_idx)
    y = df["ndvi"].to_numpy(float)
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    agdd_col_idx = feature_cols.index("agdd_t")
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(X_tr[:, agdd_col_idx], y_tr)
    iso_tr = iso.predict(X_tr[:, agdd_col_idx]).reshape(-1, 1)
    iso_te = iso.predict(X_te[:, agdd_col_idx]).reshape(-1, 1)

    X_tr_aug = np.hstack([X_tr, iso_tr])
    X_te_aug = np.hstack([X_te, iso_te])

    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_depth=5,
        min_samples_leaf=10, random_state=SEED
    ).fit(X_tr_aug, y_tr)
    pred = model.predict(X_te_aug)
    return metrics(y_te, pred), pred


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    series, weather = load_series(DEFAULT_TS, DEFAULT_TENSOR)
    rows = build_rows(series, weather)
    rows["cal_minus_th"] = rows["cal_pred"] - rows["th_pred"]

    base_cols = E1_FEATURES + ["cal_minus_th"]

    tr = np.flatnonzero(rows.year.to_numpy() < TEST_YEAR)
    te = np.flatnonzero(rows.year.to_numpy() == TEST_YEAR)
    y = rows.ndvi.to_numpy()

    cal_mae = metrics(y[te], rows.cal_pred.to_numpy()[te])
    agdd_mae = metrics(y[te], rows.th_pred.to_numpy()[te])

    results = {
        "claim": "[L2] NDVI gap-fill with GDD monotonic growth prior; NO stress claim",
        "source": "scratch/gapfill_experiment.py data pipeline (verified zarr + Stage-1 tensor)",
        "data": {
            "n_total": int(len(rows)), "n_train": int(len(tr)), "n_test": int(len(te)),
            "n_fields": int(rows.field.nunique()), "test_year": TEST_YEAR,
            "git_sha": None,
            "series_sha256": sha256(DEFAULT_TS),
            "tensor_sha256": sha256(DEFAULT_TENSOR)
        },
        "baselines_no_prior": {"calendar": cal_mae, "thermal_AGDD": agdd_mae},
        "with_prior": {}
    }

    # 1. Isotonic regression on AGDD (pure physics prior)
    iso_pred = fit_isotonic_agdd(rows.iloc[tr], rows.iloc[te])
    results["with_prior"]["isotonic_AGDD"] = metrics(y[te], iso_pred)

    # 2. Ridge with soft monotonicity penalty
    mono_mae, mono_pred = fit_ridge_monotone(rows, tr, te, base_cols, base_cols.index("agdd_t"), lambda_mono=1.0)
    results["with_prior"]["ridge_monotone"] = mono_mae

    # 3. HGB with isotonic AGDD as feature
    hgb_mae, hgb_pred = fit_hgb_with_prior(rows, tr, te, base_cols)
    results["with_prior"]["hgb_isotonic_feature"] = hgb_mae

    # Paired delta vs calendar
    results["paired_vs_calendar"] = {
        "isotonic_AGDD": paired_delta(y[te], rows.cal_pred.to_numpy()[te], iso_pred),
        "ridge_monotone": paired_delta(y[te], rows.cal_pred.to_numpy()[te], mono_pred),
        "hgb_isotonic_feature": paired_delta(y[te], rows.cal_pred.to_numpy()[te], hgb_pred)
    }

    # By gap bins (evaluate on test subset only)
    results["by_gap"] = {}
    gap_days_te = rows.gap_days.to_numpy()[te]
    y_te = y[te]
    cal_te = rows.cal_pred.to_numpy()[te]
    for lab, lo, hi in [("<=15", 1, 15), ("16-30", 16, 30), ("31-60", 31, 60)]:
        m = (gap_days_te >= lo) & (gap_days_te <= hi)
        if m.sum() == 0:
            continue
        results["by_gap"][lab] = {"n": int(m.sum()),
            "calendar": metrics(y_te[m], cal_te[m]),
            "isotonic_AGDD": metrics(y_te[m], iso_pred[m]),
            "ridge_monotone": metrics(y_te[m], mono_pred[m]),
            "hgb_isotonic_feature": metrics(y_te[m], hgb_pred[m]),
            "paired_vs_calendar": {
                "isotonic_AGDD": paired_delta(y_te[m], cal_te[m], iso_pred[m]),
                "ridge_monotone": paired_delta(y_te[m], cal_te[m], mono_pred[m]),
                "hgb_isotonic_feature": paired_delta(y_te[m], cal_te[m], hgb_pred[m])}}

    # LOFO
    lofo = []
    for fid in sorted(rows.field.unique()):
        itr = np.flatnonzero((rows.field.to_numpy() != fid) & (rows.year.to_numpy() < TEST_YEAR))
        ite = np.flatnonzero(rows.field.to_numpy() == fid)
        if len(itr) < 50 or len(ite) == 0:
            continue
        iso_pred_lofo = fit_isotonic_agdd(rows.iloc[itr], rows.iloc[ite])
        lofo.append({"field": int(fid), "n": int(len(ite)),
                     "isotonic_AGDD_MAE": metrics(y[ite], iso_pred_lofo)["MAE"],
                     "calendar_MAE": metrics(y[ite], rows.cal_pred.to_numpy()[ite])["MAE"]})
    if lofo:
        lf = pd.DataFrame(lofo)
        results["lofo"] = {"n_fields": len(lf),
            "isotonic_AGDD_MAE_mean": float(lf.isotonic_AGDD_MAE.mean()),
            "isotonic_AGDD_MAE_std": float(lf.isotonic_AGDD_MAE.std()),
            "calendar_MAE_mean": float(lf.calendar_MAE.mean()),
            "per_field": lofo}

    try:
        import subprocess
        results["data"]["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        pass

    out_json = out / "e5_physics_prior_metrics.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(json.dumps({
        "baselines_no_prior": {"calendar": cal_mae["MAE"], "AGDD": agdd_mae["MAE"]},
        "with_prior": {
            "isotonic_AGDD_MAE": results["with_prior"]["isotonic_AGDD"]["MAE"],
            "ridge_monotone_MAE": results["with_prior"]["ridge_monotone"]["MAE"],
            "hgb_isotonic_feature_MAE": results["with_prior"]["hgb_isotonic_feature"]["MAE"]
        },
        "paired_vs_calendar": {
            k: {"delta": v["delta_MAE"], "CI": v["CI95"], "better_frac": v["better_frac"]}
            for k, v in results["paired_vs_calendar"].items()
        },
        "by_gap": {k: {"n": v["n"],
            "cal_MAE": v["calendar"]["MAE"],
            "iso_MAE": v["isotonic_AGDD"]["MAE"],
            "ridge_mono_MAE": v["ridge_monotone"]["MAE"],
            "hgb_iso_MAE": v["hgb_isotonic_feature"]["MAE"]} for k, v in results["by_gap"].items()}
    }, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.6))
    gaps = list(results["by_gap"].keys())
    x = np.arange(len(gaps))
    cal = [results["by_gap"][g]["calendar"]["MAE"] for g in gaps]
    iso = [results["by_gap"][g]["isotonic_AGDD"]["MAE"] for g in gaps]
    ridge = [results["by_gap"][g]["ridge_monotone"]["MAE"] for g in gaps]
    hgb = [results["by_gap"][g]["hgb_isotonic_feature"]["MAE"] for g in gaps]
    width = 0.2
    ax.bar(x - 1.5*width, cal, width, label="calendar")
    ax.bar(x - 0.5*width, iso, width, label="isotonic AGDD")
    ax.bar(x + 0.5*width, ridge, width, label="ridge monotone")
    ax.bar(x + 1.5*width, hgb, width, label="HGB + iso feature")
    for i, g in enumerate(gaps):
        ax.text(i, max(cal[i], iso[i], ridge[i], hgb[i]), f"n={results['by_gap'][g]['n']}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{g} d" for g in gaps])
    ax.set_ylabel("MAE (NDVI)"); ax.legend(); ax.set_title("E5: GDD monotonic prior — MAE by gap length (2025 holdout)")
    fig.tight_layout(); fig.savefig(out / "fig_e5_prior_by_gap.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    models = ["isotonic_AGDD", "ridge_monotone", "hgb_isotonic_feature"]
    for i, m in enumerate(models):
        d = results["paired_vs_calendar"][m]
        ax.errorbar(d["delta_MAE"], i, xerr=[[d["delta_MAE"] - d["CI95"][0]], [d["CI95"][1] - d["delta_MAE"]]],
                    fmt="o", capsize=4, label=f"{m} (better_frac={d['better_frac']:.2f})")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
    ax.set_xlabel("ΔMAE (model - calendar); <0 = model better")
    ax.set_title("E5: Physics-prior models paired vs calendar (2025 holdout)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "fig_e5_prior_paired_delta.png", dpi=130); plt.close(fig)

    statep = out / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {}
    state["completed"] = list(set(state.get("completed", []) + ["E5_physics_constrained_GDD_prior"]))
    state["e5_physics_prior"] = {
        "isotonic_AGDD_MAE": results["with_prior"]["isotonic_AGDD"]["MAE"],
        "ridge_monotone_MAE": results["with_prior"]["ridge_monotone"]["MAE"],
        "hgb_isotonic_feature_MAE": results["with_prior"]["hgb_isotonic_feature"]["MAE"],
        "calendar_MAE": cal_mae["MAE"],
        "iso_vs_cal_delta": results["paired_vs_calendar"]["isotonic_AGDD"]["delta_MAE"],
        "iso_vs_cal_CI": results["paired_vs_calendar"]["isotonic_AGDD"]["CI95"],
        "ridge_mono_vs_cal_delta": results["paired_vs_calendar"]["ridge_monotone"]["delta_MAE"],
        "ridge_mono_vs_cal_CI": results["paired_vs_calendar"]["ridge_monotone"]["CI95"],
        "hgb_iso_vs_cal_delta": results["paired_vs_calendar"]["hgb_isotonic_feature"]["delta_MAE"],
        "hgb_iso_vs_cal_CI": results["paired_vs_calendar"]["hgb_isotonic_feature"]["CI95"],
        "lofo_iso_MAE_mean": results.get("lofo", {}).get("isotonic_AGDD_MAE_mean")}
    statep.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())