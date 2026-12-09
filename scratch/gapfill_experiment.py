#!/usr/bin/env python
"""Scratch, resumable propose-and-test experiment: predict real HLS NDVI.

E1 (gap-fill): held-out-year 2025 NDVI at an observed date is reconstructed from
its nearest observed neighbours, using calendar-time interpolation, thermal-time
(AGDD) interpolation, and a learned residual model. No same-day optical data is
used — this is the "between dates" (cloud gap) scenario.

E2 (cross-sensor surrogate): same-day NDVI is predicted from NDMI, L30 TOA BT,
S30 red-edge and thermal time. SAVI/EVI2/red/nir are excluded because they carry
the same information as the target (circularity guard). This is a surrogate of
an observed index, NOT a stress product and NOT METRIC ET.

Data (read-only): the verified HLS zarr-derived field_timeseries.csv and the
verified Stage-1 tensor.npz (AGDD/tmean). Claim ceiling [L1/L2]. All outputs
land in git-ignored scratch/results/gapfill/. No gate, no production edit.
"""
import argparse
import hashlib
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
DEFAULT_TS = ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv"
DEFAULT_TENSOR = ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"
DEFAULT_OUT = ROOT / "scratch/results/gapfill"
SEED = 0
MAX_GAP_DAYS = 60  # beyond this a gap is unassessable (Research/15_)
TEST_YEAR = 2025


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if y.size == 0:
        return {"n": 0}
    e = p - y
    ss_res, ss_tot = float(np.sum(e ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(y.size),
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else None,
        "bias": float(np.mean(e)),
        "median_AE": float(np.median(np.abs(e))),
    }


def load_series(ts_path, tensor_path):
    if not ts_path.exists():
        raise SystemExit(f"[FATAL] missing real input: {ts_path}")
    if not tensor_path.exists():
        raise SystemExit(f"[FATAL] missing verified Stage-1 tensor: {tensor_path}")
    df = pd.read_csv(ts_path)
    need = {"field", "date", "NDVI"}
    if not need.issubset(df.columns):
        raise SystemExit(f"[FATAL] field_timeseries.csv missing columns {need - set(df.columns)}")
    df["date"] = pd.to_datetime(df["date"])
    # NDVI is the per-pixel-median index from field_timeseries.csv; never re-derive.
    # 57 dual L30/S30 dates: collapse by date-mean, never double-count.
    agg = {"NDVI": "mean", "NDMI": "mean", "SAVI": "mean", "EVI2": "mean"}
    for c in ("BT_K", "RENDVI", "valid_frac", "ndvi_valid_frac", "n_pixels_valid", "n_pixels_2px"):
        if c in df.columns:
            agg[c] = "mean"
    # sensor provenance per (field, date): which sensors contributed
    src = df.groupby(["field", "date"])["sensor"].agg(lambda s: sorted(set(s.astype(str))))
    cnt = df.groupby(["field", "date"])["sensor"].nunique()
    series = df.groupby(["field", "date"], as_index=False).agg(agg).sort_values(["field", "date"])
    series["sensor_sources"] = series.apply(lambda r: src.loc[(r["field"], r["date"])], axis=1)
    series["sensor_count"] = series.apply(lambda r: int(cnt.loc[(r["field"], r["date"])]), axis=1)
    ten = np.load(tensor_path, allow_pickle=True)
    fields = [str(x) for x in ten["fields"]]
    weather = {}
    for fid in fields:
        dates = ten[f"f{fid}_daily_dates"]
        weather[int(fid)] = {
            "agdd": dict(zip(dates, ten[f"f{fid}_agdd"].astype(float))),
            "tmean": dict(zip(dates, ten[f"f{fid}_tmean"].astype(float))),
        }
    return series, weather


def build_rows(series, weather):
    """One row per (field, observed date) with neighbour-based predictors."""
    rows = []
    for fid, g in series.groupby("field"):
        g = g.reset_index(drop=True)
        if fid not in weather:
            continue
        w = weather[fid]
        dates = g["date"].dt.strftime("%Y-%m-%d").tolist()
        ndvi = g["NDVI"].to_numpy(float)
        agdd = np.array([w["agdd"].get(d, np.nan) for d in dates])
        tmean = np.array([w["tmean"].get(d, np.nan) for d in dates])
        valid = np.isfinite(ndvi)
        idx = np.flatnonzero(valid)
        for i in range(len(g)):
            if not valid[i] or not np.isfinite(agdd[i]):
                continue
            prev = idx[idx < i]
            nxt = idx[idx > i]
            if prev.size == 0 or nxt.size == 0:
                continue
            p, n = int(prev[-1]), int(nxt[0])
            dt_total = (g["date"].iloc[n] - g["date"].iloc[p]).days
            dt_before = (g["date"].iloc[i] - g["date"].iloc[p]).days
            if dt_total <= 0 or dt_total > MAX_GAP_DAYS:
                continue
            agdd_total = agdd[n] - agdd[p]
            if not np.isfinite(agdd_total) or agdd_total <= 0:
                continue
            w_cal = dt_before / dt_total
            w_th = (agdd[i] - agdd[p]) / agdd_total
            if not np.isfinite(w_th):
                continue
            doy = g["date"].iloc[i].dayofyear
            row = {
                "field": int(fid), "date": dates[i], "year": int(g["date"].iloc[i].year),
                "prev_date": str(g["date"].iloc[p].date()), "next_date": str(g["date"].iloc[n].date()),
                "sensor_sources": g["sensor_sources"].iloc[i] if "sensor_sources" in g else [],
                "sensor_count": int(g["sensor_count"].iloc[i]) if "sensor_count" in g else 1,
                "doy": int(doy), "gap_days": int(dt_total), "dt_before": int(dt_before),
                "ndvi": float(ndvi[i]), "ndvi_prev": float(ndvi[p]), "ndvi_next": float(ndvi[n]),
                "cal_pred": float(ndvi[p] + w_cal * (ndvi[n] - ndvi[p])),
                "th_pred": float(ndvi[p] + w_th * (ndvi[n] - ndvi[p])),
                "persist_pred": float(ndvi[p]),
                "agdd_t": float(agdd[i]), "agdd_gap": float(agdd_total),
                "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
                "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
                "tmean": float(tmean[i]) if np.isfinite(tmean[i]) else np.nan,
                "ndmi": float(g["NDMI"].iloc[i]) if np.isfinite(g["NDMI"].iloc[i]) else np.nan,
                "bt_k": float(g["BT_K"].iloc[i]) if "BT_K" in g and np.isfinite(g["BT_K"].iloc[i]) else np.nan,
                "rendvi": float(g["RENDVI"].iloc[i]) if "RENDVI" in g and np.isfinite(g["RENDVI"].iloc[i]) else np.nan,
            }
            rows.append(row)
    return pd.DataFrame(rows)


E1_FEATURES = ["cal_pred", "th_pred", "gap_days", "dt_before", "ndvi_prev", "ndvi_next",
               "agdd_gap", "doy_sin", "doy_cos", "agdd_t"]
E2_FEATURES = ["ndmi", "bt_k", "rendvi", "tmean", "doy_sin", "doy_cos", "agdd_t"]


def fit_predict(train, test, features, model):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr = train[features].to_numpy(float)
    Xte = test[features].to_numpy(float)
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    if model == "ridge":
        reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=SEED))
    elif model == "hgb":
        reg = HistGradientBoostingRegressor(max_iter=80, max_depth=3, learning_rate=0.06,
                                           min_samples_leaf=20, l2_regularization=1.0,
                                           random_state=SEED)
    else:
        raise ValueError(model)
    reg.fit(Xtr, train["ndvi"].to_numpy(float))
    return reg.predict(Xte)


def run(out_dir, ts_path, tensor_path, do_lofo=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    series, weather = load_series(ts_path, tensor_path)
    rows = build_rows(series, weather)
    if rows.empty:
        raise SystemExit("[FATAL] no usable neighbour pairs — check inputs")
    train, test = rows[rows.year < TEST_YEAR].copy(), rows[rows.year == TEST_YEAR].copy()
    if train.empty or test.empty:
        raise SystemExit(f"[FATAL] empty train/test split ({len(train)}/{len(test)})")
    result = {
        "claim": "[L1/L2 — prediction of a real observed index; NOT stress detection, NOT METRIC ET]",
        "data": {"field_timeseries": str(ts_path), "sha256": sha256(ts_path),
                 "stage1_tensor": str(tensor_path), "sha256_tensor": sha256(tensor_path),
                 "n_fields": int(rows.field.nunique()), "n_pairs": int(len(rows)),
                 "n_train": int(len(train)), "n_test": int(len(test)),
                 "test_year": TEST_YEAR, "max_gap_days": MAX_GAP_DAYS},
        "env": {"seed": SEED, "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.executable, "pandas": pd.__version__},
        "E1": {}, "E2": {}, "lofo": {},
    }
    # ---- E1: neighbour-based gap-fill ----
    pred = {"calendar": test["cal_pred"].to_numpy(), "thermal_AGDD": test["th_pred"].to_numpy(),
            "persistence": test["persist_pred"].to_numpy()}
    for name in ("ridge", "hgb"):
        pred[f"learned_{name}"] = fit_predict(train, test, E1_FEATURES, name)
    result["E1"]["holdout_2025"] = {k: metrics(test["ndvi"], v) for k, v in pred.items()}
    result["E1"]["by_gap_days"] = {}
    bins = [("<=15", 0, 15), ("16-30", 16, 30), (">30", 31, MAX_GAP_DAYS)]
    for label, lo, hi in bins:
        m = (test.gap_days >= lo) & (test.gap_days <= hi)
        result["E1"]["by_gap_days"][label] = {
            k: metrics(test.loc[m, "ndvi"], v[m]) for k, v in pred.items()}
    # Leave-one-field-out for the best linear model (generalization check).
    if do_lofo:
        lofo = []
        for fid, gtest in test.groupby("field"):
            gtrain = train[train.field != fid]
            if gtrain.empty:
                continue
            p = fit_predict(gtrain, gtest, E1_FEATURES, "ridge")
            lofo.append(metrics(gtest["ndvi"], p))
        good = [m for m in lofo if m.get("n", 0)]
        if good:
            result["lofo"] = {
                "model": "ridge", "n_fields": len(good),
                "MAE_mean": float(np.mean([m["MAE"] for m in good])),
                "MAE_std": float(np.std([m["MAE"] for m in good])),
                "R2_mean": float(np.mean([m["R2"] for m in good if m["R2"] is not None])),
                "calendar_MAE_mean": float(np.mean([metrics(g["ndvi"], g["cal_pred"])["MAE"]
                                                    for _, g in test.groupby("field")])),
            }
    # ---- E2: same-day cross-sensor NDVI surrogate ----
    e2_train = train[np.isfinite(train["ndmi"]) & np.isfinite(train["ndvi"])].copy()
    e2_test = test[np.isfinite(test["ndmi"]) & np.isfinite(test["ndvi"])].copy()
    if not e2_train.empty and not e2_test.empty:
        e2_pred = {"ridge": fit_predict(e2_train, e2_test, E2_FEATURES, "ridge"),
                   "hgb": fit_predict(e2_train, e2_test, E2_FEATURES, "hgb")}
        result["E2"]["holdout_2025"] = {k: metrics(e2_test["ndvi"], v) for k, v in e2_pred.items()}
        e2_pred["observed"] = e2_test["ndvi"].to_numpy()
        pd.DataFrame({"field": e2_test.field, "date": e2_test.date, "ndvi_obs": e2_test.ndvi,
                      "ndvi_pred_ridge": e2_pred["ridge"], "ndvi_pred_hgb": e2_pred["hgb"]}).to_csv(
            out_dir / "e2_predictions_2025.csv", index=False)
    pd.DataFrame({**{"date": test.date.values, "field": test.field.values,
                     "ndvi_obs": test.ndvi.values}, **pred}).to_csv(
        out_dir / "e1_predictions_2025.csv", index=False)
    rows.to_csv(out_dir / "dataset.csv", index=False)

    # ---- PNGs (numeric analysis above; figures only for final human judgement) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e1 = result["E1"]["holdout_2025"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key in zip(axes, ["calendar", "thermal_AGDD", "learned_hgb"]):
        m = e1[key]
        ax.scatter(test.ndvi, pred[key], s=8, alpha=0.35)
        lim = [float(min(test.ndvi.min(), pred[key].min())), float(max(test.ndvi.max(), pred[key].max()))]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(f"{key}\nMAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} R2={m['R2']:.3f} n={m['n']}")
        ax.set_xlabel("observed NDVI (2025 holdout)")
        ax.set_ylabel("predicted NDVI")
    fig.suptitle("E1 — real HLS NDVI gap-fill, leave-year-out 2025 (Stage-0/1 inputs)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_e1_scatter.png", dpi=130)
    plt.close(fig)

    labels = list(bins_name := [b[0] for b in bins])
    keys = ["calendar", "thermal_AGDD", "persistence", "learned_ridge", "learned_hgb"]
    x = np.arange(len(labels)); w = 0.16
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for j, k in enumerate(keys):
        vals = [result["E1"]["by_gap_days"][lab][k].get("MAE", np.nan) for lab in labels]
        ax.bar(x + (j - 2) * w, vals, w, label=k)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("MAE (NDVI)")
    ax.set_title("E1 — error by neighbour gap length (2025 holdout)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out_dir / "fig_e1_gap_bins.png", dpi=130)
    plt.close(fig)

    if "holdout_2025" in result["E2"]:
        e2 = result["E2"]["holdout_2025"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
        for ax, key in zip(axes, ["ridge", "hgb"]):
            m = e2[key]
            ax.scatter(e2_test.ndvi, e2_pred[key], s=8, alpha=0.35)
            lim = [float(min(e2_test.ndvi.min(), e2_pred[key].min())),
                   float(max(e2_test.ndvi.max(), e2_pred[key].max()))]
            ax.plot(lim, lim, "r--", lw=1)
            ax.set_title(f"{key}\nMAE={m['MAE']:.4f} R2={m['R2']:.3f} n={m['n']}")
            ax.set_xlabel("observed NDVI"); ax.set_ylabel("predicted NDVI")
        fig.suptitle("E2 — cross-sensor NDVI surrogate, 2025 holdout (no red/nir/SAVI/EVI2)")
        fig.tight_layout(); fig.savefig(out_dir / "fig_e2_scatter.png", dpi=130)
        plt.close(fig)

    # One field, one season: observed points vs held-out predictions.
    fid = int(test.field.value_counts().index[0])
    g = test[test.field == fid].sort_values("date")
    gpos = pd.Series(np.arange(len(test)), index=test.index).loc[g.index].to_numpy()
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(pd.to_datetime(g.date), g.ndvi, "o-", ms=3, lw=0.8, label="observed NDVI")
    ax.plot(pd.to_datetime(g.date), g.cal_pred, "s", ms=3, alpha=0.8, label="calendar interp")
    ax.plot(pd.to_datetime(g.date), g.th_pred, "^", ms=3, alpha=0.8, label="AGDD interp")
    ax.plot(pd.to_datetime(g.date), pred["learned_hgb"][gpos], "x", ms=3, alpha=0.8, label="learned")
    ax.set_title(f"Field {fid}, 2025 — every point held out and reconstructed from neighbours")
    ax.set_ylabel("NDVI"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out_dir / "fig_e1_field_timeseries.png", dpi=130)
    plt.close(fig)

    # ---- resumable state for the propose-and-test loop ----
    state = {
        "updated_utc": pd.Timestamp.utcnow().isoformat(),
        "git_sha": result["env"]["git_sha"], "seed": SEED,
        "completed": ["E1_holdout_year", "E1_gap_bins", "E1_lofo", "E2_cross_sensor", "figures"],
        "best_E1": min(e1, key=lambda k: e1[k]["MAE"]),
        "e1_mae_calendar": e1["calendar"]["MAE"],
        "e1_mae_best": min(m["MAE"] for m in e1.values()),
        "open_experiments": [
            "E3: add declared Stage-2 S1 VV/VH per-orbit features to E1/E2 (provenance record required first)",
            "E4: ETaDaily surrogate vs METRIC — circularity guard: exclude thermal/LST-family inputs",
            "E5: physics-constrained learned model (GDD monotonic growth prior) and ablation",
        ],
        "next_action": "Read metrics.json; if best MAE < calendar MAE on 2025 and LOFO agrees, promote E1 as L1 result; else change features/model and rerun.",
        "claim_ceiling": "L2",
    }
    (out_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"E1_holdout_2025": e1, "lofo": result["lofo"],
                      "E2_holdout_2025": result["E2"].get("holdout_2025", {})}, indent=2))
    print(f"[done] outputs: {out_dir}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--field-timeseries", default=str(DEFAULT_TS))
    ap.add_argument("--tensor", default=str(DEFAULT_TENSOR))
    ap.add_argument("--no-lofo", action="store_true")
    args = ap.parse_args(argv)
    run(Path(args.out_dir), Path(args.field_timeseries), Path(args.tensor), not args.no_lofo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
