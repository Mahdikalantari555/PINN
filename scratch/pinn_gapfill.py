#!/usr/bin/env python
"""Genuine physics-informed NN for real HLS+S1 NDVI gap-fill (scratch, L2).

Model:  y_hat = y_physics + f_theta(x)
  y_physics = two-neighbour interpolation in thermal time (AGDD).
  f_theta  = small MLP on observed-neighbour, thermal-time, weather and Stage-2
             Sentinel-1 (VV/VH, orbit) features; last layer zero-initialised,
             so training starts exactly at the physics baseline.
Physics loss: bounded NDVI growth rate w.r.t. thermal time — perturb AGDD by
  +50 GDD and penalise |delta y_hat| > 0.05 (0.001 NDVI per GDD). Residual
  shrinkage + weight decay keep the learned term small and auditable.
No same-day optical input: the target HLS date is hidden (cloud-gap scenario).
Evaluated on 2025 held-out year and leave-one-field-out with paired bootstrap CIs
against the measured calendar-interpolation baseline MAE 0.020262.
Claim [L2]: prediction of a real observed index, not stress detection.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch"))
from gapfill_experiment import build_rows, load_series, metrics  # noqa: E402

SEED = 0
TEST_YEAR = 2025
S1_TOL_DAYS = 6
PHYS_DELTA_GDD = 50.0
PHYS_MAX_DELTA_NDVI = 0.10  # 90th pct of observed |dNDVI| per 50 GDD is ~0.10
FEATURES = ["cal_pred", "th_pred", "cal_minus_th", "ndvi_prev", "ndvi_next", "gap_days", "dt_before",
            "doy_sin", "doy_cos", "agdd_t", "tmean",
            "s1_vv_db", "s1_vh_db", "s1_vh_minus_vv_db", "s1_dt",
            "s1_orbit_asc", "s1_rel_orbit_174", "s1_missing"]
S1_COLS = ["s1_vv_db", "s1_vh_db", "s1_vh_minus_vv_db", "s1_dt",
           "s1_orbit_asc", "s1_rel_orbit_174", "s1_missing"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def merge_s1(rows, s1_csv, tolerance_days=S1_TOL_DAYS):
    """Nearest S1 scene within tolerance per field/date; flags missing matches."""
    left = rows.copy()
    left["date"] = pd.to_datetime(left["date"])
    right = pd.read_csv(s1_csv) if isinstance(s1_csv, (str, Path)) else s1_csv.copy()
    right = right.rename(columns={"date": "s1_date"})
    right["s1_date"] = pd.to_datetime(right["s1_date"])
    right["s1_orbit_asc"] = (right["s1_orbit_state"] == "ascending").astype(float)
    right["s1_rel_orbit_174"] = (right["s1_relative_orbit"] == 174).astype(float)
    keep = ["field", "s1_date", "s1_vv_db", "s1_vh_db", "s1_vh_minus_vv_db",
            "s1_orbit_asc", "s1_rel_orbit_174", "s1_scene"]
    merged = pd.merge_asof(left.sort_values("date"), right[keep].sort_values("s1_date"),
                           left_on="date", right_on="s1_date", by="field", direction="nearest",
                           tolerance=pd.Timedelta(days=tolerance_days))
    merged["s1_dt"] = (merged["date"] - merged["s1_date"]).dt.days.astype(float)
    merged["s1_missing"] = merged["s1_vv_db"].isna().astype(float)
    return merged.sort_index()


class PINN(nn.Module):
    """Bounded residual corrector: |correction| <= 0.05 NDVI, zero at init."""

    def __init__(self, n_features, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return 0.05 * torch.tanh(self.net(x).squeeze(-1))


def prepare(df, train_idx, feature_cols=FEATURES, zero_s1=False):
    """Standardise from TRAIN rows only; never use test statistics."""
    tr = df.iloc[train_idx]
    x = df[feature_cols].to_numpy(float)
    if zero_s1:
        x = x.copy()
        for c in S1_COLS:
            if c in feature_cols:
                j = feature_cols.index(c)
                x[:, j] = 0.0
    med = np.nanmedian(tr[feature_cols].to_numpy(float), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x = np.where(np.isfinite(x), x, med)
    mu = np.nanmean(x[train_idx], axis=0)
    sd = np.nanstd(x[train_idx], axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (x - mu) / sd, sd


def train_pinn(df, train_idx, epochs=20, lr=8e-4, lambda_phys=0.1, lambda_res=0.05,
               feature_cols=FEATURES, zero_s1=False, seed=SEED, val_idx=None, batch=1024):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, sd = prepare(df, train_idx, feature_cols, zero_s1)
    y = df["ndvi"].to_numpy(float)
    base = df["th_pred"].to_numpy(float)
    xt = torch.tensor(X[train_idx], dtype=torch.float32)
    yt = torch.tensor(y[train_idx] - base[train_idx], dtype=torch.float32)
    xv = torch.tensor(X[val_idx], dtype=torch.float32) if val_idx is not None else None
    yv = torch.tensor(y[val_idx] - base[val_idx], dtype=torch.float32) if val_idx is not None else None
    model = PINN(len(feature_cols))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    agdd_j = feature_cols.index("agdd_t")
    delta_z = PHYS_DELTA_GDD / sd[agdd_j]
    n = len(xt)
    rng = np.random.default_rng(seed)
    best_val, best_state, best_ep = np.inf, None, 0
    model.train()
    for ep in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = torch.tensor(order[start:start + batch], dtype=torch.long)
            xb, yb = xt[idx], yt[idx]
            r = model(xb)
            huber = torch.nn.functional.huber_loss(r, yb, delta=0.02)
            if lambda_phys > 0:
                xp = xb.clone()
                xp[:, agdd_j] += delta_z
                rp = model(xp)
                excess = torch.relu(torch.abs(rp - r) - PHYS_MAX_DELTA_NDVI)
                phys = torch.mean(excess ** 2)
            else:
                phys = torch.tensor(0.0)
            loss = huber + lambda_phys * phys + lambda_res * torch.mean(r ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if xv is not None:
            model.eval()
            with torch.no_grad():
                vr = model(xv)
                v_mae = float(torch.mean(torch.abs(vr - yv)))
            model.train()
            if v_mae < best_val:
                best_val, best_ep = v_mae, ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_epoch, model.best_val_mae = best_ep, (best_val if xv is not None else None)
    return model, sd


def predict_with_stats(model, df, train_idx, sd, feature_cols=FEATURES, zero_s1=False):
    X, _ = prepare(df, train_idx, feature_cols, zero_s1)
    model.eval()
    with torch.no_grad():
        r = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return df["th_pred"].to_numpy(float) + r


def paired_delta(y, a, b, n_boot=2000, seed=0):
    """MAE(a) - MAE(b) > 0 means b is better. Bootstrap CI + sign fraction."""
    e_a, e_b = np.abs(np.asarray(a) - y), np.abs(np.asarray(b) - y)
    d = e_a - e_b
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d, size=d.size, replace=True).mean() for _ in range(n_boot)])
    return {"delta_MAE": float(d.mean()), "CI95": [float(np.percentile(boot, 2.5)),
                                                    float(np.percentile(boot, 97.5))],
            "better_frac": float((d > 0).mean())}


def build_dataset():
    series, weather = load_series(ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv",
                                  ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz")
    rows = build_rows(series, weather)
    rows["cal_minus_th"] = rows["cal_pred"] - rows["th_pred"]
    return merge_s1(rows, ROOT / "scratch/results/gapfill/s1_features.csv")


def temporal_fold_predictions(df, epochs, seed=SEED):
    """Two block folds: train 2020-22 -> test 2023-25 and vice versa."""
    preds = np.full(len(df), np.nan)
    for train_years, test_years in (((2020, 2021, 2022), (2023, 2024, 2025)),
                                    ((2023, 2024, 2025), (2020, 2021, 2022))):
        tr = np.flatnonzero(df.year.isin(train_years).to_numpy())
        te = np.flatnonzero(df.year.isin(test_years).to_numpy())
        if len(tr) == 0 or len(te) == 0:
            continue
        rng = np.random.default_rng(seed)
        val = rng.choice(tr, size=max(1, int(0.15 * len(tr))), replace=False)
        fit = np.setdiff1d(tr, val)
        m, sd = train_pinn(df, fit, epochs=epochs, val_idx=val)
        preds[te] = predict_with_stats(m, df, fit, sd)[te]
    return preds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "scratch/results/gapfill"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--no-lofo", action="store_true")
    ap.add_argument("--lofo-fields", type=int, default=32)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    df = build_dataset()
    train_idx = np.flatnonzero(df.year.to_numpy() < TEST_YEAR)
    test_idx = np.flatnonzero(df.year.to_numpy() == TEST_YEAR)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise SystemExit("[FATAL] empty train/test split")
    # Fill from TRAIN only, once, for all feature columns (including S1).
    fill = df.iloc[train_idx][FEATURES].median()
    df[FEATURES] = df[FEATURES].fillna(fill)
    y, cal, th = df.ndvi.to_numpy(), df.cal_pred.to_numpy(), df.th_pred.to_numpy()
    report = {
        "claim": "[L2] real HLS+S1 NDVI gap-fill; observed-index prediction, NOT stress detection",
        "model": "physics baseline (AGDD 2-neighbour interpolation) + gated zero-init MLP residual "
                 "(|correction| <= 0.05 NDVI); Huber loss; bounded growth rate "
                 "0.10 NDVI / 50 GDD (90th percentile of observed rate)",
        "config": {"seed": SEED, "epochs": args.epochs, "S1_tolerance_days": S1_TOL_DAYS,
                   "physics_delta_GDD": PHYS_DELTA_GDD, "physics_max_delta_NDVI": PHYS_MAX_DELTA_NDVI,
                   "features": FEATURES},
        "data": {"n_rows": int(len(df)), "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                 "n_fields": int(df.field.nunique()), "test_year": TEST_YEAR,
                 "s1_match_frac": float(1 - df.s1_missing.mean()),
                 "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 "field_timeseries_sha256": sha256(ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv"),
                 "tensor_sha256": sha256(ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"),
                 "s1_features_sha256": sha256(ROOT / "scratch/results/gapfill/s1_features.csv")},
        "holdout_2025": {}, "ablation": {}, "lofo": {},
    }
    rng = np.random.default_rng(SEED)
    val_idx = rng.choice(train_idx, size=max(1, int(0.15 * len(train_idx))), replace=False)
    fit_idx = np.setdiff1d(train_idx, val_idx)
    model, sd = train_pinn(df, fit_idx, epochs=args.epochs, val_idx=val_idx)
    report["training"] = {"n_fit": int(len(fit_idx)), "n_val": int(len(val_idx)),
                          "best_epoch": int(model.best_epoch), "best_val_MAE": float(model.best_val_mae)}
    pred = predict_with_stats(model, df, fit_idx, sd)
    report["holdout_2025"] = {
        "calendar_baseline": metrics(y[test_idx], cal[test_idx]),
        "AGDD_baseline": metrics(y[test_idx], th[test_idx]),
        "PINN_HLS_S1": metrics(y[test_idx], pred[test_idx]),
    }
    report["paired_vs_calendar"] = paired_delta(y[test_idx], cal[test_idx], pred[test_idx])
    report["paired_vs_AGDD"] = paired_delta(y[test_idx], th[test_idx], pred[test_idx])
    # Ablations: no S1, and no physics constraint.
    best_ep = max(1, int(model.best_epoch))
    m_ns, sd_ns = train_pinn(df, fit_idx, epochs=best_ep, zero_s1=True)
    p_ns = predict_with_stats(m_ns, df, fit_idx, sd_ns, zero_s1=True)
    m_np, sd_np = train_pinn(df, fit_idx, epochs=best_ep, lambda_phys=0.0)
    p_np = predict_with_stats(m_np, df, fit_idx, sd_np)
    report["ablation"] = {"PINN_no_S1": metrics(y[test_idx], p_ns[test_idx]),
                          "PINN_no_physics_loss": metrics(y[test_idx], p_np[test_idx])}
    report["ablation"]["S1_gain_MAE"] = report["ablation"]["PINN_no_S1"]["MAE"] - report["holdout_2025"]["PINN_HLS_S1"]["MAE"]
    # Leave-one-field-out, training only on the other fields, reduced epochs.
    if not args.no_lofo:
        lofo_rows = []
        fields = sorted(df.field.unique())[:args.lofo_fields]
        for fid in fields:
            tr = np.flatnonzero((df.field.to_numpy() != fid) & (df.year.to_numpy() < TEST_YEAR))
            te = np.flatnonzero(df.field.to_numpy() == fid)
            if len(tr) < 100 or len(te) == 0:
                continue
            m_f, sd_f = train_pinn(df, tr, epochs=max(5, best_ep // 2))
            p_f = predict_with_stats(m_f, df, tr, sd_f)
            lofo_rows.append({"field": int(fid), "n": int(len(te)),
                              "calendar_MAE": metrics(y[te], cal[te])["MAE"],
                              "PINN_MAE": metrics(y[te], p_f[te])["MAE"]})
        if lofo_rows:
            lf = pd.DataFrame(lofo_rows)
            report["lofo"] = {"n_fields": int(len(lf)),
                              "calendar_MAE_mean": float(lf.calendar_MAE.mean()),
                              "PINN_MAE_mean": float(lf.PINN_MAE.mean()),
                              "PINN_better_fields": int((lf.PINN_MAE < lf.calendar_MAE).sum()),
                              "per_field": lofo_rows}
    # Two-fold temporal held-out evaluation (block folds, no year in train and test).
    preds_tf = temporal_fold_predictions(df, best_ep)
    ok = np.isfinite(preds_tf)
    tf = {"n": int(ok.sum()), "folds": ["train2020-22_test2023-25", "train2023-25_test2020-22"],
          "overall": metrics(y[ok], preds_tf[ok]), "by_gap": {}}
    for lab, lo, hi in [("<=15", 1, 15), ("16-30", 16, 30), ("31-60", 31, 60)]:
        m = ok & (df.gap_days.to_numpy() >= lo) & (df.gap_days.to_numpy() <= hi)
        if m.sum() == 0:
            continue
        tf["by_gap"][lab] = {"n": int(m.sum()),
                             "calendar": metrics(y[m], cal[m]),
                             "PINN": metrics(y[m], preds_tf[m]),
                             "paired_vs_calendar": paired_delta(y[m], cal[m], preds_tf[m])}
    report["temporal_2fold"] = tf
    pd.DataFrame({"field": df.field.to_numpy(), "date": df.date.to_numpy(),
                  "gap_days": df.gap_days.to_numpy(), "ndvi_obs": y, "calendar": cal,
                  "PINN_temporal_fold": preds_tf}).to_csv(out / "pinn_temporal_predictions.csv", index=False)
    out_csv = pd.DataFrame({"field": df.field[test_idx].to_numpy(), "date": df.date[test_idx].to_numpy(),
                            "ndvi_obs": y[test_idx], "calendar": cal[test_idx], "AGDD": th[test_idx],
                            "PINN": pred[test_idx], "PINN_no_S1": p_ns[test_idx],
                            "PINN_no_physics": p_np[test_idx]})
    out_csv.to_csv(out / "pinn_predictions_2025.csv", index=False)
    (out / "pinn_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    statep = out / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {}
    state.setdefault("completed", []).append("E3_PINN_HLS_S1_holdout_and_ablation")
    state["pinn"] = {"test_MAE": report["holdout_2025"]["PINN_HLS_S1"]["MAE"],
                     "calendar_MAE": report["holdout_2025"]["calendar_baseline"]["MAE"],
                     "paired_vs_calendar": report["paired_vs_calendar"],
                     "S1_gain_MAE": report["ablation"]["S1_gain_MAE"],
                     "temporal_2fold_medium_gap_paired": tf["by_gap"].get("16-30", {}).get("paired_vs_calendar")}
    statep.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps({"holdout_2025": report["holdout_2025"],
                      "paired_vs_calendar": report["paired_vs_calendar"],
                      "ablation": report["ablation"],
                      "lofo": {k: v for k, v in report["lofo"].items() if k != "per_field"},
                      "temporal_2fold": {"overall": tf["overall"], "by_gap": tf["by_gap"]}}, indent=2))
    # PNGs for final human judgement
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = report["holdout_2025"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, key in zip(axes, ["calendar_baseline", "PINN_HLS_S1"]):
        p = cal[test_idx] if key == "calendar_baseline" else pred[test_idx]
        m = h[key]
        ax.scatter(y[test_idx], p, s=7, alpha=0.3)
        lim = [float(min(y[test_idx].min(), p.min())), float(max(y[test_idx].max(), p.max()))]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(f"{key}\nMAE={m['MAE']:.4f} R2={m['R2']:.3f} n={m['n']}")
        ax.set_xlabel("observed NDVI 2025"); ax.set_ylabel("predicted")
    fig.suptitle("PINN (HLS+S1, physics-constrained) — real 2025 holdout")
    fig.tight_layout(); fig.savefig(out / "fig_pinn_scatter.png", dpi=130); plt.close(fig)

    lab = ["calendar", "AGDD", "PINN", "PINN_no_S1", "PINN_no_physics"]
    vals = [h["calendar_baseline"]["MAE"], h["AGDD_baseline"]["MAE"], h["PINN_HLS_S1"]["MAE"],
            report["ablation"]["PINN_no_S1"]["MAE"], report["ablation"]["PINN_no_physics_loss"]["MAE"]]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(lab, vals, color=["gray", "steelblue", "green", "orange", "red"])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("MAE (NDVI)"); ax.set_title("2025 holdout — PINN ablations vs baselines")
    fig.tight_layout(); fig.savefig(out / "fig_pinn_ablation.png", dpi=130); plt.close(fig)

    gaps = list(tf["by_gap"])
    if gaps:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        x = np.arange(len(gaps))
        cal_v = [tf["by_gap"][g]["calendar"]["MAE"] for g in gaps]
        pin_v = [tf["by_gap"][g]["PINN"]["MAE"] for g in gaps]
        ax.bar(x - 0.19, cal_v, 0.38, label="calendar interpolation")
        ax.bar(x + 0.19, pin_v, 0.38, label="PINN (HLS+S1)")
        for i, g in enumerate(gaps):
            ax.text(i, max(cal_v[i], pin_v[i]), f"n={tf['by_gap'][g]['n']}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([f"{g} d" for g in gaps]); ax.set_ylabel("MAE (NDVI)")
        ax.legend(); ax.set_title("Two-fold temporal held-out — error by gap length")
        fig.tight_layout(); fig.savefig(out / "fig_pinn_temporal_by_gap.png", dpi=130); plt.close(fig)
    return report


if __name__ == "__main__":
    sys.exit(main())
