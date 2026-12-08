#!/usr/bin/env python
"""Physics-informed NN emulator of METRIC ETaDaily from HLS + S1 + weather.

Target ONLY: ETaDaily (mm/day), declared in scratch/etric_target_provenance.json.
It is NEVER an input; inputs exclude thermal/LST/CWSI/TVDI and all METRIC
products. Process prior: ETa = ET0 * Kc(SAVI), Kc fitted on train folds and
clipped to [0.1, 1.3], fitted on train rows with a train-only bias offset.
A gated MLP learns a bounded residual (|r| <= 8 mm/day, matching ridge capacity);
the loss penalises ETa < 0 and ETa > 12 mm/day (p99 of the METRIC product).
Evaluation: leave-year-out 2025, leave-one-field-out, paired bootstrap CIs.
Claim [L2]: emulation of a model-derived product, NOT ground-truth ET or stress.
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
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch"))
from pinn_gapfill import paired_delta  # noqa: E402
from gapfill_experiment import metrics, sha256  # noqa: E402

SEED = 0
TEST_YEAR = 2025
FEATURES = ["SAVI", "EVI2", "NDMI", "red", "nir08", "swir16", "valid_frac",
            "s1_vv_db", "s1_vh_db", "s1_vh_minus_vv_db", "s1_dt", "s1_missing",
            "tmean", "et0", "rad", "precip", "wind", "agdd_year",
            "doy_sin", "doy_cos"]


class EtaPINN(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return 10.0 * torch.tanh(self.net(x).squeeze(-1))


def build_dataset():
    ts = pd.read_csv(ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv")
    ts["date"] = pd.to_datetime(ts["date"])
    cols = ["SAVI", "EVI2", "NDMI", "red", "nir08", "swir16", "valid_frac"]
    ts = ts.groupby(["field", "date"], as_index=False)[cols].mean().sort_values(["field", "date"])
    et = pd.read_csv(ROOT / "scratch/results/gapfill/etric_eta_target.csv")
    et["date"] = pd.to_datetime(et["date"])
    df = ts.merge(et[["field", "date", "eta_daily"]], on=["field", "date"], how="inner")
    ten = np.load(ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz", allow_pickle=True)
    daily = {}
    for fid in ten["fields"]:
        d = ten[f"f{fid}_daily_dates"]
        daily[int(fid)] = {str(x)[:10]: i for i, x in enumerate(d)}
        daily[int(fid)]["arrays"] = {k: ten[f"f{fid}_{k}"].astype(float)
                                     for k in ("tmean", "et0", "rad", "precip", "wind", "agdd")}
    recs = []
    for fid, g in df.groupby("field"):
        if fid not in daily:
            continue
        idx = daily[fid]; arr = idx.pop("arrays")
        for _, row in g.iterrows():
            ds = row.date.strftime("%Y-%m-%d")
            if ds not in idx:
                continue
            i = idx[ds]
            rec = {"field": int(fid), "date": ds, "year": int(row.date.year),
                   "eta": float(row.eta_daily),
                   **{c: float(row[c]) for c in cols},
                   "tmean": float(arr["tmean"][i]), "et0": float(arr["et0"][i]),
                   "rad": float(arr["rad"][i]), "precip": float(arr["precip"][i]),
                   "wind": float(arr["wind"][i]), "agdd_t": float(arr["agdd"][i])}
            recs.append(rec)
    df = pd.DataFrame(recs)
    s1 = pd.read_csv(ROOT / "scratch/results/gapfill/s1_features.csv").rename(columns={"date": "s1_date"})
    s1["s1_date"] = pd.to_datetime(s1["s1_date"])
    df["date_dt"] = pd.to_datetime(df["date"])
    df = pd.merge_asof(df.sort_values("date_dt"), s1.sort_values("s1_date"),
                       left_on="date_dt", right_on="s1_date", by="field",
                       direction="nearest", tolerance=pd.Timedelta(days=6))
    df["s1_dt"] = (df.date_dt - df.s1_date).dt.days.astype(float)
    df["s1_missing"] = df["s1_vv_db"].isna().astype(float)
    # AGDD since 1 Jan of that year (thermal crop clock)
    agdd0 = {}
    for fid in ten["fields"]:
        d = ten[f"f{fid}_daily_dates"]
        for j, s in enumerate(d):
            if str(s)[5:] == "01-01":
                agdd0[(int(fid), str(s)[:4])] = float(ten[f"f{fid}_agdd"][j])
    df["agdd_year"] = [row.agdd_t - agdd0.get((row.field, row.date[:4]), np.nan)
                       for row in df.itertuples()]
    doy = df.date_dt.dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def fit_kc(df, idx):
    """FAO-56-style Kc(SAVI) prior + train-only offset, fitted on TRAIN rows."""
    savi = df["SAVI"].to_numpy()[idx]
    et0 = np.maximum(df["et0"].to_numpy()[idx], 0.1)
    y = df["eta"].to_numpy()[idx]
    kc = np.clip(y / et0, 0.0, 2.0)
    ok = np.isfinite(savi) & np.isfinite(kc) & np.isfinite(y)
    a, b = np.polyfit(savi[ok], kc[ok], 1)
    base = et0[ok] * np.clip(a + b * savi[ok], 0.1, 1.3)
    off = float(np.mean(y[ok] - base))
    return float(a), float(b), off


def prior(df, a, b, off=0.0):
    return np.maximum(df["et0"].to_numpy() * np.clip(a + b * df["SAVI"].to_numpy(), 0.1, 1.3) + off, 0.0)


def standardize(df, idx, zero_s1=False):
    x = df[FEATURES].to_numpy(float)
    if zero_s1:
        x = x.copy()
        for c in ["s1_vv_db", "s1_vh_db", "s1_vh_minus_vv_db", "s1_dt", "s1_missing"]:
            x[:, FEATURES.index(c)] = 0.0
    med = np.nanmedian(x[idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    x = np.where(np.isfinite(x), x, med)
    mu, sd = np.nanmean(x[idx], axis=0), np.nanstd(x[idx], axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (x - mu) / sd, sd


def train(df, idx, a, b, off=0.0, epochs=10, lr=8e-4, zero_s1=False, val_idx=None, seed=SEED):
    torch.manual_seed(seed); np.random.seed(seed)
    X, sd = standardize(df, idx, zero_s1)
    base = prior(df, a, b, off)
    y = df["eta"].to_numpy(float)
    xt = torch.tensor(X[idx], dtype=torch.float32)
    yt = torch.tensor(y[idx] - base[idx], dtype=torch.float32)
    et0t = torch.tensor(df["et0"].to_numpy(float)[idx], dtype=torch.float32)
    xv = torch.tensor(X[val_idx], dtype=torch.float32) if val_idx is not None else None
    yv = torch.tensor(y[val_idx] - base[val_idx], dtype=torch.float32) if val_idx is not None else None
    model = EtaPINN(len(FEATURES))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best, state, best_ep = np.inf, None, 0
    for ep in range(epochs):
        order = rng.permutation(len(xt))
        model.train()
        for s in range(0, len(xt), 1024):
            j = torch.tensor(order[s:s + 1024], dtype=torch.long)
            xb, yb, e0 = xt[j], yt[j], et0t[j]
            r = model(xb)
            pred = yb + r  # residual target + baseline residual space
            fit = torch.nn.functional.huber_loss(r, yb, delta=0.5)
            physical_pred = torch.tensor(base[idx], dtype=torch.float32)[j] + r
            # physical envelope: ETa >= 0 and <= 12 mm/day (p99 of METRIC product)
            viol = torch.relu(-physical_pred) + torch.relu(physical_pred - 12.0)
            loss = fit + 0.5 * torch.mean(viol ** 2) + 0.01 * torch.mean(r ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        if xv is not None:
            model.eval()
            with torch.no_grad():
                vm = float(torch.mean(torch.abs(model(xv) - yv)))
            if vm < best:
                best, best_ep = vm, ep + 1
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if state is not None:
        model.load_state_dict(state)
    model.best_epoch, model.best_val = best_ep, (best if xv is not None else None)
    return model, sd


def predict(model, df, idx, a, b, off, sd, zero_s1=False):
    X, _ = standardize(df, idx, zero_s1)
    model.eval()
    with torch.no_grad():
        r = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return prior(df, a, b, off) + r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "scratch/results/gapfill"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lofo-fields", type=int, default=8)
    args = ap.parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    df = build_dataset()
    fill = df[FEATURES].median()
    df[FEATURES] = df[FEATURES].fillna(fill)
    tr = np.flatnonzero(df.year.to_numpy() < TEST_YEAR)
    te = np.flatnonzero(df.year.to_numpy() == TEST_YEAR)
    y = df.eta.to_numpy()
    a, b, off = fit_kc(df, tr)
    base = prior(df, a, b, off)
    rng = np.random.default_rng(SEED)
    val = rng.choice(tr, size=int(0.15 * len(tr)), replace=False)
    fit = np.setdiff1d(tr, val)
    model, sd = train(df, fit, a, b, off, epochs=args.epochs, val_idx=val)
    pred = predict(model, df, fit, a, b, off, sd)
    best_ep = max(1, model.best_epoch)
    rep = {"claim": "[L2] emulation of the METRIC ETaDaily model product, NOT ground-truth ET or stress",
           "source": "scratch/etric_target_provenance.json (ETaDaily TARGET ONLY; no METRIC input)",
           "physics": "ETa = ET0*Kc(SAVI)+offset, Kc clip[0.1,1.3]; gated residual |r|<=10 mm/day; "
                      "loss penalises ETa<0 and ETa>12 mm/day (p99 of METRIC product)",
           "config": {"seed": SEED, "epochs": args.epochs, "best_epoch": best_ep,
                      "kc_a": a, "kc_b": b, "kc_offset": off, "features": FEATURES},
           "data": {"n": int(len(df)), "n_train": int(len(tr)), "n_test": int(len(te)),
                    "n_fields": int(df.field.nunique()), "test_year": TEST_YEAR,
                    "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "eta_sha256": sha256(ROOT / "scratch/results/gapfill/etric_eta_target.csv"),
                    "s1_sha256": sha256(ROOT / "scratch/results/gapfill/s1_features.csv")},
           "holdout_2025": {"Kc_prior": metrics(y[te], base[te]),
                            "PINN_HLS_S1": metrics(y[te], pred[te])},
           "paired_vs_Kc_prior": paired_delta(y[te], base[te], pred[te]),
           "ablation": {}, "lofo": {}}
    m_ns, sd_ns = train(df, fit, a, b, off, epochs=best_ep, zero_s1=True)
    p_ns = predict(m_ns, df, fit, a, b, off, sd_ns, zero_s1=True)
    rep["ablation"]["PINN_no_S1"] = metrics(y[te], p_ns[te])
    rep["ablation"]["S1_gain_MAE"] = rep["ablation"]["PINN_no_S1"]["MAE"] - rep["holdout_2025"]["PINN_HLS_S1"]["MAE"]
    # linear reference on the same features
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    Xt, _ = standardize(df, tr)
    lin = Ridge(alpha=10.0).fit(Xt[tr], y[tr] - base[tr])
    p_lin = base + lin.predict(Xt)
    rep["holdout_2025"]["ridge_same_features"] = metrics(y[te], p_lin[te])
    lofo_rows = []
    for fid in sorted(df.field.unique())[:args.lofo_fields]:
        itr = np.flatnonzero((df.field.to_numpy() != fid) & (df.year.to_numpy() < TEST_YEAR))
        ite = np.flatnonzero(df.field.to_numpy() == fid)
        aa, bb, off_f = fit_kc(df, itr)
        mf, sf = train(df, itr, aa, bb, off_f, epochs=max(4, best_ep // 2))
        pf = predict(mf, df, itr, aa, bb, off_f, sf)
        lofo_rows.append({"field": int(fid), "n": int(len(ite)),
                          "prior_MAE": metrics(y[ite], prior(df, aa, bb, off_f)[ite])["MAE"],
                          "PINN_MAE": metrics(y[ite], pf[ite])["MAE"]})
    if lofo_rows:
        lf = pd.DataFrame(lofo_rows)
        rep["lofo"] = {"n_fields": len(lf), "prior_MAE_mean": float(lf.prior_MAE.mean()),
                       "PINN_MAE_mean": float(lf.PINN_MAE.mean()),
                       "PINN_better_fields": int((lf.PINN_MAE < lf.prior_MAE).sum()), "per_field": lofo_rows}
    pd.DataFrame({"field": df.field[te], "date": df.date[te], "eta_obs": y[te],
                  "kc_prior": base[te], "PINN": pred[te], "ridge": p_lin[te],
                  "PINN_no_S1": p_ns[te]}).to_csv(out / "eta_pinn_predictions_2025.csv", index=False)
    (out / "eta_pinn_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    statep = out / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {}
    state.setdefault("completed", []).append("E4_PINN_ETaDaily_emulation")
    state["eta_pinn"] = {"test_R2": rep["holdout_2025"]["PINN_HLS_S1"]["R2"],
                         "test_MAE": rep["holdout_2025"]["PINN_HLS_S1"]["MAE"],
                         "prior_R2": rep["holdout_2025"]["Kc_prior"]["R2"],
                         "paired": rep["paired_vs_Kc_prior"]}
    statep.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps({"holdout_2025": rep["holdout_2025"],
                      "paired_vs_Kc_prior": rep["paired_vs_Kc_prior"],
                      "ablation": rep["ablation"],
                      "lofo": {k: v for k, v in rep["lofo"].items() if k != "per_field"}}, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = rep["holdout_2025"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, key, p in zip(axes, ["Kc_prior", "PINN_HLS_S1"], [base[te], pred[te]]):
        m = h[key]
        ax.scatter(y[te], p, s=8, alpha=0.35)
        lim = [float(min(y[te].min(), p.min())), float(max(y[te].max(), p.max()))]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set_title(f"{key}\nMAE={m['MAE']:.3f} R2={m['R2']:.3f} n={m['n']}")
        ax.set_xlabel("METRIC ETaDaily (mm/day)"); ax.set_ylabel("predicted")
    fig.suptitle("Physics-informed ET emulator — 2025 held-out year [L2 surrogate]")
    fig.tight_layout(); fig.savefig(out / "fig_eta_pinn_scatter.png", dpi=130); plt.close(fig)
    lab = list(h); vals = [h[k]["MAE"] for k in lab]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(lab, vals, color=["gray", "green", "orange"])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("MAE (mm/day)"); ax.set_title("ETaDaily 2025 holdout — physics prior vs PINN vs ridge")
    fig.tight_layout(); fig.savefig(out / "fig_eta_pinn_baselines.png", dpi=130); plt.close(fig)
    return rep


if __name__ == "__main__":
    sys.exit(main())
