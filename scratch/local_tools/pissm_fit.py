#!/usr/bin/env python
"""
Reduced PISSM fit on a local channel CSV (e.g. output of field_timeseries.py).

Reduced model: logistic B(t) ≈ 1/(1+odds0·exp(-κ·α·t)) with b_from_savi observations.
NOTE: this is the same Stage-0 shortcut as scratch/pissm_scratch.py (ignores senescence/s
in fitting). Full daily integrator + profile likelihood refines this next. Use AFTER G1;
outputs are diagnostic, L2, and never production.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .common import b_from_savi, write_json, git_sha, utc_now
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import b_from_savi, write_json, git_sha, utc_now

CHI2_1_95 = 3.841458820984124  # χ²(1, 0.95); used if scipy is unavailable


def load_channel(csv_path, field, sensor, value_col="SAVI"):
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df[(df["field"] == int(field)) & (df["sensor"].str.upper() == sensor.upper())].sort_values("date")
    if df.empty:
        raise SystemExit(f"no rows for field={field} sensor={sensor} in {csv_path}")
    t0 = df["date"].min()
    acq = (df["date"] - t0).dt.days.to_numpy()
    return acq, b_from_savi(df[value_col].to_numpy(dtype=float)), df


def _sse_grid(kappa_vals, alpha_vals, t, b_obs):
    b0, odds0 = 0.05, 19.0
    prod = np.outer(kappa_vals, alpha_vals).ravel()
    b_pred = 1.0 / (1.0 + odds0 * np.exp(-np.outer(prod, t)))
    sse = np.sum((b_pred - b_obs[None, :]) ** 2, axis=1)
    return sse.reshape(len(kappa_vals), len(alpha_vals))


def fit_reduced(acq, b_obs, t_max=250, n_kappa=28, n_alpha=13):
    kappa_vals = np.linspace(0.008, 0.035, n_kappa)
    alpha_vals = np.linspace(0.70, 1.30, n_alpha)
    t, y = acq.astype(float), np.asarray(b_obs, dtype=float)
    mask = (t <= t_max) & np.isfinite(y) & (y > 0.02) & (y < 0.95)
    t, y = t[mask], y[mask]
    if len(t) < 5:
        raise SystemExit(f"insufficient usable points ({len(t)}) for fit")
    sse = _sse_grid(kappa_vals, alpha_vals, t, y)
    i, j = np.unravel_index(np.argmin(sse), sse.shape)
    kappa_hat, alpha_hat, sse_min = float(kappa_vals[i]), float(alpha_vals[j]), float(sse[i, j])
    # Profile-κ CI: refit α at each κ; ΔSSE ≤ χ²(1,0.95)
    profile = sse.min(axis=1)
    thr = sse_min + CHI2_1_95
    ok = np.where(profile <= thr)[0]
    if len(ok):
        ci = (float(kappa_vals[ok.min()]), float(kappa_vals[ok.max()]))
    else:
        ci = (float("nan"), float("nan"))
    return {"kappa_hat": kappa_hat, "alpha_hat": alpha_hat, "kappa_ci95": list(ci),
            "sse_min": sse_min, "n_obs_used": int(len(t)), "t_max": int(t_max),
            "grid": {"kappa": [float(x) for x in kappa_vals], "alpha": [float(x) for x in alpha_vals]},
            "profile_sse": [float(x) for x in profile]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, help="field_timeseries.csv path")
    ap.add_argument("--field", required=True, type=int)
    ap.add_argument("--sensor", default="L30", choices=["L30", "S30"])
    ap.add_argument("--value-col", default="SAVI")
    ap.add_argument("--t-max", type=int, default=250)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    acq, b_obs, df = load_channel(args.csv, args.field, args.sensor, args.value_col)
    result = fit_reduced(acq, b_obs, t_max=args.t_max)
    result.update({"field": args.field, "sensor": args.sensor.upper(), "created_utc": utc_now(),
                   "git_sha": git_sha(),
                   "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
                   "claim_level": "[design-only] Stage-0 shortcut fit — NOT D3 on real data yet"})
    out = Path(args.out) if args.out else Path(f"scratch/results/local_run/pissm_fit/field_{args.field}_{args.sensor.upper()}.json")
    write_json(out, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
