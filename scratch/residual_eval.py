"""Honest evaluation harness for the label-free residual model (Phase A1).

Artificial masked-gap protocol: contiguous 15/30/60-day blocks are masked from
observed NDVI series; masked values are NEVER fed as inputs. Predictions are
written to a contract CSV and scored MAE/RMSE/R2/bias overall + by gap bin + by field.
The calendar (day-of-year climatology) baseline is re-run through this harness.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
DEFAULT_TS = ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv"
DEFAULT_OUT = ROOT / "scratch/results/residual_eval"

GAP_BINS = [15, 30, 60]


def make_masks(df, seed=0, block_days=(15, 30, 60), n_per_field=3):
    """Return a DataFrame of masked rows (field,date,ndvi_obs,gap_days,split).
    Masked values excluded from input series."""
    rng = np.random.default_rng(seed)
    rows = []
    for field, g in df.groupby("field"):
        g = g.sort_values("date").reset_index(drop=True)
        dates = pd.to_datetime(g["date"]).values
        # candidate start indices: ensure block fits
        for bd in block_days:
            for _ in range(n_per_field):
                # pick a start such that block length <= bd days
                # choose random index, mask contiguous calendar days up to bd
                if len(g) < 5:
                    continue
                start = int(rng.integers(0, max(1, len(g) - bd // 7)))
                # mask bd days starting at start (in row index space approx)
                idx = list(range(start, min(start + max(1, bd // 7 + 1), len(g))))
                for i in idx:
                    rows.append({"field": field, "date": g.loc[i, "date"],
                                 "ndvi_obs": float(g.loc[i, "NDVI"]),
                                 "gap_days": int(bd), "split": "test"})
    m = pd.DataFrame(rows)
    # de-dup (field,date)
    m = m.drop_duplicates(["field", "date"]).reset_index(drop=True)
    # assign split labels train/test by field parity? keep all masked as test; train = unmasked
    return m


def run_calendar_baseline(ts_path, out_dir, seed=0):
    df = pd.read_csv(ts_path)
    df["date"] = pd.to_datetime(df["date"])
    masks = make_masks(df, seed=seed)
    masked_keys = set(zip(masks.field, masks.date.astype(str)))
    # input series excludes masked
    inp = df[~df.apply(lambda r: (r.field, str(r.date)) in masked_keys, axis=1)].copy()
    # calendar climatology by (field, dayofyear)
    inp["doy"] = inp["date"].dt.dayofyear
    clim = inp.groupby(["field", "doy"])["NDVI"].mean()
    preds = []
    for _, r in masks.iterrows():
        doy = pd.to_datetime(r["date"]).dayofyear
        key = (r["field"], doy)
        pred = float(clim.get(key, np.nan))
        preds.append(pred)
    masks["ndvi_pred"] = preds
    masks["model"] = "calendar"
    # contract columns
    out = masks[["field", "date", "ndvi_obs", "ndvi_pred", "gap_days", "split", "model"]]
    out_path = Path(out_dir) / "predictions.csv"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    # metrics
    def metrics(g):
        o = g.ndvi_obs.values; p = g.ndvi_pred.values
        m = ~np.isnan(p)
        o=o[m]; p=p[m]
        if len(o)==0:
            return {"n":0}
        mae = float(np.mean(np.abs(o-p)))
        rmse = float(np.sqrt(np.mean((o-p)**2)))
        r2 = float(1 - np.sum((o-p)**2)/np.sum((o-o.mean())**2)) if np.var(o)>0 else float("nan")
        bias = float(np.mean(p-o))
        return {"n":int(len(o)), "MAE":mae, "RMSE":rmse, "R2":r2, "bias":bias}
    overall = metrics(out)
    by_gap = {str(b): metrics(out[out.gap_days==b]) for b in GAP_BINS}
    by_field = {str(f): metrics(out[out.field==f]) for f in sorted(out.field.unique())}
    report = {"overall": overall, "by_gap_days": by_gap, "by_field": by_field,
              "n_masked": int(len(out)), "seed": seed}
    (Path(out_dir)/"metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"overall": overall, "by_gap_days": by_gap}, indent=2))
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default=str(DEFAULT_TS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    run_calendar_baseline(Path(args.ts), Path(args.out_dir), seed=args.seed)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
