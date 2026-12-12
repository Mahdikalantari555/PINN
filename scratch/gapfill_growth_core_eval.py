#!/usr/bin/env python
"""E6: Real-data evaluation of M0 mechanistic growth core (pissm_growth_core.py).

Hypothesis: The mechanistic growth core (Beer-Lambert fAPAR, RUE, f_T, f_W, f_VPD,
biomass recursion, half-max AGDD senescence, hierarchical pooling) will predict
SAVI trajectories better than calendar interpolation on held-out years/fields.

Baseline to beat: calendar interpolation MAE ~0.019 (2025 holdout, SAVI).
Data: HLS-derived field_timeseries.csv + Stage-1 tensor (AGDD, tmean, tmin, tmax, RH, Rs).
Claim: [L2] prediction of observed indices only; no stress claim.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch"))
from gapfill_experiment import (
    load_series, build_rows, metrics, sha256, SEED, TEST_YEAR
)
from pinn_gapfill import paired_delta
from pissm_growth_core import (
    par_from_rs, gdd, vpd_from_t_rh, vpd_status_limitation,
    beer_lambert_fapar, apar, temperature_response,
    water_limitation, water_limitation_interval,
    potential_biomass_increment, biomass_increment, biomass_step,
    senescence_rate, partial_pool, bootstrap_t_interval,
    KEATING_BASE_TEMP_C, KEATING_OPT_TEMP_C, KEATING_MAX_TEMP_C,
    FIPAR_EXTINCTION_K, RUE_PLANT, RUE_RATOON, PAR_FRACTION
)

DEFAULT_TS = ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv"
DEFAULT_TENSOR = ROOT / "scratch/results/local_run/stage1_tensor/tensor.npz"
OUT_DIR = ROOT / "scratch/results/gapfill"

# Literature-initialised constants (NOT calibrated)
LAI_MAX = 6.0
SAVI_LAI_K = 0.5
SAVI_LAI_C = 0.1
BIOMASS_TO_SAVI_SCALE = 0.002
BIOMASS_INIT = 100.0


def savi_to_lai(savi, k=SAVI_LAI_K, c=SAVI_LAI_C, lai_max=LAI_MAX):
    savi = np.asarray(savi, float)
    savi = np.clip(savi, c, 1.0)
    ratio = (savi - c) / (1.0 - c)
    ratio = np.clip(ratio, 0.0, 0.999)
    lai = -np.log(1.0 - ratio) / k
    return np.clip(lai, 0.0, lai_max)


def lai_to_savi(lai, k=SAVI_LAI_K, c=SAVI_LAI_C):
    lai = np.asarray(lai, float)
    return c + (1.0 - c) * (1.0 - np.exp(-k * lai))


def biomass_to_savi(biomass, scale=BIOMASS_TO_SAVI_SCALE):
    lai = np.clip(biomass * scale, 0.0, LAI_MAX)
    return lai_to_savi(lai)


def run_growth_core(series, weather, field_ids, rue=RUE_PLANT):
    """Run mechanistic growth core for given fields.
    Returns predicted SAVI time series at all observed dates.
    """
    results = {}
    for fid in field_ids:
        if fid not in weather:
            continue
        w = weather[fid]
        dates = series[series.field == fid]["date"].sort_values().dt.strftime("%Y-%m-%d").tolist()
        agdd = np.array([w["agdd"].get(d, np.nan) for d in dates])
        tmean = np.array([w["tmean"].get(d, np.nan) for d in dates])
        
        # Get raw series for this field
        sub = series[series.field == fid].sort_values("date").reset_index(drop=True)
        n = len(sub)
        if n < 3:
            continue
            
        dates_dt = pd.to_datetime(sub["date"])
        savi_obs = sub["SAVI"].values
        valid = np.isfinite(savi_obs)
        
        if valid.sum() < 3:
            continue

        # Get weather from Stage-1 tensor
        ten = np.load(DEFAULT_TENSOR, allow_pickle=True)
        if f"f{fid}_daily_dates" not in ten:
            continue
        daily_dates = ten[f"f{fid}_daily_dates"]
        date_to_idx = {str(d)[:10]: i for i, d in enumerate(daily_dates)}

        # Weather arrays
        tmean_arr = ten[f"f{fid}_tmean"]
        agdd_arr = ten[f"f{fid}_agdd"]
        has_tmin = f"f{fid}_tmin" in ten
        has_tmax = f"f{fid}_tmax" in ten
        has_rh = f"f{fid}_rh" in ten
        has_rs = f"f{fid}_rs" in ten

        # Build daily weather
        tmean_daily = []
        tmin_daily = []
        tmax_daily = []
        rh_daily = []
        rs_daily = []
        agdd_daily = []

        for d in dates_dt:
            ds = d.strftime("%Y-%m-%d")
            if ds not in date_to_idx:
                tmean_daily.append(np.nan)
                tmin_daily.append(np.nan)
                tmax_daily.append(np.nan)
                rh_daily.append(np.nan)
                rs_daily.append(np.nan)
                agdd_daily.append(np.nan)
                continue
            idx = date_to_idx[ds]
            tmean_daily.append(float(tmean_arr[idx]))
            agdd_daily.append(float(agdd_arr[idx]))
            if has_tmin:
                tmin_daily.append(float(ten[f"f{fid}_tmin"][idx]))
            else:
                tmin_daily.append(float(tmean_arr[idx]) - 5.0)
            if has_tmax:
                tmax_daily.append(float(ten[f"f{fid}_tmax"][idx]))
            else:
                tmax_daily.append(float(tmean_arr[idx]) + 5.0)
            if has_rh:
                rh_daily.append(float(ten[f"f{fid}_rh"][idx]))
            else:
                rh_daily.append(60.0)
            if has_rs:
                rs_daily.append(float(ten[f"f{fid}_rs"][idx]))
            else:
                rs_daily.append(20.0)

        tmean = np.array(tmean_daily)
        tmin = np.array(tmin_daily)
        tmax = np.array(tmax_daily)
        rh = np.array(rh_daily)
        rs = np.array(rs_daily)
        agdd = np.array(agdd_daily)

        # Infer LAI from SAVI
        lai_est = savi_to_lai(savi_obs)
        lai_est[~valid] = np.nan

        # Forward simulation
        b = np.full(n, np.nan)
        savi_pred = np.full(n, np.nan)
        b[0] = BIOMASS_INIT
        savi_pred[0] = biomass_to_savi(b[0])

        for i in range(1, n):
            if not np.isfinite(b[i-1]):
                break

            if not (np.isfinite(tmin[i]) and np.isfinite(tmax[i]) and np.isfinite(rs[i]) and np.isfinite(rh[i]) and np.isfinite(agdd[i])):
                b[i] = b[i-1]
                savi_pred[i] = biomass_to_savi(b[i])
                continue

            par = par_from_rs(rs[i])
            lai = lai_est[i] if np.isfinite(lai_est[i]) else 0.0
            fapar_val = beer_lambert_fapar(lai)
            apar_val = apar(par, lai)

            f_t = temperature_response(tmean[i])
            vpd = vpd_from_t_rh(tmean[i], rh[i])
            f_vpd = vpd_status_limitation(vpd)
            f_w_lo, f_w_hi = water_limitation_interval(0.5, 1.0)
            f_w = 0.5 * (f_w_lo + f_w_hi)

            agdd50 = 1800.0
            slope = 300.0
            max_rate = 0.02
            sen_rate = senescence_rate(agdd[i], agdd50, slope, max_rate)

            dB_pot = potential_biomass_increment(apar_val, rue)
            dB = biomass_increment(apar_val, rue, f_t, f_w, f_vpd, 1.0)
            losses = sen_rate * b[i-1]

            b[i] = biomass_step(b[i-1], dB, losses)
            savi_pred[i] = biomass_to_savi(b[i])

        # Fill remaining with last value
        for i in range(1, n):
            if not np.isfinite(b[i]) and np.isfinite(b[i-1]):
                b[i] = b[i-1]
                savi_pred[i] = biomass_to_savi(b[i])

        results[fid] = {
            "dates": dates_dt,
            "savi_obs": savi_obs,
            "savi_pred": savi_pred,
            "biomass": b,
            "valid": valid
        }

    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load data
    series, weather = load_series(DEFAULT_TS, DEFAULT_TENSOR)
    
    # Build E1 rows to get calendar baseline predictions
    rows = build_rows(series, weather)
    
    # Train/test split (leave-year-out 2025)
    tr = np.flatnonzero(rows.year.to_numpy() < TEST_YEAR)
    te = np.flatnonzero(rows.year.to_numpy() == TEST_YEAR)
    
    if len(te) == 0:
        print("[FATAL] No test data")
        return 1

    field_ids = sorted(rows.field.unique())
    print(f"[E6] Running growth core on {len(field_ids)} fields...")

    # Run growth core on all fields
    results = run_growth_core(series, weather, field_ids)

    # Evaluate on test year at the SAME points as E1 (the rows in te)
    y_true = []
    y_pred = []
    y_cal = []
    gap_days_list = []
    field_list = []

    for fid in field_ids:
        if fid not in results:
            continue
        r = results[fid]
        
        # Get E1 rows for this field in test year
        e1_te = rows[(rows.field == fid) & (rows.year == TEST_YEAR)]
        if len(e1_te) == 0:
            continue
        
        # Align growth core predictions to E1 test points
        growth_dates = pd.to_datetime(r["dates"])
        e1_dates = pd.to_datetime(e1_te["date"])
        
        # For each E1 test date, find the closest growth core prediction
        # Growth core runs at all observed dates; E1 test dates are a subset
        cal_at_e1 = []
        pred_at_e1 = []
        true_at_e1 = []
        gaps_at_e1 = []
        
        for _, e1_row in e1_te.iterrows():
            e1_date = e1_row["date"]
            # Find closest growth core date
            diff = np.abs((growth_dates - pd.Timestamp(e1_date)).dt.days)
            closest_idx = diff.argmin()
            
            # Only use if within 1 day (same date)
            if diff.iloc[closest_idx] <= 1:
                cal_at_e1.append(e1_row["cal_pred"])
                pred_at_e1.append(r["savi_pred"][closest_idx])
                true_at_e1.append(r["savi_obs"][closest_idx])
                gaps_at_e1.append(e1_row["gap_days"])
        
        if len(cal_at_e1) == 0:
            continue
            
        y_cal.extend(cal_at_e1)
        y_pred.extend(pred_at_e1)
        y_true.extend(true_at_e1)
        gap_days_list.extend(gaps_at_e1)
        field_list.extend([fid] * len(cal_at_e1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_cal = np.array(y_cal)
    gap_days = np.array(gap_days_list)
    field_arr = np.array(field_list)

    ok = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(y_cal)
    y_true, y_pred, y_cal = y_true[ok], y_pred[ok], y_cal[ok]
    gap_days, field_arr = gap_days[ok], field_arr[ok]

    if len(y_true) == 0:
        print("[FATAL] No valid predictions")
        return 1

    # Metrics
    growth_mae = metrics(y_true, y_pred)
    cal_mae = metrics(y_true, y_cal)

    results_dict = {
        "claim": "[L2] mechanistic growth core (M0) prediction of observed SAVI; NO stress claim",
        "source": "scratch/pissm_growth_core.py (M0 mechanistic core, literature-initialised constants)",
        "data": {
            "n_total": int(len(y_true)), "n_fields": int(len(np.unique(field_arr))),
            "test_year": TEST_YEAR,
            "git_sha": None,
            "series_sha256": sha256(DEFAULT_TS),
            "tensor_sha256": sha256(DEFAULT_TENSOR)
        },
        "baseline_calendar": cal_mae,
        "growth_core": growth_mae,
        "paired_vs_calendar": paired_delta(y_true, y_cal, y_pred),
        "by_gap": {}
    }

    # By gap bins
    for lab, lo, hi in [("<=15", 1, 15), ("16-30", 16, 30), ("31-60", 31, 60)]:
        m = (gap_days >= lo) & (gap_days <= hi)
        if m.sum() == 0:
            continue
        results_dict["by_gap"][lab] = {"n": int(m.sum()),
            "calendar": metrics(y_true[m], y_cal[m]),
            "growth_core": metrics(y_true[m], y_pred[m]),
            "paired_vs_calendar": paired_delta(y_true[m], y_cal[m], y_pred[m])}

    # LOFO
    lofo = []
    for fid in sorted(np.unique(field_arr)):
        itr = np.flatnonzero((field_arr != fid))
        ite = np.flatnonzero(field_arr == fid)
        if len(ite) == 0:
            continue
        lofo.append({"field": int(fid), "n": int(len(ite)),
                     "growth_core_MAE": metrics(y_true[ite], y_pred[ite])["MAE"],
                     "calendar_MAE": metrics(y_true[ite], y_cal[ite])["MAE"]})
    if lofo:
        lf = pd.DataFrame(lofo)
        results_dict["lofo"] = {"n_fields": len(lf),
            "growth_core_MAE_mean": float(lf.growth_core_MAE.mean()),
            "growth_core_MAE_std": float(lf.growth_core_MAE.std()),
            "calendar_MAE_mean": float(lf.calendar_MAE.mean()),
            "per_field": lofo}

    try:
        import subprocess
        results_dict["data"]["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        pass

    out_json = out / "e6_growth_core_eval_metrics.json"
    out_json.write_text(json.dumps(results_dict, indent=2), encoding="utf-8")

    print(json.dumps({
        "baseline_calendar": cal_mae["MAE"],
        "growth_core": growth_mae["MAE"],
        "paired_vs_calendar": results_dict["paired_vs_calendar"],
        "by_gap": {k: {"n": v["n"],
            "cal_MAE": v["calendar"]["MAE"], "growth_MAE": v["growth_core"]["MAE"]}
            for k, v in results_dict["by_gap"].items()}
    }, indent=2))

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # MAE by gap
    fig, ax = plt.subplots(figsize=(8, 4.6))
    gaps = list(results_dict["by_gap"].keys())
    x = np.arange(len(gaps))
    cal = [results_dict["by_gap"][g]["calendar"]["MAE"] for g in gaps]
    growth = [results_dict["by_gap"][g]["growth_core"]["MAE"] for g in gaps]
    width = 0.35
    ax.bar(x - width/2, cal, width, label="calendar")
    ax.bar(x + width/2, growth, width, label="growth core (M0)")
    for i, g in enumerate(gaps):
        ax.text(i, max(cal[i], growth[i]), f"n={results_dict['by_gap'][g]['n']}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{g} d" for g in gaps])
    ax.set_ylabel("MAE (SAVI)"); ax.legend(); ax.set_title("E6: Growth core M0 — MAE by gap length (2025 holdout)")
    fig.tight_layout(); fig.savefig(out / "fig_e6_growth_by_gap.png", dpi=130); plt.close(fig)

    # Paired delta
    fig, ax = plt.subplots(figsize=(8, 4.6))
    d = results_dict["paired_vs_calendar"]
    ax.errorbar(d["delta_MAE"], 0, xerr=[[d["delta_MAE"] - d["CI95"][0]], [d["CI95"][1] - d["delta_MAE"]]],
                fmt="o", capsize=4, label=f"growth core (better_frac={d['better_frac']:.2f})")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks([0]); ax.set_yticklabels(["growth core"])
    ax.set_xlabel("ΔMAE (model - calendar); <0 = model better")
    ax.set_title("E6: Growth core paired vs calendar (2025 holdout)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "fig_e6_growth_paired_delta.png", dpi=130); plt.close(fig)

    # Time series example
    fid_example = field_ids[0] if field_ids else 184
    if fid_example in results:
        r = results[fid_example]
        fig, ax = plt.subplots(figsize=(10, 4.6))
        dates = r["dates"]
        mask = pd.to_datetime(dates).dt.year == TEST_YEAR
        ax.plot(dates[mask], r["savi_obs"][mask], 'o-', label="SAVI obs", markersize=4)
        ax.plot(dates[mask], r["savi_pred"][mask], 's-', label="SAVI pred (M0)", markersize=4)
        ax.set_ylabel("SAVI"); ax.legend()
        ax.set_title(f"Field {fid_example} 2025 — M0 growth core prediction")
        fig.tight_layout(); fig.savefig(out / "fig_e6_growth_timeseries.png", dpi=130); plt.close(fig)

    # Update state.json
    statep = out / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {}
    state["completed"] = list(set(state.get("completed", []) + ["E6_growth_core_real_data_eval"]))
    state["e6_growth_core"] = {
        "growth_core_MAE": growth_mae["MAE"],
        "calendar_MAE": cal_mae["MAE"],
        "paired_vs_calendar": results_dict["paired_vs_calendar"],
        "lofo_growth_core_MAE_mean": results_dict.get("lofo", {}).get("growth_core_MAE_mean"),
        "n_test": int(len(y_true)),
        "n_fields_test": int(len(np.unique(field_arr)))
    }
    statep.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())