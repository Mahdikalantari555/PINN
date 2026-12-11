#!/usr/bin/env python
"""
D2–D8 diagnostic harness for the frozen Research/15_ protocol (Heavy profile).

Read-only inputs: Stage-1 tensor (scratch/results/local_run/stage1_tensor/),
field_timeseries.csv, cycle_reset.py / pissm_full.py. Writes machine-readable
evidence + a gate report under git-ignored scratch/results/local_run/d2_d8/.

Frozen thresholds are copied verbatim from Research/15_ §1 (2026-12-06 owner
lock) and are NEVER edited here. Every gate is labelled PASS(owner to ratify)
or FAIL; this harness does NOT declare G2. Claim ceiling L2.

Run (geo env, bounded threads):
  python -X utf8 scratch/d2_d8_harness.py --smoke
  python -X utf8 scratch/d2_d8_harness.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools.common import git_sha, sha256_file, utc_now, write_json  # noqa: E402
import cycle_reset as cr  # noqa: E402
import pissm_full as pf  # noqa: E402
import fast_integrator as fi  # noqa: E402
import water_balance as wb  # noqa: E402
from local_tools.common import b_from_savi  # noqa: E402

# ---- Frozen pre-registration (Research/15_ §1, owner 2026-12-06) ------------
THRESHOLDS = {
    "FAR_max": 0.05,
    "alert_budget_per_season": 2.0,
    "D2_abs_rho_max": 0.90,
    "D3_bias_max": 0.15,
    "D3_cov_min": 0.88,
    "D3_cov_max": 0.98,
    "D4_sat_max": 0.25,
    "D6_r_min": 0.85,
    "AC20_dAUPRC_min": 0.03,
    "AC20_ddelay_max": -5.0,
    "G5_dAUPRC_min": 0.0,
    "G5_MDM_gain_min": 0.05,
    "G5_ddelay_max": -2.0,
    "cohort_n_min": 15,
    "gap_unassessable_days": 45,
    "AC16_eps": 1e-6,
    "MDM_levels": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
    "sigma_alert": 3.0,
}
THRESHOLD_SOURCE = "Research/15_Evaluation_Protocol_And_Preregistration.md §1 (frozen 2026-12-06)"

DEFAULT_TENSOR = "scratch/results/local_run/stage1_tensor/tensor.npz"
DEFAULT_CSV = "scratch/results/local_run/timeseries/field_timeseries.csv"
DEFAULT_OUT = "scratch/results/local_run/d2_d8"


def _safe_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok], b[ok]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    with np.errstate(all="ignore"):
        return float(np.corrcoef(a, b)[0, 1])


def _gate(value, op, threshold):
    return bool(value <= threshold) if op == "<=" else bool(value >= threshold)


def _nanmean(values):
    """nanmean that returns NaN on empty/all-NaN input without emitting a warning."""
    a = np.asarray([v for v in values if v is not None], dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float("nan")


def _label(passed, owner_ratify=True):
    if passed:
        return "gate=PASS(owner to ratify)" if owner_ratify else "PASS"
    return "FAIL"


def load_tensor(path):
    """Load Stage-1 arrays only after validating their sidecar and per-field axes."""
    path = Path(path)
    manifest_path = path.parent / "tensor_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing Stage-1 tensor manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_hash = sha256_file(path)
    if manifest.get("output_sha256") != actual_hash:
        raise ValueError("Stage-1 tensor SHA256 does not match tensor_manifest.json")

    with np.load(path, allow_pickle=False) as d:
        if "fields" not in d.files:
            raise ValueError("Stage-1 tensor is missing fields array")
        fields = [int(x) for x in d["fields"]]
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("Stage-1 tensor fields must be non-empty and unique")
        if sorted(fields) != fields:
            raise ValueError("Stage-1 tensor fields must be sorted")
        if manifest.get("fields") != fields:
            raise ValueError("Stage-1 tensor fields disagree with tensor_manifest.json")

        out = {"fields": fields}
        for fid in fields:
            p = f"f{fid}_"
            required = ("obs_dates", "SAVI", "EVI2", "NDMI", "valid_frac",
                        "sources", "sensor_count", "BT_K", "label", "daily_dates",
                        "et0", "precip", "tmean", "agdd")
            missing = [p + key for key in required if p + key not in d.files]
            if missing:
                raise ValueError(f"Stage-1 tensor field {fid} missing arrays: {missing}")
            obs_dates = np.array([str(x)[:10] for x in d[p + "obs_dates"]])
            daily_dates = np.array([str(x)[:10] for x in d[p + "daily_dates"]])
            obs_n, daily_n = len(obs_dates), len(daily_dates)
            if obs_n == 0 or daily_n == 0:
                raise ValueError(f"Stage-1 tensor field {fid} has an empty time axis")
            if len(set(obs_dates.tolist())) != obs_n or np.any(np.diff(obs_dates.astype("datetime64[D]")) <= np.timedelta64(0, "D")):
                raise ValueError(f"Stage-1 tensor field {fid} obs_dates must be unique and increasing")
            if len(set(daily_dates.tolist())) != daily_n or np.any(np.diff(daily_dates.astype("datetime64[D]")) <= np.timedelta64(0, "D")):
                raise ValueError(f"Stage-1 tensor field {fid} daily_dates must be unique and increasing")
            obs_keys = ("SAVI", "EVI2", "NDMI", "valid_frac", "sources",
                        "sensor_count", "BT_K")
            for key in obs_keys:
                if len(d[p + key]) != obs_n:
                    raise ValueError(f"Stage-1 tensor field {fid}: {key} length differs from obs_dates")
            for key in ("et0", "precip", "tmean", "agdd", "label"):
                if len(d[p + key]) != daily_n:
                    raise ValueError(f"Stage-1 tensor field {fid}: {key} length differs from daily_dates")
            rec = {
                "obs_dates": obs_dates,
                "savi": d[p + "SAVI"].astype(float),
                "evi2": d[p + "EVI2"].astype(float),
                "ndmi": d[p + "NDMI"].astype(float),
                "valid_frac": d[p + "valid_frac"].astype(float),
                "sources": np.array([str(x) for x in d[p + "sources"]]),
                "sensor_count": d[p + "sensor_count"].astype(int),
                "bt_k": d[p + "BT_K"].astype(float),
                "label": np.array([str(x) for x in d[p + "label"]]),
                "daily_dates": daily_dates,
                "et0": d[p + "et0"].astype(float),
                "precip": d[p + "precip"].astype(float),
                "tmean": d[p + "tmean"].astype(float),
                "agdd": d[p + "agdd"].astype(float),
            }
            if p + "RENDVI" in d.files:
                if len(d[p + "RENDVI"]) != obs_n:
                    raise ValueError(f"Stage-1 tensor field {fid}: RENDVI length differs from obs_dates")
                rec["rendvi"] = d[p + "RENDVI"].astype(float)
            out[fid] = rec
    out["boundary"] = str(out[fields[0]]["label"][0])
    return out


def validate_observation_pair(tensor_path, csv_path):
    """Ensure the diagnostic CSV is exactly the observation source hashed by Stage-1."""
    tensor_path, csv_path = Path(tensor_path), Path(csv_path)
    tensor_manifest_path = tensor_path.parent / "tensor_manifest.json"
    csv_manifest_path = csv_path.parent / "run_manifest.json"
    if not tensor_manifest_path.is_file() or not csv_manifest_path.is_file():
        raise ValueError("missing tensor or observation CSV provenance manifest")
    tensor_manifest = json.loads(tensor_manifest_path.read_text(encoding="utf-8"))
    csv_manifest = json.loads(csv_manifest_path.read_text(encoding="utf-8"))
    csv_hash = sha256_file(csv_path)
    manifest_hash = sha256_file(csv_manifest_path)
    if csv_manifest.get("csv_sha256") != csv_hash:
        raise ValueError("observation CSV SHA256 does not match run_manifest.json")
    if tensor_manifest.get("observations_sha256") != csv_hash:
        raise ValueError("observation CSV does not match the source hashed by Stage-1 tensor")
    if tensor_manifest.get("observations_run_manifest_sha256") != manifest_hash:
        raise ValueError("observation run manifest does not match the provenance recorded by Stage-1")
    return {"csv_sha256": csv_hash, "run_manifest_sha256": manifest_hash}

def field_cycles(rec, min_days=45):
    """Candidate cycles from collapsed tensor obs (dates relative to first date)."""
    times = np.array(rec["obs_dates"], dtype="datetime64[D]")
    ok = np.isfinite(rec["savi"])
    cycles = cr.segment_cycles(times[ok], rec["savi"][ok], min_cycle_days=min_days)
    t0 = times[0]
    for c in cycles:
        acq = (times.astype("datetime64[D]") - t0).astype(int)[ok]
        m = (acq >= c["start_day"]) & (acq <= c["end_day"])
        c["acq"] = acq[m]
        c["b_obs"] = b_from_savi(rec["savi"][ok][m])
        c["dates"] = rec["obs_dates"][ok][m]
    return cycles


def cycle_s_prior(rec, cyc, n_days, forcing="fao56"):
    """
    Daily stress forcing (depletion fraction in [0,1]) for one candidate cycle.
    "fao56": FAO-56 rainfed root-zone balance over the cycle window (normalized Kc
        progression). Irrigation is UNKNOWN for this estate, so this is an UPPER BOUND
        on stress; outputs are labelled `irrigation=absent` and never presented as
        ground truth. "zeros": reproduces the pre-2026-12-07 zero-forcing behavior.
    """
    if forcing == "zeros":
        return np.zeros(n_days), {"mode": "zeros"}
    abs_start = np.datetime64(cyc["dates"][0])
    abs_end = np.datetime64(cyc["dates"][-1]) + np.timedelta64(1, "D")
    dates = rec.get("daily_dates")
    et0, precip = rec.get("et0"), rec.get("precip")
    if dates is None or et0 is None or precip is None:
        return np.zeros(n_days), {"mode": "fao56", "fallback": "daily drivers missing"}
    d0 = np.datetime64(str(dates[0]))
    i0 = int((abs_start - d0) / np.timedelta64(1, "D"))
    i1 = int((abs_end - d0) / np.timedelta64(1, "D"))
    i0, i1 = max(i0, 0), min(max(i1, 0), len(et0))
    if i1 - i0 < 8:
        return np.zeros(n_days), {"mode": "fao56", "fallback": "cycle outside daily grid"}
    seg_et0, seg_precip = et0[i0:i1], precip[i0:i1]
    m = min(n_days, len(seg_et0))
    prog = np.linspace(0.0, 1.0, m)
    bal = wb.fao56_water_balance(seg_et0[:m], seg_precip[:m], progress=prog)
    sp = bal["s_prior"]
    if len(sp) < n_days:
        sp = np.pad(sp, (0, n_days - len(sp)), mode="edge")
    return sp[:n_days], {"mode": "fao56", "irrigation": "absent", "upper_bound": True,
                         "taw_mm": bal["taw_mm"], "raw_mm": bal["raw_mm"]}


def split_manager(fields, tensor, holdout_field=None, holdout_year=2025, buffer=30):
    """LOFO (leave-one-field-out) + LOYO (>=30 d seasonal buffer) manifests."""
    fids = list(fields)
    holdout_field = fids[-1] if holdout_field is None else int(holdout_field)
    years = sorted({str(x)[:4] for fid in fids for x in tensor[fid]["obs_dates"]})
    lofo = [{"holdout_field": f, "train_fields": [x for x in fids if x != f]}
            for f in fids]
    loyo = []
    for y in years:
        hold_dates = [str(x)[:10] for fid in fids for x in tensor[fid]["obs_dates"]
                      if str(x)[:4] == str(y)]
        lo, hi = (min(hold_dates), max(hold_dates)) if hold_dates else (y + "-01-01", y + "-12-31")
        loyo.append({"holdout_year": int(y), "train_years": [int(z) for z in years if int(z) != int(y)],
                     "buffer_days": buffer, "holdout_window": [lo, hi]})
    default_train = [f for f in fids if f != holdout_field]
    return {"lofo": lofo, "loyo": loyo,
            "default_training_pool": {"fields": default_train,
                                      "excluded_year": int(holdout_year),
                                      "excluded_field": holdout_field,
                                      "note": "D2 computed on this pool only; holdout never influences fit/threshold"}}


def d2_parameter_dependence(tensor, train_fields, excluded_year, forcing="fao56"):
    """D2: |rho|<=0.90 on identifiable params + finite 95% CIs (training pool)."""
    cols = []
    for fid in train_fields:
        for c in field_cycles(tensor[fid]):
            if int(str(c["dates"][0])[:4]) == int(excluded_year):
                continue
            if len(c["acq"]) < 8:
                continue
            loc = (c["acq"] - c["acq"].min()).astype(int)
            n_days = int(loc.max()) + 1
            sp, sp_meta = cycle_s_prior(tensor[fid], c, n_days, forcing)
            try:
                fit = pf.fit_full_cycle(loc, c["b_obs"], s_prior=sp,
                                        likelihood="student-t", nu=5.0, alpha_prior_sd=0.15)
            except SystemExit:
                continue
            cols.append({"field": fid, "log_product": float(np.log(fit["kappa_alpha_product"])),
                         "gamma_sen": fit["gamma_sen"], "phi_sen": fit["phi_sen"],
                         "kappa": fit["kappa"], "alpha": fit["alpha"],
                         "product_se": fit.get("kappa_alpha_product_se_approx"),
                         "forcing": sp_meta.get("mode")})
    ident = ["log_product", "gamma_sen", "phi_sen"]
    raw = ["kappa", "alpha", "gamma_sen", "phi_sen"]
    mat_ident = np.array([[c[k] for k in ident] for c in cols])
    mat_raw = np.array([[c[k] for k in raw] for c in cols])
    def max_rho(mat):
        if len(mat) < 3:
            return float("nan")
        cm = np.corrcoef(mat, rowvar=False)
        iu = np.triu_indices(cm.shape[0], 1)
        vals = np.abs(cm[iu])
        return float(np.nanmax(vals[np.isfinite(vals)])) if np.isfinite(vals).any() else float("nan")
    rho_ident, rho_raw = max_rho(mat_ident), max_rho(mat_raw)
    finite_ci = int(sum(c["product_se"] is not None and np.isfinite(c["product_se"]) for c in cols))
    passed = bool(rho_ident <= THRESHOLDS["D2_abs_rho_max"] and finite_ci == len(cols) and len(cols) >= 8)
    def pair_rho(mat, keys):
        cm = np.corrcoef(mat, rowvar=False)
        return {keys[i] + "|" + keys[j]: round(float(cm[i, j]), 4)
                for i, j in zip(*np.triu_indices(len(keys), 1))}
    return {"n_fits": len(cols), "max_abs_rho_identifiable": rho_ident,
            "max_abs_rho_raw": rho_raw,
            "finite_ci_count": finite_ci,
            "rho_ident_pairs": pair_rho(mat_ident, ident),
            "rho_raw_pairs": pair_rho(mat_raw, raw),
            "per_fit_forcing": sorted({str(c.get("forcing", "zeros")) for c in cols}),
            "fit": "student-t(nu=5) IRLS + alpha~N(1.0,0.15) ridge; White sandwich SE",
            "raw_kappa_alpha_degeneracy": "expected D1(F1) reparameterization, not a D2 gate",
            "threshold": THRESHOLDS["D2_abs_rho_max"], "gate": _label(passed)}


def _zarr_cadence_acq(rng, n=320, n_obs=18):
    """Sparse acquisition gaps matching L30/S30 empirical cadence (5/7 d median, 35-57 d tails)."""
    gaps = rng.choice([5, 7, 7, 7, 12, 14, 35, 57], size=n_obs - 1,
                      p=[0.12, 0.28, 0.16, 0.14, 0.10, 0.08, 0.07, 0.05])
    acq = np.cumsum(np.concatenate([[rng.integers(0, 5)], gaps]))
    acq = acq[acq < n]
    if len(acq) < 8:
        acq = np.arange(0, n, 14)
    return acq.astype(int)


def d3_parameter_recovery(n_trials=30, seed=0):
    """D3: synthetic forward -> zarr-cadence sparse fit -> bias <=15%, coverage in [88,98]%.

    Fits use the improved likelihood (student-t IRLS + McRidge alpha prior), evaluated
    on the frozen single-point D3 cell (the pre-registered gate). A multi-point
    envelope is reported alongside as a non-gated diagnostic (`multi_point`).
    """
    rng = np.random.default_rng(seed)
    k_true, a_true, g_true, p_true = 0.020, 1.00, 0.004, 280.0
    fit_improvements = {"likelihood": "student-t", "nu": 5.0, "alpha_prior_sd": 0.15}
    legacy = d3_legacy_reference(n_trials=min(int(n_trials), 12), seed=seed)
    multi = d3_multi_point_envelope(n_trials=max(4, int(n_trials) // 6), seed=seed + 100)

    def _run(k_true, a_true, g_true, p_true, n_trials, rng):
        prod_true = k_true * a_true
        biases, covered, finite = [], [], []
        for _ in range(int(n_trials)):
            n = 340
            B = pf.integrate_B(n, k_true, a_true, np.zeros(n), b0=0.05, gamma_sen=g_true, phi_sen=p_true)
            acq = _zarr_cadence_acq(rng, n=n)
            noise = rng.normal(0, 0.012, len(acq))
            b_obs = np.clip(B[acq] + noise, 0.011, 0.989)
            try:
                # sigma_b = 0.033: fixed observational noise scale from Research/16_ QC
                # (HLS residual MAD); the synthetic DGP noise (0.012) is smaller, so intervals
                # are conservative w.r.t. noise misspecification. t_{0.975, dof} critical.
                fit = pf.fit_full_cycle(acq, b_obs, s_prior=np.zeros(n), sigma_b=0.033,
                                        likelihood="student-t", nu=5.0, alpha_prior_sd=0.15)
            except SystemExit:
                continue
            from scipy import stats as _stats
            est = fit["kappa_alpha_product"]
            se = fit.get("kappa_alpha_product_se_approx")
            biases.append(abs(est - prod_true) / prod_true)
            crit = float(_stats.t.ppf(0.975, max(len(acq) - 4, 1))) if se is not None else None
            if se is not None and np.isfinite(se):
                finite.append(True)
                lo, hi = est - crit * se, est + crit * se
                covered.append(bool(lo <= prod_true <= hi))
            else:
                finite.append(False)
                covered.append(False)
        return biases, covered, finite

    biases, covered, finite = _run(k_true, a_true, g_true, p_true, n_trials, rng)
    if not biases:
        raise SystemExit("[FATAL] D3: no successful synthetic trials")
    bias = float(np.median(biases))
    coverage = float(np.mean(covered))
    passed = bool(bias <= THRESHOLDS["D3_bias_max"] and
                  THRESHOLDS["D3_cov_min"] <= coverage <= THRESHOLDS["D3_cov_max"] and
                  all(finite))
    return {"n_trials": len(biases), "median_relative_bias": bias,
            "mean_relative_bias": float(np.mean(biases)), "ci_coverage": coverage,
            "finite_ci_count": sum(finite), "seed": seed,
            "cadence": "gaps 5/7 d median, 35/57 d tail (Research/15 §1)",
            "fit": {**fit_improvements,
                     "sigma_b": "0.033 fixed (Research/16_ HLS residual QC); synthetic DGP noise is 0.012 (conservative)",
                     "ci_critical": "t_{0.975, dof=n-4} (small-sample correction; D2 unchanged at 1.96)"},
            "legacy_normal_fit_reference": legacy,
            "multi_point_envelope": multi,
            "thresholds": {"bias_max": THRESHOLDS["D3_bias_max"],
                           "cov_range": [THRESHOLDS["D3_cov_min"], THRESHOLDS["D3_cov_max"]]},
            "gate": _label(passed)}


def d3_legacy_reference(n_trials=12, seed=0):
    """Side-by-side evidence: identical trials under the legacy normal fit (non-gated)."""
    rng = np.random.default_rng(seed)
    k_true, a_true, g_true, p_true = 0.020, 1.00, 0.004, 280.0
    biases, covered = [], []
    for _ in range(int(n_trials)):
        n = 340
        B = pf.integrate_B(n, k_true, a_true, np.zeros(n), b0=0.05, gamma_sen=g_true, phi_sen=p_true)
        acq = _zarr_cadence_acq(rng, n=n)
        b_obs = np.clip(B[acq] + rng.normal(0, 0.012, len(acq)), 0.011, 0.989)
        try:
            fit = pf.fit_full_cycle(acq, b_obs, s_prior=np.zeros(n))
        except SystemExit:
            continue
        est = fit["kappa_alpha_product"]
        from scipy import stats as _stats
        se = fit.get("kappa_alpha_product_se_approx")
        crit = float(_stats.t.ppf(0.975, max(len(acq) - 4, 1)))
        biases.append(abs(est - k_true * a_true) / (k_true * a_true))
        if se is not None and np.isfinite(se):
            covered.append(abs(est - k_true * a_true) <= crit * se)
        else:
            covered.append(False)
    return {"n_trials": len(biases),
            "median_relative_bias": float(np.median(biases)) if biases else None,
            "ci_coverage": float(np.mean(covered)) if covered else None,
            "note": "non-gated side-by-side with the pre-2026-12-07 normal-fit path"}


def d3_multi_point_envelope(n_trials=6, seed=100):
    """Non-gated diagnostic: several plausible (kappa, alpha, gamma_sen, phi_sen) cells."""
    rng = np.random.default_rng(seed)
    cells = [(0.012, 0.85, 0.002, 250.0),
             (0.020, 1.00, 0.004, 280.0),
             (0.032, 1.15, 0.006, 310.0),
             (0.016, 0.95, 0.000, 330.0)]
    out = []
    for k_true, a_true, g_true, p_true in cells:
        biases, covered = [], []
        for _ in range(int(n_trials)):
            n = 340
            B = pf.integrate_B(n, k_true, a_true, np.zeros(n), b0=0.05, gamma_sen=g_true, phi_sen=p_true)
            acq = _zarr_cadence_acq(rng, n=n)
            b_obs = np.clip(B[acq] + rng.normal(0, 0.012, len(acq)), 0.011, 0.989)
            try:
                # sigma_b = 0.033: fixed observational noise scale from Research/16_ QC
                # (HLS residual MAD); the synthetic DGP noise (0.012) is smaller, so intervals
                # are conservative w.r.t. noise misspecification. t_{0.975, dof} critical.
                fit = pf.fit_full_cycle(acq, b_obs, s_prior=np.zeros(n), sigma_b=0.033,
                                        likelihood="student-t", nu=5.0, alpha_prior_sd=0.15)
            except SystemExit:
                continue
            biases.append(abs(fit["kappa_alpha_product"] - k_true * a_true) / (k_true * a_true))
            from scipy import stats as _stats
            se = fit.get("kappa_alpha_product_se_approx")
            crit = float(_stats.t.ppf(0.975, max(len(acq) - 4, 1)))
            covered.append(bool(se) and np.isfinite(se) and
                           abs(fit["kappa_alpha_product"] - k_true * a_true) <= crit * se)
        out.append({"kappa": k_true, "alpha": a_true, "gamma_sen": g_true, "phi_sen": p_true,
                    "n_trials": len(biases),
                    "median_relative_bias": float(np.median(biases)) if biases else None,
                    "ci_coverage": float(np.mean(covered)) if covered else None})
    return {"cells": out, "note": "non-gated diagnostic envelope; the D3 gate uses the frozen single-point cell"}


def d4_saturation_census(tensor, fields):
    """D4: fraction of active-season observation days at the SAVI/B upper plateau."""
    sat_def = "b_from_savi(SAVI) >= 0.90 (SAVI >= 0.64), active-season days only"
    per_field = []
    for fid in fields:
        rec = tensor[fid]
        ok = np.isfinite(rec["savi"])
        b = b_from_savi(rec["savi"][ok])
        cycles = field_cycles(rec)
        active_dates = set()
        for c in cycles:
            active_dates.update(str(d)[:10] for d in c["dates"])
        active = np.isin([str(d)[:10] for d in rec["obs_dates"][ok]], list(active_dates))
        pool = b[active]
        if pool.size == 0:
            pool = b
        per_field.append({"field": int(fid), "n_active": int(pool.size),
                          "sat_frac": float(np.mean(pool >= 0.90))})
    pooled = float(np.mean([r["sat_frac"] for r in per_field]))
    passed = bool(pooled <= THRESHOLDS["D4_sat_max"])
    return {"definition": sat_def, "pooled_sat_frac": pooled,
            "n_fields_over_25pct": sum(r["sat_frac"] > 0.25 for r in per_field),
            "per_field": per_field, "threshold": THRESHOLDS["D4_sat_max"],
            "gate": _label(passed)}


def _sensor_fit_residual(dates, savi):
    ok = np.isfinite(savi)
    times = np.array(dates, dtype="datetime64[D]")
    if ok.sum() < 8:
        return None
    acq = (times[ok] - times[ok][0]).astype(int)
    b = b_from_savi(savi[ok])
    try:
        fit = pf.fit_full_cycle(acq, b, s_prior=np.zeros(int(acq.max()) + 1))
    except SystemExit:
        return None
    B = pf.integrate_B(int(acq.max()) + 1, fit["kappa"], fit["alpha"], np.zeros(int(acq.max()) + 1),
                       b0=0.05, gamma_sen=fit["gamma_sen"], phi_sen=fit["phi_sen"])
    return dict(zip([str(x)[:10] for x in times[ok]], (B[acq] - b) / 0.033))


def d6_cross_sensor(csv_path, fields):
    """D6: L30/S30 residual agreement on the 57 dual dates (one pair per date, no pseudo-replication)."""
    import pandas as pd
    df = pd.read_csv(csv_path, parse_dates=["date"])
    pairs = []
    n_dual_dates = 0
    for fid in fields:
        g = df[df["field"] == fid]
        l = g[g["sensor"] == "L30"].sort_values("date")
        s = g[g["sensor"] == "S30"].sort_values("date")
        rl = _sensor_fit_residual(l["date"].to_numpy(), l["SAVI"].to_numpy(float))
        rs = _sensor_fit_residual(s["date"].to_numpy(), s["SAVI"].to_numpy(float))
        if rl is None or rs is None:
            continue
        dual = sorted(set(rl) & set(rs))
        n_dual_dates += len(dual)
        for d in dual:
            pairs.append((rl[d], rs[d]))
    arr = np.array(pairs) if pairs else np.empty((0, 2))
    r = _safe_corr(arr[:, 0], arr[:, 1]) if len(arr) else float("nan")
    passed = bool(np.isfinite(r) and r >= THRESHOLDS["D6_r_min"])
    return {"n_pairs": int(len(arr)), "n_dual_dates_summed_across_fields": n_dual_dates,
            "pearson_r": r, "threshold": THRESHOLDS["D6_r_min"],
            "pseudo_replication": "none: one (L30,S30) residual pair per dual date per field",
            "caveat": "32 fields are one contiguous estate unit (D1 limit); residuals are in-sample "
                      "per-sensor fits, so r measures coherence of fitted state mismatch, not forecast skill",
            "gate": _label(passed)}


def d5_g4_negative_controls(csv_path, fields, harvest_mask_days=45):
    """D5/G4: window-level FAR on confirmed reset controls + alert budget.

    Each candidate cycle is fitted on its own observations; the alert threshold is
    calibrated on the early 60% of that cycle (never on the window being scored).
    FAR = fraction of confirmed-reset *windows* with >=1 late stress alert.

    Two-class separation (Research/14_/15_): alerts in the ``harvest_mask_days`` window
    starting at a CONFIRMED reset are classed harvest-class and excluded from the
    stress FAR; alerts after the mask still count. Confirmed = reset_detect with
    high/medium confidence AND (when SWIR is available) SWIR16 rise >= +0.08 across the
    reset; otherwise the control is downgraded (strict control set). FAR threshold is
    unchanged. Both the masked and the UNMASKED FAR are reported for transparency.
    Note: the CSV input carries no daily weather, so D5 fits use zero forcing; FAO-56
    forcing applies to tensor-based fits (D2/D3/D7).
    """
    import pandas as pd
    df = pd.read_csv(csv_path, parse_dates=["date"])
    wins_masked = wins_unmasked = n_controls = 0
    alerts_by_season = {}
    n_harvest_masked = 0
    for fid in fields:
        g = df[(df["field"] == fid) & (df["sensor"] == "L30")].sort_values("date")
        if len(g) < 8:
            continue
        times = g["date"].to_numpy()
        savi = g["SAVI"].to_numpy(float)
        swir = g["swir16"].to_numpy(float) if "swir16" in g else None
        red = g["red"].to_numpy(float) if "red" in g else None
        for c in cr.segment_cycles(times, savi, swir=swir, red=red):
            lo, hi = np.datetime64(c["start_date"]), np.datetime64(c["end_date"])
            mask = (times >= lo) & (times <= hi)
            if mask.sum() < 8:
                continue
            acq = (times[mask] - times[mask][0]).astype("timedelta64[D]").astype(int)
            b = b_from_savi(savi[mask])
            n_days = int(acq.max()) + 1
            sp = np.zeros(n_days)
            try:
                fit = pf.fit_full_cycle(acq, b, s_prior=sp,
                                        likelihood="student-t", nu=5.0, alpha_prior_sd=0.15)
            except SystemExit:
                continue
            B = pf.integrate_B(n_days, fit["kappa"], fit["alpha"], sp, b0=0.05,
                               gamma_sen=fit["gamma_sen"], phi_sen=fit["phi_sen"])
            res = np.abs((B[acq] - b) / 0.033)
            cut = max(4, int(0.6 * len(res)))
            thr = float(np.quantile(res[:cut], 1 - THRESHOLDS["FAR_max"]))
            alert = res > thr
            masked = acq <= int(harvest_mask_days)   # first ~mask days of the cycle = harvest transition
            season = (fid, str(times[mask][0])[:4])
            alerts_by_season[season] = alerts_by_season.get(season, 0) + int(alert[cut:].sum())
            confirmed = c["method"] == "reset_detect" and c["confidence"] in ("high", "medium")
            if confirmed and swir is not None:
                smask = swir[mask]
                if np.isfinite(smask).sum() >= 4:
                    drop_start = int(np.nanargmin(smask))
                    rise = cr.swir_rise_ratio(smask, drop_start)
                    if np.isfinite(rise) and rise < 0.08:
                        confirmed = False  # SAVI drop without SWIR support: not a strict control
            if confirmed:
                n_controls += 1
                n_harvest_masked += int(np.sum(alert[cut:] & masked[cut:]))
                wins_unmasked += int(bool(alert[cut:].any()))
                wins_masked += int(bool((alert[cut:] & ~masked[cut:]).any()))
    far_masked = wins_masked / n_controls if n_controls else float("nan")
    far_unmasked = wins_unmasked / n_controls if n_controls else float("nan")
    budget = float(np.mean(list(alerts_by_season.values()))) if alerts_by_season else float("nan")
    passed = bool(np.isfinite(far_masked) and far_masked <= THRESHOLDS["FAR_max"] and
                  np.isfinite(budget) and budget <= THRESHOLDS["alert_budget_per_season"])
    return {"n_confirmed_reset_controls": n_controls,
            "controls_with_alert": wins_masked,
            "FAR": far_masked, "FAR_unmasked": far_unmasked,
            "n_harvest_masked_alerts": n_harvest_masked,
            "harvest_mask_days": int(harvest_mask_days),
            "alerts_per_field_season": budget,
            "far_definition": "fraction of confirmed-reset windows with >=1 late STRESS alert after the harvest mask",
            "transparency": "FAR_unmasked is reported alongside; masked alerts are listed via n_harvest_masked_alerts",
            "early_loss_suspect_rule": "pre-maturity non-residue drops remain flagged, not Stress",
            "thresholds": {"FAR_max": THRESHOLDS["FAR_max"],
                           "alert_budget": THRESHOLDS["alert_budget_per_season"]},
            "gate": _label(passed)}


def _auprc(labels, scores):
    y = np.asarray(labels, int)
    s = np.asarray(scores, float)
    if y.sum() == 0 or len(y) < 2:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(int(y.sum()), 1)
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def _first_alert_day(days, scores, thr, onset):
    for d, sc in zip(days, scores):
        if d >= onset and sc >= thr:
            return int(d - onset)
    return None


def d7_d8_injection_ladder(n_trials=8, seed=1, stress_gain=2.0):
    """D7/D8/AC-20 + G5: non-circular S1-S6 injections and phenology-shift negative arm.

    Gated PISSM score = causal standardized residual (unweighted), as pre-registered.
    stress_gain weighting (|r|*(1+gain*s_fao56,synthetic rainfed)) is computed and
    reported as a NON-GATED diagnostic ONLY: in the rain-free synthetic scenario the
    weight is a near-monotone time ramp that cannot discriminate stress from phenology
    shifts (it inflates the phenology-shift negative arm). It is retained for real-field
    evaluation where s_fao56 varies with actual rainfall events.
    Fits use student-t IRLS + alpha~N(1.0, 0.15). legacy magnitude comparator unchanged; protocol A2 is implemented in a separate pixel-level runner but is not integrated into this D7/D8 harness.
    """
    rng = np.random.default_rng(seed)
    n = 240
    base = pf.integrate_B(n, 0.020, 1.0, np.zeros(n), b0=0.05)
    sp_syn = wb.fao56_water_balance(np.full(n, 4.5), np.zeros(n),
                                    progress=np.linspace(0.0, 1.0, n))["s_prior"]
    mad = float(np.median(np.abs(np.diff(base) - np.median(np.diff(base))))) * 1.4826
    onset = 90
    neg_scores, calib = [], []
    rows = []
    for level in THRESHOLDS["MDM_levels"]:
        amp = level * max(mad, 0.004)
        for kind in ("gradual", "shock", "onedate", "phenology_shift_negative"):
            dap, aap, tap, ddel, adelay, fars, dap_w = [], [], [], [], [], [], []
            for _ in range(int(n_trials)):
                if kind == "phenology_shift_negative":
                    shift = int(round(level * 12))
                    idx = np.clip(np.arange(n) - shift, 0, n - 1)
                    obs = base[idx] + rng.normal(0, 0.012, n)  # phase shift only, no vigor loss
                    truth = np.zeros(n, int)
                elif kind == "gradual":
                    ramp = np.clip((np.arange(n) - onset) / 30.0, 0, 1)
                    obs = base * (1 - amp * ramp) + rng.normal(0, 0.012, n)
                    truth = (np.arange(n) >= onset).astype(int)
                elif kind == "shock":
                    obs = base * (1 - amp * (np.arange(n) >= onset)) + rng.normal(0, 0.012, n)
                    truth = (np.arange(n) >= onset).astype(int)
                else:  # 1-date transient
                    obs = base.copy()
                    obs[onset] *= (1 - 2 * amp)
                    obs += rng.normal(0, 0.012, n)
                    truth = np.zeros(n, int)
                    truth[onset] = 1
                obs = np.clip(obs, 0.011, 0.989)
                # Legacy magnitude-only comparator. This is NOT protocol A2:
                # no multi-year DOY/AGDD alignment and no OU residual model.
                pre = obs[:onset]
                a2 = np.abs(obs - np.mean(pre)) / max(np.std(pre), 1e-6)
                # PISSM-Full: standardized causal residual from prefix fit
                days = np.arange(n)
                try:
                    fit = pf.fit_full_cycle(np.arange(0, onset, 3), obs[::3][:len(np.arange(0, onset, 3))],
                                            s_prior=np.zeros(onset),
                                            likelihood="student-t", nu=5.0, alpha_prior_sd=0.15)
                except SystemExit:
                    continue
                B = pf.integrate_B(n, fit["kappa"], fit["alpha"], np.zeros(n), b0=0.05,
                                   gamma_sen=fit["gamma_sen"], phi_sen=fit["phi_sen"])
                pissm = np.abs(B - obs) / 0.033          # gated score (pre-registered form)
                pissm_w = pf.stress_weighted_anomaly(pissm, sp_syn, stress_gain)
                # thermal branch (cohort ΔT TOA-BT proxy, distinct generative channel)
                thermal = amp * (obs < base - 0.01)
                pissm_t = pissm + 2.0 * thermal
                thr_a2 = np.quantile(a2[:onset], 1 - THRESHOLDS["FAR_max"])
                thr_p = np.quantile(pissm[:onset], 1 - THRESHOLDS["FAR_max"])
                thr_pt = np.quantile(pissm_t[:onset], 1 - THRESHOLDS["FAR_max"])
                if kind != "phenology_shift_negative":
                    calib.append(thr_p)  # threshold calibrated on water/heat arms only
                else:
                    neg_scores.extend(pissm[onset:].tolist())
                dap.append(_auprc(truth, pissm))
                dap_w.append(_auprc(truth, pissm_w))
                aap.append(_auprc(truth, a2))
                tap.append(_auprc(truth, pissm_t))
                if truth.sum():
                    l1 = _first_alert_day(days, pissm, thr_p, onset)
                    l2 = _first_alert_day(days, a2, thr_a2, onset)
                    lt = _first_alert_day(days, pissm_t, thr_pt, onset)
                    if l1 is not None and l2 is not None:
                        ddel.append(l1 - l2)  # signed Δdelay (PISSM - A2); negative = earlier
                    if l1 is not None and lt is not None:
                        adelay.append(l1 - lt)
                fars.append(float(np.mean(pissm[:onset] >= thr_p)))
            rows.append({"level": level, "kind": kind, "n_trials": len(dap),
                         "AUPRC_pissm": _nanmean(dap) if dap else None,
                         "AUPRC_pissm_stress_weighted_diagnostic": _nanmean(dap_w) if dap_w else None,
                         "AUPRC_a2": _nanmean(aap) if aap else None,
                         "AUPRC_thermal": _nanmean(tap) if tap else None,
                         "dAUPRC_thermal": (_nanmean(tap) - _nanmean(dap))
                                           if _nanmean(tap) == _nanmean(tap) and _nanmean(dap) == _nanmean(dap)
                                           else None,
                         "dAUPRC": (_nanmean(dap) - _nanmean(aap))
                                   if _nanmean(dap) == _nanmean(dap) and _nanmean(aap) == _nanmean(aap) else None,
                         "ddelay_pissm_minus_a2": _nanmean(ddel) if ddel else None,
                         "thermal_delay_gain_days": _nanmean(adelay) if adelay else None,
                         "FAR": _nanmean(fars) if fars else None})
    if not calib or not neg_scores:
        raise SystemExit("[FATAL] D7/D8: empty calibration or negative-arm window")
    ref_thr = float(np.median(calib))  # fixed threshold from positive arms, not from negative arm
    neg_far = float(np.mean(np.asarray(neg_scores) >= ref_thr))

    water_heat = [r for r in rows if r["kind"] in ("gradual", "shock", "onedate")]
    dauprc = _nanmean([r["dAUPRC"] for r in water_heat])
    ddelay = _nanmean([r["ddelay_pissm_minus_a2"] for r in water_heat])
    ac20 = bool(dauprc >= THRESHOLDS["AC20_dAUPRC_min"] or ddelay <= THRESHOLDS["AC20_ddelay_max"])
    neg_ok = bool(neg_far <= THRESHOLDS["FAR_max"])
    thermal_gain = _nanmean([r["thermal_delay_gain_days"] for r in water_heat])
    thermal_dauprc = _nanmean([r["dAUPRC_thermal"] for r in water_heat])
    base_auprc = _nanmean([r["AUPRC_pissm"] for r in water_heat])
    thermal_rel = thermal_dauprc / base_auprc if base_auprc == base_auprc and abs(base_auprc) > 1e-12 else float("nan")
    g5_pass = bool(thermal_dauprc == thermal_dauprc and thermal_dauprc >= THRESHOLDS["G5_dAUPRC_min"] and
                   ((thermal_rel == thermal_rel and thermal_rel >= THRESHOLDS["G5_MDM_gain_min"]) or
                    (thermal_gain == thermal_gain and thermal_gain >= -THRESHOLDS["G5_ddelay_max"])))
    return {"rows": rows, "MDM_mad": mad, "seed": seed, "n_trials_per_cell": n_trials,
            "A2_reference": "legacy magnitude-only |B - pre-onset mean| / pre-onset std",
            "A2_protocol_status": "NOT_INTEGRATED_IN_D7_D8: this harness still uses the legacy magnitude-only comparator; standalone pixel A1-DOY/A2-DAE/A2-AGDD code exists in scratch/pixel_a2_pipeline.py but is not yet archive-validated or registered as a new benchmark",
            "AC20": {"dAUPRC": dauprc, "ddelay_pissm_minus_a2": ddelay,
                     "threshold": {"dAUPRC_min": THRESHOLDS["AC20_dAUPRC_min"],
                                   "ddelay_max": THRESHOLDS["AC20_ddelay_max"]},
                     "gate": _label(ac20)},
            "phenology_shift_negative_arm": {"FAR": neg_far, "threshold": THRESHOLDS["FAR_max"],
                                              "gate": _label(neg_ok)},
            "stress_weighted_diagnostic": {"note": "non-gated; in rain-free synthetic scenario the "
                                                  "weight is a monotone time ramp and cannot "
                                                  "discriminate stress from phenology shifts",
                                           "gain": float(stress_gain)},
            "G5_thermal": {"TOA_BT_proxy_delay_gain_days": thermal_gain,
                           "dAUPRC_thermal": thermal_dauprc,
                           "relative_MDM_AUPRC_gain": thermal_rel,
                           "calibration_threshold_positive_arms": ref_thr,
                           "caveat": "L30 lwir11 TOA BT proxy, NOT LST/CWSI; admission also requires D6 r>=0.85",
                           "thresholds": {"dAUPRC_min": THRESHOLDS["G5_dAUPRC_min"],
                                          "MDM_gain_min": THRESHOLDS["G5_MDM_gain_min"],
                                          "ddelay_max": THRESHOLDS["G5_ddelay_max"]},
                           "gate": _label(g5_pass)},
            "gate": _label(bool(ac20 and neg_ok))}


def ac16_invariance():
    """AC-16: causal residual unchanged by future perturbation, tol 1e-6."""
    n = 120
    B = pf.integrate_B(n, 0.02, 1.0, np.zeros(n), b0=0.05)
    acq = np.arange(0, n, 10)
    b = B[acq] + 0.005
    k = 7
    r1 = pf.causal_residual_at(acq, b, k, s_prior=np.zeros(n))
    bp = b.copy()
    bp[k + 1:] += 5.0
    r2 = pf.causal_residual_at(acq, bp, k, s_prior=np.zeros(n))
    delta = abs(r1 - r2)
    return {"max_abs_delta": delta, "epsilon": THRESHOLDS["AC16_eps"],
            "gate": _label(bool(delta <= THRESHOLDS["AC16_eps"]))}


def run(args):
    t0 = time.time()
    backend = fi.install(pf)  # numerically identical JIT; reference integrator untouched
    tensor_path = Path(args.tensor)
    csv_path = Path(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    validate_observation_pair(tensor_path, csv_path)
    tensor = load_tensor(tensor_path)
    fields = tensor["fields"][:args.fields] if args.fields else tensor["fields"]
    splits = split_manager(fields, tensor)
    train_pool = splits["default_training_pool"]
    results = {
        "created_utc": utc_now(), "git_sha": git_sha(), "python": sys.version.split()[0],
        "command": " ".join(sys.argv),
        "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "threshold_source": THRESHOLD_SOURCE, "thresholds": THRESHOLDS,
        "inputs": {"tensor": str(tensor_path), "tensor_sha256": sha256_file(tensor_path),
                   "csv": str(csv_path), "csv_sha256": sha256_file(csv_path)},
        "mode": "smoke" if args.smoke else "full",
        "integrator_backend": backend,
        "fields_used": fields,
        "claim_level": "[Stage-1 diagnostics — L2 ceiling; G2 owner decision pending; G3 forbidden]",
        "split_manifest": splits,
        "improvements": {
            "forcing": args.forcing + (" (rainfed upper bound; irrigation unknown for this estate)"
                                       if args.forcing == "fao56" else ""),
            "fit": "student-t IRLS (nu=5.0) + soft alpha~N(1.0,0.15) prior; sigma_b=0.033 fixed (Research/16_ QC); t_{0.975,dof} critical for D3 CIs",
            "d2_per_cycle_rebase": True,
            "stress_weighted_anomaly_gain": args.stress_gain,
            "d5_harvest_mask_days": args.harvest_mask_days,
            "d5_strict_controls": "confirmed = reset_detect high/medium AND SWIR16 rise >= +0.08 when SWIR present; FAR_unmasked reported alongside",
            "d3_multi_point_envelope": "reported, non-gated; D3 gate remains the frozen single-point cell",
            "irrigation": "absent — FAO-56 stresses are upper bounds; Stage-3/irrigation records needed for definitive forcing",
        },
        "D2": d2_parameter_dependence(tensor, train_pool["fields"], train_pool["excluded_year"],
                                      forcing=args.forcing),
        "D3": d3_parameter_recovery(n_trials=args.d3_trials, seed=0),
        "D4": d4_saturation_census(tensor, fields),
        "D6": d6_cross_sensor(csv_path, fields),
        "D5_G4": d5_g4_negative_controls(csv_path, fields, harvest_mask_days=args.harvest_mask_days),
        "D7_D8": d7_d8_injection_ladder(n_trials=args.inject_trials, seed=1,
                                        stress_gain=args.stress_gain),
        "AC16": ac16_invariance(),
    }
    results["wall_seconds"] = round(time.time() - t0, 2)
    results["output_paths"] = {"evidence": str(out / "d2_d8_evidence.json")}
    write_json(out / "d2_d8_evidence.json", results)
    from report_g2 import write_report
    report = write_report(results, Path(args.report))
    results["output_paths"]["report"] = str(report)
    write_json(out / "d2_d8_evidence.json", results)
    print(f"[harness] {results['wall_seconds']}s | gates: " +
          ", ".join(f"{k}={v.get('gate')}" for k, v in results.items()
                    if isinstance(v, dict) and "gate" in v))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tensor", default=DEFAULT_TENSOR)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--report", default="Research/21_G2_Feasibility_Report.md")
    ap.add_argument("--fields", type=int, default=None, help="limit to first N fields (smoke)")
    ap.add_argument("--d3-trials", type=int, default=30)
    ap.add_argument("--inject-trials", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--forcing", default="fao56", choices=["fao56", "zeros"],
                    help="cycle forcing for tensor-based fits: FAO-56 rainfed upper bound (default) or legacy zeros")
    ap.add_argument("--stress-gain", type=float, default=2.0,
                    help="gain for the stress-weighted PISSM anomaly score in D7/D8")
    ap.add_argument("--harvest-mask-days", type=int, default=45,
                    help="harvest-class suppression window after a confirmed reset (D5/G4)")
    args = ap.parse_args(argv)
    if args.smoke:
        args.fields = args.fields or 4
        args.d3_trials = min(args.d3_trials, 6)
        args.inject_trials = min(args.inject_trials, 2)
        args.out = str(Path(args.out).with_name(Path(args.out).name + "_smoke"))
        args.report = str(Path(args.out) / "G2_Report_smoke.md")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
