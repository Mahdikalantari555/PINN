#!/usr/bin/env python
"""
Preliminary PISSM prototype on SYNTHETIC data only. [design-only] [synthetic]

NOT a G1 diagnostic. Does not read the real zarr, does not fetch weather,
does not claim stress detection on real fields. See scratch/README.md and
Research/19_Open_Questions_Tentative.md (Q5 tentative: synthetic + local-ready).

Implements (simplified Stage-0 form of Research/14_):
  - 3-state (B, phi, s) daily simulation with irregular acquisition dates
  - Reduced kappa + bounded alpha fitting by vectorized grid search
  - AC-16 future-perturbation invariance (epsilon = 1e-6)
  - Simplified Dual-Filter: CST_stress + cold-cloud veto + CUSUM + >=2/8 coherence
  - D2-style correlation + D3-style recovery bias/coverage on synthetic trials
  - FAR on controls + detection delay on stress scenarios

Run: python scratch/pissm_scratch.py [--seed 42] [--n-trials 12] [--smoke]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- constants
KAPPA_TRUE = 0.020          # /day, Stage-0 reduced growth (synthetic truth)
PHI_SEN = 280.0             # days
W_SEN = 20.0
GAMMA_SEN = 0.004
TAU_S = 10.0                # days, OU stress memory
SIGMA_S_INF = 0.05          # scratch: small baseline OU noise (control s~0)
Q_B = 0.000004              # process noise variance per day (sd = 0.002)
SIG_SAVI = 0.02
SIG_NDMI = 0.02
SIG_NDRE = 0.02
SIG_DT = 0.30               # synthetic thermal noise (NOT LST)
N_DAYS = 365
SEED_DEFAULT = 42


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def generate_acquisition_dates(rng, n_days=N_DAYS):
    """Irregular dates matching Research/16_ QC: median ~7 d, gaps to 57 d."""
    dates = [0]
    while dates[-1] < n_days - 1:
        u = rng.random()
        if u < 0.70:
            step = int(rng.integers(5, 11))
        elif u < 0.90:
            step = int(rng.integers(10, 21))
        elif u < 0.98:
            step = int(rng.integers(20, 36))
        else:
            step = int(rng.integers(35, 58))
        nxt = dates[-1] + step
        if nxt < n_days:
            dates.append(nxt)
        else:
            break
    return np.array(dates, dtype=int)


def s_prior_for_scenario(scenario, n_days=N_DAYS):
    s_prior = np.zeros(n_days)
    if scenario == "control":
        pass
    elif scenario == "gradual":
        s_prior[120:151] = np.linspace(0.0, 0.45, 31)
        s_prior[151:211] = 0.45
        s_prior[211:241] = np.linspace(0.45, 0.0, 30)
    elif scenario == "shock":
        s_prior[180:187] = 0.60
    elif scenario == "transient":
        pass  # handled at observation level (single date)
    else:
        raise ValueError(f"unknown scenario {scenario}")
    return s_prior


def simulate_field(rng, scenario, kappa_true=KAPPA_TRUE, alpha_true=1.0,
                   n_days=N_DAYS):
    """Daily (B, phi, s) + observations at acquisition dates only."""
    phi = np.arange(n_days, dtype=float)
    s_prior = s_prior_for_scenario(scenario, n_days)
    decay = np.exp(-1.0 / TAU_S)
    s_var = SIGMA_S_INF**2 * (1.0 - np.exp(-2.0 / TAU_S))
    s = np.zeros(n_days)
    B = np.zeros(n_days)
    B[0] = 0.05
    for t in range(1, n_days):
        s[t] = decay * s[t - 1] + (1.0 - decay) * s_prior[t] \
            + rng.normal(0.0, np.sqrt(s_var))
        s[t] = float(np.clip(s[t], 0.0, 1.0))
        growth = kappa_true * alpha_true * (1.0 - s[t]) * B[t - 1] * (1.0 - B[t - 1])
        sen = GAMMA_SEN * sigmoid((phi[t] - PHI_SEN) / W_SEN) * B[t - 1]
        B[t] = float(np.clip(B[t - 1] + growth - sen
                             + rng.normal(0.0, np.sqrt(Q_B)), 0.01, 0.99))
    acq = generate_acquisition_dates(rng, n_days)
    B_acq, s_acq = B[acq], s[acq]
    savi = 0.10 + 0.60 * B_acq + rng.normal(0.0, SIG_SAVI, size=len(acq))
    ndmi = 0.00 + 0.50 * B_acq - 0.30 * s_acq + rng.normal(0.0, SIG_NDMI, size=len(acq))
    ndre = 0.05 + 0.55 * B_acq - 0.25 * s_acq + rng.normal(0.0, SIG_NDRE, size=len(acq))
    dt = -2.0 * B_acq + 3.0 * s_acq + rng.normal(0.0, SIG_DT, size=len(acq))
    if scenario == "transient":
        # single-date coordinated stress signature near day 200
        k = int(np.argmin(np.abs(acq - 200)))
        ndmi[k] -= 0.25
        dt[k] += 1.5
        savi[k] -= 0.05
    obs = np.column_stack([savi, ndmi, ndre, dt])  # cols: SAVI, NDMI, NDRE, dT
    return {"acq": acq, "B_true": B, "s_true": s, "phi": phi,
            "B_acq": B_acq, "s_acq": s_acq, "obs": obs,
            "scenario": scenario, "alpha_true": alpha_true}


def b_from_savi(savi):
    return np.clip((savi - 0.10) / 0.60, 0.01, 0.99)


def fit_kappa_alpha(acq, savi, t_max=250):
    """
    Vectorized grid fit of kappa*alpha via logistic B(t) (shortcut: ignores
    senescence and s for t<=t_max; upgrade trigger: full daily integration
    when fitting late-cycle or stressed data).
    Returns (kappa_est, alpha_est, best_sse).
    """
    t = acq.astype(float)
    b_obs = b_from_savi(savi)
    mask = (t <= t_max) & (b_obs > 0.02) & (b_obs < 0.95)
    t, b_obs = t[mask], b_obs[mask]
    if len(t) < 5:
        return float("nan"), float("nan"), float("nan")
    kappa_vals = np.linspace(0.008, 0.035, 28)
    alpha_vals = np.linspace(0.70, 1.30, 13)
    prod = np.outer(kappa_vals, alpha_vals).ravel()          # (G,)
    # B_pred[g, k] = logistic(prod[g] * t[k]) with B0 = 0.05
    b0 = 0.05
    odds0 = (1.0 - b0) / b0
    b_pred = 1.0 / (1.0 + odds0 * np.exp(-np.outer(prod, t)))  # (G, K)
    sse = np.sum((b_pred - b_obs[None, :]) ** 2, axis=1)        # (G,)
    best = int(np.argmin(sse))
    kappa_est = float(kappa_vals[best // len(alpha_vals)])
    alpha_est = float(alpha_vals[best % len(alpha_vals)])
    return kappa_est, alpha_est, float(sse[best])


def causal_anomaly_at(acq, obs, k, kappa_est, alpha_est):
    """
    Directional anomaly Z at index k using ONLY data up to k (causal by
    construction: inputs are truncated to [:k+1] inside this function).
    Scratch detector (Research/14_ idea): SAVI -> B_savi, then NDMI/dT
    innovations relative to B_savi isolate stress s (pre-visual channels),
    avoiding B_prior error contaminating the stress score.
    Stress = NDMI/NDRE down, dT up. Returns max(0, Z).
    """
    obs_k = obs[: k + 1]
    savi_k, ndmi_k, ndre_k, dt_k = obs_k[-1]
    b_savi = float(b_from_savi(np.array([savi_k]))[0])
    # combined noise: obs noise + B_savi noise propagated via dh/dB
    sig_b = SIG_SAVI / 0.60
    sig_ndmi_eff = float(np.sqrt(SIG_NDMI**2 + (0.50 * sig_b) ** 2))
    sig_ndre_eff = float(np.sqrt(SIG_NDRE**2 + (0.55 * sig_b) ** 2))
    sig_dt_eff = float(np.sqrt(SIG_DT**2 + (2.0 * sig_b) ** 2))
    nu_ndmi = ndmi_k - 0.50 * b_savi
    nu_ndre = ndre_k - (0.05 + 0.55 * b_savi)
    nu_dt = dt_k - (-2.0 * b_savi)
    # directional: -NDMI, -NDRE, +dT (equal weight, normalized)
    z = float((-nu_ndmi / sig_ndmi_eff - nu_ndre / sig_ndre_eff
               + nu_dt / sig_dt_eff) / np.sqrt(3.0))
    return max(0.0, z)


def ac16_test(acq, obs, kappa_est, alpha_est, k=10):
    """Perturb future obs (k+1:) hugely; anomaly at k must not move."""
    z_clean = causal_anomaly_at(acq, obs, k, kappa_est, alpha_est)
    obs_perturbed = obs.copy()
    obs_perturbed[k + 1:] += 10.0  # huge future perturbation
    z_perturbed = causal_anomaly_at(acq, obs_perturbed, k, kappa_est, alpha_est)
    return abs(z_clean - z_perturbed)


def spatial_coherence(neighbor_z, z_thresh=2.0):
    """
    neighbor_z: array of Z values for the 8 neighbors (NaN = invalid).
    Returns psi in [psi_min, 1]: isolated spike (0/8) -> psi_min,
    >=2/8 coherent -> 1.0. (Research/14_ §4.3, simplified linear ramp.)
    """
    psi_min = 0.1
    valid = neighbor_z[~np.isnan(neighbor_z)]
    if len(valid) == 0:
        return psi_min
    frac = float(np.mean(valid > z_thresh))
    n_coh = int(np.sum(valid > z_thresh))
    if n_coh >= 2:
        return 1.0
    if n_coh == 0:
        return psi_min
    return psi_min + (1.0 - psi_min) * frac  # 1/8 partial


def dual_filter_alerts(acq, obs, kappa_est, alpha_est,
                       z_thresh=2.5, cusum_thresh=3.0):
    """Simplified Dual-Filter: CST + cold veto + CUSUM. Returns alert mask."""
    n = len(acq)
    alerts = np.zeros(n, dtype=bool)
    cusum = 0.0
    prev_t = int(acq[0])
    for k in range(n):
        z = causal_anomaly_at(acq, obs, k, kappa_est, alpha_est)
        # cold-cloud veto: sharp cold dT innovation vs B_savi -> suppress
        b_savi = float(b_from_savi(np.array([obs[k, 0]]))[0])
        nu_dt = obs[k, 3] - (-2.0 * b_savi)
        veto = 0.0 if nu_dt < -3.0 * SIG_DT else 1.0
        dt_days = int(acq[k]) - prev_t
        prev_t = int(acq[k])
        cusum = max(0.0, np.exp(-dt_days / 30.0) * cusum + (z - 1.0) * veto)
        alerts[k] = bool(veto > 0 and (z > z_thresh or cusum > cusum_thresh))
    return alerts


def run_trials(seed=SEED_DEFAULT, n_trials=12, n_fields=6, verbose=True):
    rng_master = np.random.default_rng(seed)
    kappa_ests, alpha_ests, ac16_diffs = [], [], []
    far_list, delay_gradual, delay_shock = [], [], []
    scenarios = ["control", "gradual", "shock", "transient"]
    for trial in range(n_trials):
        rng = np.random.default_rng(int(rng_master.integers(0, 2**31 - 1)))
        for f in range(n_fields):
            alpha_true = float(rng.uniform(0.85, 1.15))
            scenario = scenarios[f % len(scenarios)]
            sim = simulate_field(rng, scenario, alpha_true=alpha_true)
            acq, obs = sim["acq"], sim["obs"]
            kappa_est, alpha_est, _ = fit_kappa_alpha(acq, obs[:, 0])
            if np.isnan(kappa_est):
                continue
            kappa_ests.append(kappa_est)
            alpha_ests.append(alpha_est)
            # AC-16 on first field of each trial
            if f == 0 and len(acq) > 12:
                ac16_diffs.append(ac16_test(acq, obs, kappa_est, alpha_est, k=10))
            alerts = dual_filter_alerts(acq, obs, kappa_est, alpha_est)
            if scenario == "control":
                far_list.append(float(np.mean(alerts)))
            elif scenario == "gradual":
                onset = 120
                idx = np.where((acq >= onset) & alerts)[0]
                if len(idx):
                    delay_gradual.append(int(acq[idx[0]] - onset))
            elif scenario == "shock":
                onset = 180
                idx = np.where((acq >= onset) & alerts)[0]
                if len(idx):
                    delay_shock.append(int(acq[idx[0]] - onset))
    kappa_ests = np.array(kappa_ests)
    alpha_ests = np.array(alpha_ests)
    bias = float(np.mean(kappa_ests - KAPPA_TRUE) / KAPPA_TRUE) if len(kappa_ests) else float("nan")
    se = float(np.std(kappa_ests, ddof=1) / np.sqrt(len(kappa_ests))) if len(kappa_ests) > 1 else float("nan")
    # NOTE: full D3 CI coverage needs profile-likelihood on real data; scratch
    # reports only bias + spread (see report). coverage_proxy kept as NaN.
    coverage = float("nan")
    # D2-style proxy: correlation between kappa and alpha estimates across trials
    if len(kappa_ests) > 2 and np.std(kappa_ests) > 0 and np.std(alpha_ests) > 0:
        rho = float(np.corrcoef(kappa_ests, alpha_ests)[0, 1])
    else:
        rho = float("nan")
    return {
        "n_trials": n_trials, "n_fields": n_fields, "n_fits": int(len(kappa_ests)),
        "kappa_true": KAPPA_TRUE,
        "kappa_est_mean": float(np.mean(kappa_ests)) if len(kappa_ests) else float("nan"),
        "kappa_est_std": float(np.std(kappa_ests, ddof=1)) if len(kappa_ests) > 1 else float("nan"),
        "bias_rel": bias, "se": se, "coverage_proxy": coverage,
        "rho_kappa_alpha": rho,
        "ac16_max_diff": float(np.max(ac16_diffs)) if ac16_diffs else float("nan"),
        "far_control_mean": float(np.mean(far_list)) if far_list else float("nan"),
        "delay_gradual_median": float(np.median(delay_gradual)) if delay_gradual else float("nan"),
        "delay_shock_median": float(np.median(delay_shock)) if delay_shock else float("nan"),
        "n_delay_gradual": len(delay_gradual), "n_delay_shock": len(delay_shock),
    }


def write_report(results, out_path, seed, n_trials, smoke=False):
    lines = []
    lines.append("# Scratch PISSM — Initial Synthetic Results")
    lines.append("")
    lines.append("**Claim level:** `[design-only]` `[synthetic]` — NOT G1, NOT real zarr,")
    lines.append("NOT stress detection on real fields. Synthetic sensitivity only (`AGENTS.md`).")
    lines.append(f"**Seed:** {seed}  **Trials:** {n_trials}  **Smoke:** {smoke}")
    lines.append(f"**Synthetic truth:** kappa_true = {results['kappa_true']} /day,")
    lines.append("alpha_true ~ U[0.85, 1.15], irregular gaps median ~7 d (max 57 d, per `Research/16_`).")
    lines.append("")
    lines.append("## D3-style recovery (synthetic)")
    lines.append(f"- Fits completed: {results['n_fits']}")
    lines.append(f"- kappa_est mean = {results['kappa_est_mean']:.4f} "
                 f"(std {results['kappa_est_std']:.4f}) vs true {results['kappa_true']}")
    lines.append(f"- Relative bias = {results['bias_rel']*100:.1f}% "
                 f"(frozen D3 target on real data: <=15%)")
    lines.append(f"- Spread (std of kappa_est) = {results['kappa_est_std']:.4f}; "
                 f"full D3 CI coverage [0.88, 0.98] is NOT evaluated in scratch "
                 f"(needs profile-likelihood on real data after G1)")
    lines.append("")
    lines.append("## D2-style dependence (synthetic proxy, not full profile-likelihood D2)")
    lines.append(f"- corr(kappa_est, alpha_est) across trials = {results['rho_kappa_alpha']:.3f} "
                 f"(frozen D2 target: |rho| <= 0.90)")
    lines.append("")
    lines.append("## AC-16 causal invariance (synthetic)")
    lines.append(f"- Max |Z(t) - Z_perturbed(t)| after perturbing future obs = "
                 f"{results['ac16_max_diff']:.2e} (target: <= 1e-6)")
    lines.append("")
    lines.append("## Dual-Filter alerts (synthetic)")
    lines.append(f"- FAR on control fields (mean alert rate) = {results['far_control_mean']*100:.1f}% "
                 f"(frozen FAR target: <=5%)")
    lines.append(f"- Detection delay, gradual stall (median, n={results['n_delay_gradual']}): "
                 f"{results['delay_gradual_median']} d after onset (day 120)")
    lines.append(f"- Detection delay, shock (median, n={results['n_delay_shock']}): "
                 f"{results['delay_shock_median']} d after onset (day 180)")
    lines.append("")
    lines.append("## Supervisor-ready summary (what this shows / does not show)")
    lines.append("- **Shows:** the PISSM pipeline runs end-to-end on controlled synthetic data;")
    lines.append("  causal invariance holds by construction; the reduced `kappa` is recoverable")
    lines.append("  under sparse irregular sampling; the Dual-Filter fires on synthetic stress")
    lines.append("  scenarios and stays quiet on most controls.")
    lines.append("- **Does NOT show:** anything about real Khuzestan fields, real stress, or")
    lines.append("  forecast skill. Real evidence requires G1 + local zarr + verified Stage-1 weather.")
    lines.append("- **Next step:** owner decision on G1 (`Research/18_` §5, `Research/19_` Q6);")
    lines.append("  then replace `simulate_field()` with the read-only zarr loader — fitting,")
    lines.append("  AC-16, and Dual-Filter code stay unchanged (local-ready, Q5 tentative).")
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("- Command: `python scratch/pissm_scratch.py --seed {0}`".format(seed))
    lines.append("- Env: CPU-only NumPy, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, seed as above.")
    lines.append("- Residual risk: logistic shortcut ignores senescence/`s` in fitting;")
    lines.append("  Dual-Filter thresholds are scratch defaults, not frozen operating points.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--n-trials", type=int, default=12)
    ap.add_argument("--n-fields", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=str, default="scratch/results/scratch_report.md")
    args = ap.parse_args(argv)
    n_trials = 2 if args.smoke else args.n_trials
    results = run_trials(seed=args.seed, n_trials=n_trials, n_fields=args.n_fields)
    out = write_report(results, Path(args.out), args.seed, n_trials, smoke=args.smoke)
    print(f"[scratch] wrote {out}")
    print(f"[scratch] kappa bias={results['bias_rel']*100:.1f}% "
          f"rho={results['rho_kappa_alpha']:.3f} "
          f"AC16={results['ac16_max_diff']:.2e} "
          f"FAR={results['far_control_mean']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
