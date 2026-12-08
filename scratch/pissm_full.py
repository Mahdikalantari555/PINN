#!/usr/bin/env python
"""
Full-ish daily PISSM integrator + fit scaffold (Stage 0 core, Stage-1-ready forcing slot).

States: B in [0,1] canopy vigor, phi >= 0 physiological age, s in [0,1] OU stress.
This is a research-grade implementation of Research/14_, not production.

Fit method: bounded least_squares on daily B dynamics against b_from_savi observations,
with an s_prior forcing slot. In Stage 0 pass s_prior=0; with Stage-1 weather pass FAO-56
deficit; with no weather pass the NDMI/dT-derived proxy from estimate_s_prior_from_obs()
(label as a proxy — it is NOT ground-truth stress).

Strict invariance: causal_residual_at(...) fits ONLY on obs up to index k.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools.common import b_from_savi  # noqa: E402

GAMMA_SEN_DEFAULT = 0.004
PHI_SEN_DEFAULT = 280.0
W_SEN_DEFAULT = 20.0
TAU_S = 10.0
SIGMA_S_INF = 0.05


def sen_gate(phi, phi_sen=PHI_SEN_DEFAULT, w_sen=W_SEN_DEFAULT):
    return 1.0 / (1.0 + np.exp(-np.clip((phi - phi_sen) / w_sen, -60, 60)))


def stress_ou_step(s_prev, s_prior, dt=1.0, tau_s=TAU_S, sigma_inf=SIGMA_S_INF):
    decay = np.exp(-dt / tau_s)
    var = sigma_inf**2 * (1.0 - np.exp(-2.0 * dt / tau_s))
    return s_prior + (s_prev - s_prior) * decay, var


def integrate_B(n_days, kappa, alpha, s_prior=None, b0=0.05,
                gamma_sen=GAMMA_SEN_DEFAULT, phi_sen=PHI_SEN_DEFAULT, w_sen=W_SEN_DEFAULT):
    if s_prior is None:
        s_prior = np.zeros(n_days)
    s_prior = np.asarray(s_prior, dtype=float)
    B = np.empty(n_days)
    B[0] = float(np.clip(b0, 0.01, 0.99))
    phi = np.arange(n_days, dtype=float)
    s = np.zeros(n_days)
    for t in range(1, n_days):
        s[t], _ = stress_ou_step(s[t - 1], s_prior[t])
        growth = kappa * alpha * (1.0 - s[t]) * B[t - 1] * (1.0 - B[t - 1])
        sen = gamma_sen * sen_gate(phi[t], phi_sen, w_sen) * B[t - 1]
        B[t] = float(np.clip(B[t - 1] + growth - sen, 0.01, 0.99))
    return B


def _unpack(theta):
    # theta = [log kappa, logit alpha_star, gamma_sen, phi_sen]
    log_kappa, a_logit, gamma_sen, phi_sen = theta
    kappa = float(np.exp(log_kappa))
    alpha = float(0.65 + (1.35 - 0.65) / (1.0 + np.exp(-a_logit)))
    return kappa, alpha, float(gamma_sen), float(phi_sen)


def _pack(kappa, alpha, gamma_sen, phi_sen):
    a_frac = (alpha - 0.65) / (1.35 - 0.65)
    a_logit = np.log(np.clip(a_frac, 1e-4, 1 - 1e-4) / (1 - np.clip(a_frac, 1e-4, 1 - 1e-4)))
    return [np.log(kappa), a_logit, gamma_sen, phi_sen]


def residuals(theta, acq, b_obs, s_prior, sigma_b):
    kappa, alpha, gamma_sen, phi_sen = _unpack(theta)
    n_days = int(acq.max()) + 1
    sp = np.asarray(s_prior[:n_days], dtype=float)
    B = integrate_B(n_days, kappa, alpha, sp, b0=0.05, gamma_sen=gamma_sen, phi_sen=phi_sen)
    return (B[acq] - b_obs) / sigma_b


def _student_t_weights(r, sigma2, nu):
    return (nu + 1.0) / (nu + (np.asarray(r, dtype=float) ** 2) / max(sigma2, 1e-12))


def stress_weighted_anomaly(residuals_std, s_prior, gain=2.0):
    """
    PISSM stress-aware anomaly score: |standardized residual| amplified on days when the
    (forcing) water balance says the crop is stressed. Bounded, monotone in both inputs.
    s_prior must be in [0, 1] (depletion fraction); gain is dimensionless.
    """
    r = np.abs(np.asarray(residuals_std, dtype=float))
    s = np.clip(np.asarray(s_prior, dtype=float), 0.0, 1.0)
    return r * (1.0 + float(gain) * s)


def fit_full_cycle(acq, b_obs, s_prior=None, sigma_b=0.033, x0=None, max_nfev=400,
                   likelihood="normal", nu=5.0, alpha_prior_sd=None):
    """
    Fit reduced full model on ONE cycle (acq days relative to cycle start).
    Returns dict with estimates, approximate covariance (or None), and success flag.

    likelihood: "normal" (default; legacy behavior) or "student-t" (robust IRLS with ν,
        downweights outliers; typically inflates intervals toward nominal coverage).
    sigma_b: observation noise in units of B (default 0.033). Pass sigma_b=None to
        ESTIMATE it from residuals (1.4826·MAD) — estimates are scale-invariant, only the
        covariance/SEs are rescaled. Recommended when noise is unknown (real runs).
    alpha_prior_sd: if set (e.g. 0.15), appends a soft Bayesian prior row
        (α - 1.0) / alpha_prior_sd so weakly-observed cycles shrink α toward 1.0
        (partial pooling toward the pre-registered vigor prior), reducing bound fits.
    Both defaults preserve the legacy normal fit path.
    """
    acq = np.asarray(acq, dtype=int)
    b_obs = np.asarray(b_obs, dtype=float)
    ok = np.isfinite(b_obs) & (b_obs > 0.02) & (b_obs < 0.98)
    acq, b_obs = acq[ok], b_obs[ok]
    if len(acq) < 6:
        raise SystemExit(f"insufficient usable observations for cycle fit ({len(acq)})")
    n_days = int(acq.max()) + 1
    if s_prior is None:
        s_prior = np.zeros(n_days)
    s_prior = np.asarray(s_prior, dtype=float)
    if len(s_prior) < n_days:
        s_prior = np.pad(s_prior, (0, n_days - len(s_prior)))
    estimate_sigma = sigma_b is None
    sigma_b_provisional = 0.033
    if estimate_sigma:
        sigma_b = sigma_b_provisional  # scale-invariant estimates; only covariance is rescaled below
    else:
        sigma_b_provisional = sigma_b
    if likelihood not in ("normal", "student-t"):
        raise ValueError("likelihood must be 'normal' or 'student-t'")
    nu = float(nu)
    if likelihood == "student-t" and nu <= 2.0:
        raise ValueError("student-t nu must be > 2")

    def _aug_residuals(theta, weights=None):
        r = residuals(theta, acq, b_obs, s_prior, sigma_b)
        if weights is not None:
            r = r * np.sqrt(weights)
        if alpha_prior_sd is not None:
            alpha = _unpack(theta)[1]
            r = np.concatenate([r, [(alpha - 1.0) / float(alpha_prior_sd)]])
        return r

    if x0 is None:
        x0 = _pack(0.016, 1.05, GAMMA_SEN_DEFAULT, PHI_SEN_DEFAULT)
    lb = _pack(0.008, 0.65, 0.0, 200.0)
    ub = _pack(0.045, 1.35, 0.012, 360.0)
    eff_n = float(len(acq))
    try:
        from scipy.optimize import least_squares
        # (plain solve first to keep the legacy path cheap and deterministic)
        res = least_squares(lambda th: _aug_residuals(th), x0, bounds=(lb, ub),
                            max_nfev=max_nfev)
        if likelihood == "student-t":
            sigma2 = float(np.mean(residuals(res.x, acq, b_obs, s_prior, sigma_b) ** 2) + 1e-12)
            for _ in range(6):
                r = residuals(res.x, acq, b_obs, s_prior, sigma_b)
                w = _student_t_weights(r, sigma2, nu)
                res = least_squares(lambda th: _aug_residuals(th, w), res.x,
                                    bounds=(lb, ub), max_nfev=max_nfev)
                sigma2 = float(np.sum(w * residuals(res.x, acq, b_obs, s_prior, sigma_b) ** 2) /
                               max(np.sum(w) - len(res.x), 1.0)) + 1e-12
            r = residuals(res.x, acq, b_obs, s_prior, sigma_b)
            eff_n = float(np.sum(_student_t_weights(r, sigma2, nu)))
        theta, cost, success = res.x, float(2 * res.cost), bool(res.success)
        try:
            n, p = len(res.fun), len(res.x)
            dof = max(n - p, 1)
            jac = res.jac
            jtj = jac.T @ jac
            bread = np.linalg.pinv(jtj)
            if likelihood == "student-t":
                # estimated-variance WLS: cov = sigma2_hat * pinv(JᵀWJ), sigma2_hat from data rows
                n_data = jac.shape[0] - (1 if alpha_prior_sd is not None else 0)
                datafun = res.fun[:n_data]
                sigma2_eff = float(np.sum(datafun**2) / max(n_data - len(res.x), 1)) + 1e-12
                cov_theta = sigma2_eff * bread
            else:
                # legacy scale: identical to sigma²·pinv(JᵀJ)
                cov_theta = (np.sum(res.fun**2) / dof) * bread
            cov_kappa = cov_theta[0, 0] * np.exp(2 * theta[0])  # dkappa/dlogkappa = kappa
        except Exception:
            cov_theta = None
            cov_kappa = None
    except Exception:
        # conservative fallback: coarse grid over kappa only with alpha=1, fixed senescence
        kappas = np.linspace(0.008, 0.045, 38)
        best, best_sse = None, np.inf
        for k in kappas:
            r = residuals(_pack(k, 1.0, GAMMA_SEN_DEFAULT, PHI_SEN_DEFAULT), acq, b_obs, s_prior, sigma_b)
            sse = float(np.sum(r * r))
            if sse < best_sse:
                best, best_sse = k, sse
        theta = np.array(_pack(best, 1.0, GAMMA_SEN_DEFAULT, PHI_SEN_DEFAULT))
        cost, success, cov_theta, cov_kappa = best_sse, True, None, None
    if estimate_sigma:
        rb = sigma_b * residuals(theta, acq, b_obs, s_prior, sigma_b)  # residuals in b units
        sigma_hat = float(np.clip(1.4826 * np.median(np.abs(rb - np.median(rb))), 0.006, 0.25))
        scale2 = (sigma_hat / sigma_b) ** 2
        if cov_theta is not None:
            cov_theta = cov_theta * scale2
            cov_kappa = cov_theta[0, 0] * np.exp(2 * theta[0])
        sigma_b_used, sigma_b_mode = sigma_hat, "estimated_1.4826MAD"
    else:
        sigma_b_used, sigma_b_mode = float(sigma_b), "fixed"
    kappa, alpha, gamma_sen, phi_sen = _unpack(theta)
    prod = kappa * alpha
    out = {"kappa": kappa, "alpha": alpha, "kappa_alpha_product": prod,
           "sigma_b_used": float(sigma_b_used), "sigma_b_mode": sigma_b_mode,
           "gamma_sen": gamma_sen, "phi_sen": phi_sen,
           "sse_sigma2": cost, "n_obs": int(len(acq)), "n_days": int(n_days),
           "success": success,
           "likelihood": likelihood, "nu": (nu if likelihood == "student-t" else None),
           "alpha_prior_sd": alpha_prior_sd, "effective_n": eff_n,
           "kappa_se_approx": float(np.sqrt(cov_kappa)) if cov_kappa is not None and np.isfinite(cov_kappa) else None}
    if cov_theta is not None:
        try:
            dkappa = kappa
            da = (1.35 - 0.65) * (1 / (1 + np.exp(-theta[1]))) * (1 - 1 / (1 + np.exp(-theta[1])))
            var_prod = (alpha * np.sqrt(cov_theta[0, 0]) * dkappa) ** 2 \
                + (kappa * np.sqrt(cov_theta[1, 1]) * da) ** 2 \
                + 2 * alpha * dkappa * kappa * da * cov_theta[0, 1]
            out["kappa_alpha_product_se_approx"] = float(np.sqrt(max(var_prod, 0.0)))
        except Exception:
            out["kappa_alpha_product_se_approx"] = None
    return out


def estimate_s_prior_from_obs(b, ndmi=None, ndre=None, dt=None):
    """
    Heuristic Stage-0 stress proxy (NOT ground truth): low-stress slope estimated from
    all points, residuals converted to [0,1] via robust sigma. Use only as forcing when no
    weather exists; label outputs as proxy.
    """
    b = np.asarray(b, dtype=float)
    contrib = []
    for arr, sign in ((ndmi, -1.0), (ndre, -1.0), (dt, 1.0)):
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float)
        ok = np.isfinite(arr) & np.isfinite(b)
        if ok.sum() < 8:
            continue
        idx = np.where(ok)[0]
        # fit nominal slope, then refit on the upper envelope (non-stress points)
        keep = np.ones(idx.shape, dtype=bool)
        coef = np.polyfit(b[idx], arr[idx], 1)
        for _ in range(3):
            resid = arr[idx] - np.polyval(coef, b[idx])
            sigma = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-6
            new_keep = resid > -1.5 * sigma   # stress pulls NDMI/NDRE DOWN
            if new_keep.sum() < 6 or np.array_equal(new_keep, keep):
                keep = new_keep if new_keep.sum() >= 6 else keep
                break
            keep = new_keep
            coef = np.polyfit(b[idx[keep]], arr[idx[keep]], 1)
        resid = arr[idx] - np.polyval(coef, b[idx])
        sigma = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-6
        proxy = np.clip(sign * resid / (3.0 * sigma), 0.0, 1.0)
        full = np.zeros_like(b)
        full[idx] = proxy
        contrib.append(full)
    if not contrib:
        return np.zeros_like(b)
    return np.max(np.vstack(contrib), axis=0)


def causal_residual_at(acq, b_obs, k, s_prior=None, sigma_b=0.033):
    """Standardized residual at acquisition index k using ONLY obs[:k+1]."""
    acq, b_obs = np.asarray(acq, dtype=int), np.asarray(b_obs, dtype=float)
    prefix_acq, prefix_b = acq[:k + 1], b_obs[:k + 1]
    sp = None if s_prior is None else np.asarray(s_prior, dtype=float)[:int(prefix_acq.max()) + 1]
    fit = fit_full_cycle(prefix_acq, prefix_b, s_prior=sp, sigma_b=sigma_b)
    n_days = int(acq[k]) + 1
    B = integrate_B(n_days, fit["kappa"], fit["alpha"],
                    np.zeros(n_days) if sp is None else np.pad(sp, (0, max(0, n_days - len(sp)))),
                    b0=0.05, gamma_sen=fit["gamma_sen"], phi_sen=fit["phi_sen"])
    return float((B[acq[k]] - b_obs[k]) / sigma_b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--field", type=int, required=True)
    ap.add_argument("--sensor", default="L30", choices=["L30", "S30"])
    ap.add_argument("--cycles", default=None, help="optional cycles.csv from cycle_reset.py")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    import json
    import pandas as pd
    df = pd.read_csv(args.csv, parse_dates=["date"])
    df = df[(df["field"] == args.field) & (df["sensor"].str.upper() == args.sensor.upper())].sort_values("date")
    if df.empty:
        raise SystemExit("no rows for selection")
    t0 = df["date"].min()
    acq = (df["date"] - t0).dt.days.to_numpy()
    b_obs = b_from_savi(df["SAVI"].to_numpy(float))
    results = []
    cycle_ranges = [(0, acq.max() + 1, "full_span_warned")]
    if args.cycles:
        cyc = pd.read_csv(args.cycles)
        cyc = cyc[cyc["field"] == args.field]
        cycle_ranges = [(int(r.start_day), int(r.end_day), f"cycle_{int(r.cycle_id)}")
                        for r in cyc.itertuples()] or cycle_ranges
    for a, b_, name in cycle_ranges:
        m = (acq >= a) & (acq <= b_)
        if m.sum() < 6:
            continue
        loc = acq[m] - acq[m].min()
        try:
            fit = fit_full_cycle(loc, b_obs[m], s_prior=np.zeros(loc.max() + 1))
        except SystemExit as e:
            print(f"[skip] {name}: {e}")
            continue
        fit.update({"cycle": name, "start_day": int(a), "end_day": int(b_), "sensor": args.sensor.upper()})
        results.append(fit)
        print(f"[fit] {name}: kappa={fit['kappa']:.4f} alpha={fit['alpha']:.3f} product={fit['kappa_alpha_product']:.4f}")
    out = Path(args.out) if args.out else Path(f"scratch/results/local_run/pissm_full/field_{args.field}_{args.sensor.upper()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"field": args.field, "claim_level": "[design-only] Stage-0 full integrator — not production",
                               "warning": "Stage 0 uses s_prior=0 or proxy only; stress interpretation requires Stage-1",
                               "results": results}, indent=2), encoding="utf-8")
    print(f"[json] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
