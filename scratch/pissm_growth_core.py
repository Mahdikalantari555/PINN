"""
Physics-Informed Sugarcane Growth — mechanistic core (M0 reference, NumPy).

Companion to `Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md`
(§8 Module 2: Mechanistic Growth Engine; §10 Module 4: learnable limitation;
§11 loss; §12 outputs) and to the 2026-12-08 owner pivot of the thesis core
(growth-state / growth-dynamics modeling; downstream tasks are Layer 3 only).

Claim boundary: `[design-only]` / unvalidated. Every constant in this file is a
*literature-initialised, non-calibrated* placeholder unless explicitly marked
otherwise. This module exists so the equations are executable, unit-tested and
CPU-light — it authorises nothing, changes no gate, and is NOT a replacement for
the owner workstation's `geo` environment nor for a new pre-registration. No
gate may be evaluated against this code yet (Research/23: PISSM-Full not
admitted; fallback A2 applies; G3 forbidden).

Relation to the improvement list recorded in
`Research/23_G2_Owner_Decision_2026-12-08.md` §4 (items 3 and 4):

- `senescence_rate`  — improvement (3a): half-max AGDD + slope reparameterisation
                       breaking the gamma_sen | phi_sen ridge from D2.
- `partial_pool`     — improvement (3a'): cycle/field-level hierarchical shrinkage
                       for the vigor factor alpha.
- `bootstrap_t_interval` — improvement (3c): bootstrap-t CIs for the synthetic
                       recovery cell (non-gated; the gated band stays unchanged).
- `harvest_first_decision` — improvement (3d): harvest/reset-first two-stage gate
                       for the stress detector.
- `ensemble_alert`   — improvement (3e): K-posterior-draw ensemble smoothing.
- `water_limitation_interval` — improvement (3b): uncertainty carried explicitly
                       through the Ta/Tp clip (no fake precision).

Everything here is vectorised NumPy, Python 3.11, deterministic, no I/O.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Literature-initialised reference constants (NOT calibrated on this estate;
# flagged in Research/25 §8.4-8.7; °C thresholds consistent with Keating 1999)
# ---------------------------------------------------------------------------
KEATING_BASE_TEMP_C = 9.0
KEATING_OPT_TEMP_C = 32.0
KEATING_MAX_TEMP_C = 45.0
FIPAR_EXTINCTION_K = 0.38
RUE_PLANT = 1.80     # g DM MJ-1 PAR
RUE_RATOON = 1.65
PAR_FRACTION = 0.48  # PAR ≈ 0.48 · Rs (assumption; must be documented)
TUE_BASE_G_PER_KG = 8.0   # at VPD = 1 kPa (Tanner & Sinclair), VPD-linear decline


def _asarray(x, name):
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def par_from_rs(rs, par_fraction: float = PAR_FRACTION):
    """PAR (MJ m-2 d-1) from global solar radiation Rs."""
    if not (0.0 < par_fraction <= 1.0):
        raise ValueError("par_fraction must be in (0, 1]")
    rs = _asarray(rs, "rs")
    if np.any(rs < 0):
        raise ValueError("rs must be non-negative")
    return par_fraction * rs


def gdd(tmin, tmax, tbase: float = KEATING_BASE_TEMP_C, tcap_delta: float = 36.0):
    """Daily growing degree days, lower-clipped at 0 (Keating base 9C)."""
    tmin = _asarray(tmin, "tmin")
    tmax = _asarray(tmax, "tmax")
    if np.any(tmax < tmin):
        raise ValueError("tmax must be >= tmin")
    tmean = 0.5 * (tmin + tmax)
    return np.clip(tmean - tbase, 0.0, tcap_delta)


def saturation_vapour_pressure_kpa(t_c):
    """Tetens (FAO-56) saturation vapour pressure [kPa]."""
    t_c = _asarray(t_c, "t_c")
    if np.any(np.abs(t_c) > 80.0):
        raise ValueError("t_c outside plausible range")
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def vpd_from_t_rh(t_c, rh_pct):
    """Vapor pressure deficit [kPa] from temperature and relative humidity."""
    t_c = _asarray(t_c, "t_c")
    rh = _asarray(rh_pct, "rh_pct")
    if np.any((rh < 0) | (rh > 100)):
        raise ValueError("rh_pct must be within [0, 100]")
    es = saturation_vapour_pressure_kpa(t_c)
    ea = es * rh / 100.0
    return es - ea


def vpd_status_limitation(vpd_kpa, vpd_crit_kpa: float = 4.0):
    """Linear VPD limitation factor in [0,1]; 1 at VPD=0.

    `vpd_crit_kpa` is a placeholder (no Khuzestan calibration exists). It is
    exposed as a parameter and must never be silently changed.
    """
    if vpd_crit_kpa <= 0:
        raise ValueError("vpd_crit_kpa must be positive")
    vpd = _asarray(vpd_kpa, "vpd_kpa")
    if np.any(vpd < 0):
        raise ValueError("vpd must be non-negative")
    return np.clip(1.0 - vpd / vpd_crit_kpa, 0.0, 1.0)


def beer_lambert_fapar(lai, k: float = FIPAR_EXTINCTION_K):
    """FAPAR = 1 - exp(-k * LAI). (Spec §8.2; Keating/Muchow k = 0.38.)"""
    if k <= 0:
        raise ValueError("k must be positive")
    lai = _asarray(lai, "lai")
    if np.any(lai < 0):
        raise ValueError("lai must be non-negative")
    return 1.0 - np.exp(-k * lai)


def apar(par, lai, k: float = FIPAR_EXTINCTION_K):
    """APAR = PAR * (1 - exp(-k LAI))  [MJ m-2 d-1]. (Spec §8.3.)"""
    par = _asarray(par, "par")
    if np.any(par < 0):
        raise ValueError("par must be non-negative")
    return par * beer_lambert_fapar(lai, k)


def temperature_response(tmean, tbase: float = KEATING_BASE_TEMP_C,
                         topt: float = KEATING_OPT_TEMP_C,
                         tmax: float = KEATING_MAX_TEMP_C):
    """Piecewise-linear f_T in [0,1]: 0 at/below tbase, 1 at topt, 0 at/above tmax.

    Monotone up to Topt then down; endpoints continuous. Literature-initialised
    (Keating 1999 base/opt/max), NOT calibrated on this estate.
    """
    if not (tbase < topt < tmax):
        raise ValueError("require tbase < topt < tmax")
    t = _asarray(tmean, "tmean")
    f = np.zeros_like(t)
    rising = (t > tbase) & (t < topt)
    falling = (t >= topt) & (t < tmax)
    f[rising] = (t[rising] - tbase) / (topt - tbase)
    f[falling] = (tmax - t[falling]) / (tmax - topt)
    f[t == topt] = 1.0
    return f


def _check_factor(x, name):
    arr = _asarray(x, name)
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} must be within [0,1]")
    return arr


def water_limitation(ta_over_tp):
    """f_W = clip(Ta/Tp, 0, 1). (Spec §8.7)

    Ta/Tp is NOT measured on this estate; callers must pass model-derived or
    scenario-derived ratios and carry the uncertainty explicitly, e.g. via
    `water_limitation_interval`.
    """
    ratio = _asarray(ta_over_tp, "ta_over_tp")
    return np.clip(ratio, 0.0, 1.0)


def water_limitation_interval(ratio_lo, ratio_hi):
    """Interval arithmetic through the Ta/Tp clip (both inputs clamped first)."""
    lo = _asarray(ratio_lo, "ratio_lo")
    hi = _asarray(ratio_hi, "ratio_hi")
    if np.any(hi < lo):
        raise ValueError("ratio_hi must be >= ratio_lo")
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def potential_biomass_increment(apar_mj, rue_g_mj: float = RUE_PLANT):
    """dB_pot = RUE * APAR  [g DM m-2 d-1]. (Spec §8.4.)"""
    if rue_g_mj <= 0:
        raise ValueError("rue must be positive")
    a = _asarray(apar_mj, "apar_mj")
    if np.any(a < 0):
        raise ValueError("apar must be non-negative")
    return rue_g_mj * a


def biomass_increment(apar_mj, rue_g_mj, f_t, f_w=1.0, f_vpd=1.0, s=1.0):
    """dB_pred = RUE * APAR * f_T * f_W * f_VPD * s  [g DM m-2 d-1]. (Spec §8.5, §10.2.)"""
    base = potential_biomass_increment(apar_mj, rue_g_mj)
    f_t = _check_factor(f_t, "f_t")
    f_w = _check_factor(f_w, "f_w")
    f_vpd = _check_factor(f_vpd, "f_vpd")
    s = _check_factor(s, "s")
    return base * f_t * f_w * f_vpd * s


def biomass_step(b_prev, delta_b, losses=0.0, atol: float = 1e-9):
    """B_{t+1} = B_t + dB - L. Raises on negative biomass (physical violation)."""
    b_prev = _asarray(b_prev, "b_prev")
    delta_b = _asarray(delta_b, "delta_b")
    losses = _asarray(losses, "losses")
    if np.any(b_prev < -atol):
        raise ValueError("b_prev must be non-negative")
    if np.any(losses < -atol):
        raise ValueError("losses must be non-negative")
    b_next = b_prev + delta_b - losses
    if np.any(b_next < -atol):
        raise ValueError("biomass would go negative: increase cap on losses or check loss timing (harvest must be modelled as reset, not ordinary physiology)")
    return b_next


# ---------------------------------------------------------------------------
# Improvement (3a): half-max AGDD + slope senescence rate (D2 ridge break)
# ---------------------------------------------------------------------------

def senescence_rate(agdd, agdd50, slope, max_rate):
    """Sigmoid senescence rate in [0, max_rate): sigma((agdd - agdd50)/slope) * max_rate.

    Identifiable reparameterisation (half-max AGDD + slope) replacing the
    coupled (gamma_sen, phi_sen) pair that produced max|rho| = 0.930 in the
    2026-12-08 D2 gate.
    """
    if slope <= 0:
        raise ValueError("slope must be positive")
    if max_rate <= 0:
        raise ValueError("max_rate must be positive")
    a = _asarray(agdd, "agdd")
    z = np.clip((a - float(agdd50)) / float(slope), -60.0, 60.0)
    return max_rate / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Improvement (3a'): hierarchical partial pooling (cycle/field vigor shrinkage)
# ---------------------------------------------------------------------------

def partial_pool(theta_obs, prior_mean, prior_sd, obs_sd, n_obs):
    """Precision-weighted shrinkage of cycle/field-level estimates.

    post = (prior_mean/prior_sd^2 + n*theta_obs/obs_sd^2)
             / (1/prior_sd^2 + n/obs_sd^2)
    """
    if prior_sd <= 0 or obs_sd <= 0 or n_obs < 1:
        raise ValueError("prior_sd/obs_sd must be positive and n_obs >= 1")
    th = _asarray(theta_obs, "theta_obs")
    prec_prior = 1.0 / prior_sd**2
    prec_obs = n_obs / obs_sd**2
    return (prior_mean * prec_prior + th * prec_obs) / (prec_prior + prec_obs)


# ---------------------------------------------------------------------------
# Improvement (3c): bootstrap-t confidence interval (non-gated diagnostic)
# ---------------------------------------------------------------------------

def _jackknife_se(stat_fn, x):
    """Leave-one-out jackknife SE of stat_fn(x)."""
    n = len(x)
    if n < 3:
        raise ValueError("jackknife needs n >= 3")
    theta = stat_fn(x)
    jacks = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        jacks[i] = stat_fn(x[mask])
    se = np.sqrt((n - 1) / n * np.sum((jacks - jacks.mean()) ** 2))
    if not np.isfinite(se) or se <= 0.0:
        return theta, 0.0
    return theta, float(se)


def bootstrap_t_interval(data, stat_fn, n_boot: int = 1000, alpha: float = 0.05,
                         rng: np.random.Generator | None = None):
    """Studentized bootstrap-t (BCa-free) CI for stat_fn(data).

    Deterministic under a seeded Generator. Non-gated diagnostic only:
    the D3 band of `Research/15_` stays frozen and is not re-evaluated here.
    """
    if not (0.0 < alpha < 0.5):
        raise ValueError("alpha must be in (0, 0.5)")
    x = _asarray(data, "data")
    n = len(x)
    if n < 3:
        raise ValueError("need n >= 3")
    if rng is None:
        rng = np.random.default_rng(0)
    theta_hat, se_hat = _jackknife_se(stat_fn, x)
    if se_hat == 0.0:
        raise ValueError("jackknife SE is zero; cannot studentise")
    tstats = []
    for _ in range(n_boot):
        xb = x[rng.integers(0, n, n)]
        tb, seb = _jackknife_se(stat_fn, xb)
        if seb > 0.0 and np.isfinite(tb):
            tstats.append((tb - theta_hat) / seb)
    if len(tstats) < max(50, int(0.8 * n_boot)):
        raise ValueError("too few valid bootstrap replicates")
    t = np.sort(np.asarray(tstats))
    lower_q = t[int(np.floor(alpha / 2.0 * t.size))]
    upper_q = t[int(np.ceil((1.0 - alpha / 2.0) * t.size)) - 1]
    return float(theta_hat - upper_q * se_hat), float(theta_hat - lower_q * se_hat)


# ---------------------------------------------------------------------------
# Improvement (3d): harvest-first two-stage decision (D5 specificity repair)
# ---------------------------------------------------------------------------

OUT_MANAGEMENT = "management_event"
OUT_STRESS = "stress_evidence"
OUT_CLEAR = "clear"


def harvest_first_decision(p_harvest, stress_score, harvest_threshold=0.5,
                           stress_threshold=1.0):
    """Two-stage decision: management evidence vetoes the stress alert first.

    Pure decision logic (no model, no thresholds tuned):
      p_harvest >= harvest_threshold          -> OUT_MANAGEMENT
      else stress_score >= stress_threshold   -> OUT_STRESS
      else                                    -> OUT_CLEAR
    Thresholds must be pre-registered before any evaluation; defaults are
    placeholders and MUST NOT be tuned on evaluation data.
    """
    p = _asarray(p_harvest, "p_harvest")
    s = _asarray(stress_score, "stress_score")
    if p.shape != s.shape:
        raise ValueError("p_harvest and stress_score must have the same shape")
    out = np.full(p.shape, OUT_CLEAR, dtype=object)
    out[s >= stress_threshold] = OUT_STRESS
    out[p >= harvest_threshold] = OUT_MANAGEMENT  # management veto is stage 1
    return out


# ---------------------------------------------------------------------------
# Improvement (3e): K-posterior-draw ensemble smoothing for alert decisions
# ---------------------------------------------------------------------------

def ensemble_alert(draw_matrix, threshold, min_fraction: float = 0.5):
    """Date-wise alert when an ensemble of posterior draws agrees.

    Parameters
    ----------
    draw_matrix : (n_draws, n_dates) array of per-draw scores
    threshold   : alert cut on each draw's score
    min_fraction: minimum fraction of draws above `threshold` required
                  to raise an ensemble alert (default majority vote)
    """
    if not (0.0 < min_fraction <= 1.0):
        raise ValueError("min_fraction must be in (0, 1]")
    d = np.asarray(draw_matrix, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError("draw_matrix must be 2-D (draws x dates)")
    frac = (d > threshold).mean(axis=0)
    return frac >= min_fraction, frac


# ---------------------------------------------------------------------------
# GDD-based senescence bookkeeping helper (optional Layer-1 covariate)
# ---------------------------------------------------------------------------

def accumulated_gdd(tmin, tmax, tbase: float = KEATING_BASE_TEMP_C):
    """Cumulative AGDD series (lower-clipped at 0)."""
    return np.cumsum(gdd(tmin, tmax, tbase))


# ---------------------------------------------------------------------------
# Phenology-phase gate + NDVI-collapse harvest reset (proposed constraint)
# ---------------------------------------------------------------------------

def phenology_phase_mask(agdd, ndvi, agdd_emerg=None, agdd_maturity=None,
                        ndvi_drop: float = 0.25, window: int = 3):
    """Return (phase_mask, harvest_events) for a cycle.

    phase_mask[i] is True only when AGDD is within [agdd_emerg, agdd_maturity].
    harvest_events[i] is True when NDVI collapses by >= ndvi_drop within
    `window` steps (harvest/reset trigger).
    If bounds are None they are estimated from NDVI (emergence = first AGDD
    where ndvi>=0.3, maturity = AGDD at NDVI peak).
    """
    a = _asarray(agdd, "agdd")
    n = _asarray(ndvi, "ndvi")
    if a.shape != n.shape:
        raise ValueError("agdd and ndvi must have the same shape")
    if a.ndim != 1:
        raise ValueError("inputs must be 1-D series")
    if not (0.0 < ndvi_drop < 1.0):
        raise ValueError("ndvi_drop must be in (0,1)")
    if window < 1:
        raise ValueError("window must be >= 1")
    if agdd_emerg is None:
        emerg_idx = np.where(n >= 0.3)[0]
        agdd_emerg = float(a[emerg_idx[0]]) if emerg_idx.size else float(a[0])
    if agdd_maturity is None:
        agdd_maturity = float(a[int(np.argmax(n))])
    if agdd_maturity < agdd_emerg:
        raise ValueError("agdd_maturity must be >= agdd_emerg")
    phase = (a >= agdd_emerg) & (a <= agdd_maturity)
    # harvest collapse: ndvi drop >= ndvi_drop within window
    events = np.zeros(a.shape, dtype=bool)
    for i in range(window, len(a)):
        if (n[i - window] - n[i]) >= ndvi_drop:
            events[i] = True
    return phase, events


def gated_biomass_step(b_prev, delta_b, phase_mask, harvest_events=None,
                       losses=0.0, atol: float = 1e-9):
    """Apply phase mask to biomass_step: zero growth outside phase; reset on harvest."""
    b_prev = _asarray(b_prev, "b_prev")
    delta_b = _asarray(delta_b, "delta_b")
    pm = np.asarray(phase_mask, dtype=bool)
    if pm.shape != b_prev.shape or pm.shape != delta_b.shape:
        raise ValueError("phase_mask must match b_prev/delta_b shape")
    d = np.where(pm, delta_b, 0.0)
    b = biomass_step(b_prev, d, losses=losses, atol=atol)
    if harvest_events is not None:
        he = np.asarray(harvest_events, dtype=bool)
        if he.shape != b.shape:
            raise ValueError("harvest_events must match shape")
        b = np.where(he, 0.0, b)
    return b
