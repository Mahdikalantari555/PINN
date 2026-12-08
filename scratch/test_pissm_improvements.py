"""Tests for the 2026-12-07 PISSM improvements: FAO-56 forcing, student-t IRLS fit,
alpha ridge prior, stress-weighted anomaly, SWIR-rise reset confirmation.

All tests are synthetic; none of this asserts gate outcomes.
"""
import numpy as np
import pytest

import water_balance as wb
import pissm_full as pf
import cycle_reset as cr


# ---------- FAO-56 water balance ----------

def test_rainfree_depletion_grows_and_stress_rises():
    et0 = np.full(60, 5.0)
    p = np.zeros(60)
    out = wb.fao56_water_balance(et0, p, progress=np.linspace(0.0, 1.0, 60))
    assert out["s_prior"][0] <= out["s_prior"][-1]
    assert np.all(out["s_prior"] >= 0.0) and np.all(out["s_prior"] <= 1.0)
    assert out["Dr_mm"][0] < out["Dr_mm"][-1]  # root zone keeps depleting


def test_big_rain_replenishes_and_drops_stress():
    n = 100
    et0 = np.full(n, 6.0)
    progress = np.linspace(0.0, 1.0, n)
    p = np.zeros(n)
    dry = wb.fao56_water_balance(et0, p, progress=progress)
    assert dry["s_prior"][50] > 0.0  # root zone is depleted well before day 50
    p2 = p.copy()
    p2[50] = 60.0
    wet = wb.fao56_water_balance(et0, p2, progress=progress)
    assert wet["Dr_mm"][51] < dry["Dr_mm"][51]
    assert wet["s_prior"][51] < dry["s_prior"][51]


def test_irrigation_reduces_stress_and_flags_known():
    et0 = np.full(40, 5.0)
    p = np.zeros(40)
    dry = wb.fao56_water_balance(et0, p, progress=np.linspace(0.0, 1.0, 40))
    irr = np.zeros(40)
    irr[::5] = 25.0
    wet = wb.fao56_water_balance(et0, p, irrigation=irr, progress=np.linspace(0.0, 1.0, 40))
    assert wet["irrigation_known"] is True
    assert dry["irrigation_known"] is False
    assert np.mean(wet["s_prior"]) < np.mean(dry["s_prior"])


def test_effective_precip_usda():
    assert wb.effective_precip(np.array([0.0, 100.0, 200.0]))[0] == pytest.approx(0.0)
    assert wb.effective_precip(np.array([100.0]))[0] == pytest.approx(100 * (125 - 20) / 125)
    assert wb.effective_precip(np.array([200.0]))[0] == pytest.approx(125 + 20.0)


def test_kc_curve_sugarcane_indicative():
    assert wb.kc_sugarcane(0.0) == pytest.approx(0.5)
    assert wb.kc_sugarcane(0.5) == pytest.approx(1.15)
    assert wb.kc_sugarcane(1.0) == pytest.approx(0.75)


def test_water_balance_input_validation():
    with pytest.raises(ValueError):
        wb.fao56_water_balance(np.array([5.0, np.nan]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        wb.fao56_water_balance(np.array([-1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        wb.fao56_water_balance(np.array([5.0]), np.array([0.0, 1.0]))


# ---------- student-t IRLS fit ----------

def _synth(seed=0, n=340, k=0.020, a=1.0, g=0.004, p=280.0):
    rng = np.random.default_rng(seed)
    B = pf.integrate_B(n, k, a, np.zeros(n), b0=0.05, gamma_sen=g, phi_sen=p)
    acq = np.arange(0, n, 19)
    b_obs = np.clip(B[acq] + rng.normal(0, 0.012, len(acq)), 0.011, 0.989)
    return acq, b_obs, n


def test_student_t_fit_runs_and_downweights_outlier():
    acq, b_obs, n = _synth(seed=3)
    b_obs[5] = 0.011  # gross outlier
    fit = pf.fit_full_cycle(acq, b_obs, s_prior=np.zeros(n),
                            likelihood="student-t", nu=5.0, alpha_prior_sd=0.15)
    assert fit["success"]
    assert fit["effective_n"] < len(acq)
    assert fit["likelihood"] == "student-t"
    assert np.isfinite(fit["kappa_alpha_product_se_approx"])


def test_student_t_coverage_not_worse_than_normal_on_cadence_matched_trials():
    k_true, a_true = 0.020, 1.00
    rng = np.random.default_rng(11)
    cov = {"normal": [], "student-t": []}
    for _ in range(12):
        n = 340
        B = pf.integrate_B(n, k_true, a_true, np.zeros(n), b0=0.05, gamma_sen=0.004, phi_sen=280.0)
        gaps = rng.choice([5, 7, 14, 35], size=20, p=[0.2, 0.5, 0.2, 0.1])
        acq = np.cumsum(np.concatenate([[0], gaps]))
        acq = acq[acq < n]
        if len(acq) < 8:
            acq = np.arange(0, n, 19)
        b_obs = np.clip(B[acq] + rng.normal(0, 0.012, len(acq)), 0.011, 0.989)
        for like in ("normal", "student-t"):
            fit = pf.fit_full_cycle(acq, b_obs, s_prior=np.zeros(n), likelihood=like,
                                    alpha_prior_sd=0.15 if like == "student-t" else None)
            se = fit.get("kappa_alpha_product_se_approx")
            est = fit["kappa_alpha_product"]
            cov[like].append(bool(se) and np.isfinite(se) and
                             abs(est - k_true * a_true) <= 1.96 * se)
    assert np.mean(cov["student-t"]) >= np.mean(cov["normal"]) - 0.05


def test_alpha_prior_shrinks_toward_one_on_weak_data():
    acq, b_obs, n = _synth(seed=5)
    # very sparse: keep 7 points only
    idx = np.linspace(0, len(acq) - 1, 7).astype(int)
    fit = pf.fit_full_cycle(acq[idx], b_obs[idx], s_prior=np.zeros(n),
                            alpha_prior_sd=0.15)
    fit_free = pf.fit_full_cycle(acq[idx], b_obs[idx], s_prior=np.zeros(n))
    assert abs(fit["alpha"] - 1.0) <= abs(fit_free["alpha"] - 1.0) + 1e-9


def test_stress_weighted_anomaly():
    r = np.array([1.0, 1.0, 1.0])
    s = np.array([0.0, 0.5, 1.0])
    w = pf.stress_weighted_anomaly(r, s, gain=2.0)
    assert np.allclose(w, [1.0, 2.0, 3.0])
    assert pf.stress_weighted_anomaly(r, np.array([5.0, -1.0, 0.5]), gain=2.0)[1] == pytest.approx(1.0)


# ---------- SWIR-rise confirmation ----------

def test_swir_rise_ratio():
    swir = np.concatenate([np.full(20, 0.20), np.full(15, 0.30), np.full(5, 0.30)])
    rise = cr.swir_rise_ratio(swir, 21)
    assert rise == pytest.approx(0.5, rel=0.05)
    assert np.isnan(cr.swir_rise_ratio(np.array([0.2]), 0))


def test_swir_rise_ratio_flat_series():
    assert cr.swir_rise_ratio(np.full(40, 0.21), 20) == pytest.approx(0.0, abs=1e-9)
