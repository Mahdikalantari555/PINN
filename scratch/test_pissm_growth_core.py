"""Unit tests for scratch/pissm_growth_core.py (M0 mechanistic reference).

Claim boundary: these tests prove equation-level behaviour only. They do NOT
validate anything on real data and do not pass any gate (Research/23).
"""

import numpy as np
import pytest

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from pissm_growth_core import (  # noqa: E402
    apar, accumulated_gdd, biomass_increment, biomass_step,
    bootstrap_t_interval, beer_lambert_fapar, ensemble_alert, gdd,
    harvest_first_decision, par_from_rs, partial_pool,
    potential_biomass_increment, senescence_rate, temperature_response,
    vpd_from_t_rh, vpd_status_limitation, water_limitation,
    water_limitation_interval, saturation_vapour_pressure_kpa,
)


def test_par_from_rs():
    out = par_from_rs(20.0)
    assert np.isclose(out, 9.6)
    with pytest.raises(ValueError):
        par_from_rs(-1.0)


def test_gdd_lower_clip():
    assert gdd(0.0, 2.0) == 0.0
    # tmean = 19 -> (19-9) = 10
    assert gdd(18.0, 20.0) == pytest.approx(10.0)


def test_temperature_response_shape():
    t = np.array([0.0, 9.0, 20.0, 32.0, 38.5, 45.0, 50.0])
    f = temperature_response(t)
    assert f[0] == 0.0 and f[1] == 0.0
    assert 0.0 < f[2] < 1.0
    assert f[3] == pytest.approx(1.0)
    assert f[4] == pytest.approx(0.5)
    assert f[5] == 0.0 and f[6] == 0.0
    # monotone up then down
    assert np.all(np.diff(f[:4]) >= 0) and np.all(np.diff(f[3:]) <= 0)


def test_beer_lambert_fapar_bounds_and_values():
    lai = np.array([0.0, 1.0, 5.0])
    f = beer_lambert_fapar(lai)
    assert np.isclose(f[0], 0.0)
    assert np.isclose(f[1], 1.0 - np.exp(-0.38))
    assert np.isclose(f[2], 1.0 - np.exp(-1.9))
    assert np.all((f >= 0.0) & (f <= 1.0))
    with pytest.raises(ValueError):
        beer_lambert_fapar([-0.1])


def test_apar():
    a = apar(np.array([10.0]), np.array([2.0]))
    assert np.isclose(a[0], 10.0 * (1.0 - np.exp(-0.76)))


def test_water_limitation_clips_and_interval():
    assert water_limitation(-0.2) == 0.0
    assert water_limitation(0.4) == pytest.approx(0.4)
    assert water_limitation(1.7) == 1.0
    lo, hi = water_limitation_interval(-1.0, 2.0)
    assert lo == 0.0 and hi == 1.0
    with pytest.raises(ValueError):
        water_limitation_interval(0.8, 0.2)


def test_vpd_from_t_rh_zero_at_saturation_and_positive_below():
    es100 = vpd_from_t_rh([30.0], [100.0])
    assert es100[0] == pytest.approx(0.0, abs=1e-9)
    vpd50 = vpd_from_t_rh([30.0], [50.0])
    assert vpd50[0] > 0.0
    assert vpd50[0] == pytest.approx(0.5 * saturation_vapour_pressure_kpa(30.0), rel=1e-6)
    with pytest.raises(ValueError):
        vpd_from_t_rh([30.0], [101.0])


def test_vpd_status_limitation():
    assert vpd_status_limitation(0.0) == pytest.approx(1.0)
    assert vpd_status_limitation(4.0) == pytest.approx(0.0)
    assert vpd_status_limitation(8.0) == 0.0
    assert 0.0 < vpd_status_limitation(2.0) < 1.0


def test_potential_biomass_increment():
    r = potential_biomass_increment(np.array([20.0, 10.0]), rue_g_mj=1.8)
    assert np.allclose(r, [36.0, 18.0])


def test_biomass_increment_multiplicative_and_bounds():
    d = biomass_increment(np.array([10.0]), 1.8, f_t=0.5, f_w=0.5, f_vpd=1.0, s=0.5)
    assert np.isclose(d[0], 1.8 * 10.0 * 0.5 * 0.5 * 1.0 * 0.5)
    with pytest.raises(ValueError):
        biomass_increment(np.array([10.0]), 1.8, f_t=1.2)
    with pytest.raises(ValueError):
        biomass_increment(np.array([10.0]), 1.8, f_t=0.5, s=2.0)


def test_biomass_step_and_negative_guard():
    b = biomass_step(np.array([100.0]), np.array([10.0]), losses=np.array([0.0]))
    assert np.isclose(b[0], 110.0)
    with pytest.raises(ValueError):
        biomass_step(np.array([100.0]), np.array([0.0]), losses=np.array([150.0]))


def test_senescence_rate_sigmoid_halfmax_and_monotone():
    agdd = np.array([0.0, 1000.0, 2000.0, 3000.0, 4000.0])
    r = senescence_rate(agdd, agdd50=2000.0, slope=200.0, max_rate=0.13)
    assert r[0] < 0.01
    assert r[2] == pytest.approx(0.5 * 0.13)
    assert np.all(np.diff(r) > 0)
    assert r[-1] < 0.13
    with pytest.raises(ValueError):
        senescence_rate([1000.0], 2000.0, slope=0.0, max_rate=0.1)


def test_partial_pool_shrinkage_limits():
    # noisy observation with n=1, vague data -> shrinks toward prior
    pooled = partial_pool(np.array([1.35]), prior_mean=1.0, prior_sd=0.35,
                          obs_sd=0.5, n_obs=1)
    assert 1.0 < pooled[0] < 1.35
    # near-certain observation -> stays near observation
    pooled_near_obs = partial_pool(np.array([1.35]), prior_mean=1.0, prior_sd=1.0,
                                   obs_sd=0.01, n_obs=1)
    assert pooled_near_obs[0] == pytest.approx(1.35, abs=1e-2)
    # near-certain prior -> prior
    pooled_prior = partial_pool(np.array([1.35]), prior_mean=1.0, prior_sd=1e-3,
                                obs_sd=0.5, n_obs=1)
    assert pooled_prior[0] == pytest.approx(1.0, abs=1e-2)


def test_bootstrap_t_interval_deterministic_and_contains_mean():
    rng_data = np.random.default_rng(42)
    x = rng_data.normal(loc=0.5, scale=0.1, size=30)
    stat = lambda a: float(np.mean(a))
    lo, hi = bootstrap_t_interval(x, stat, n_boot=400, alpha=0.05,
                                  rng=np.random.default_rng(7))
    assert lo < np.mean(x) < hi
    assert np.isfinite(lo) and np.isfinite(hi)
    # reproducible
    lo2, hi2 = bootstrap_t_interval(x, stat, n_boot=400, alpha=0.05,
                                    rng=np.random.default_rng(7))
    assert (lo, hi) == (lo2, hi2)
    with pytest.raises(ValueError):
        bootstrap_t_interval(x[:2], stat)


def test_harvest_first_decision_management_veto_wins():
    p = np.array([0.9, 0.1, 0.1])
    s = np.array([5.0, 5.0, 0.1])
    out = harvest_first_decision(p, s, harvest_threshold=0.5, stress_threshold=2.0)
    assert out[0] == "management_event"  # harvest evidence beats stress score
    assert out[1] == "stress_evidence"
    assert out[2] == "clear"
    with pytest.raises(ValueError):
        harvest_first_decision(p, s[:2])


def test_ensemble_alert_majority_and_fraction():
    draws = np.array([[0.9, 0.1, 0.8], [0.8, 0.2, 0.7], [0.1, 0.15, 0.6]])
    flag, frac = ensemble_alert(draws, threshold=0.5, min_fraction=0.6)
    assert flag.tolist() == [True, False, True]
    assert np.isclose(frac[0], 2 / 3)
    with pytest.raises(ValueError):
        ensemble_alert(draws, threshold=0.5, min_fraction=0.0)


def test_accumulated_gdd_cumsum():
    out = accumulated_gdd(np.array([10.0, 20.0]), np.array([20.0, 30.0]))
    assert np.isclose(out[0], 6.0)   # tmean 15 - 9
    assert np.isclose(out[1], 6.0 + 16.0)  # day 2: tmean 25 - 9 = 16
