"""Fast tests for cycle_reset.py and pissm_full.py (synthetic only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cycle_reset as cr  # noqa: E402
import pissm_full as pf  # noqa: E402


def _sawtooth(n=720, period=180, low=0.12, high=0.78):
    y = np.empty(n)
    for i in range(n):
        ph = i % period
        frac = ph / period
        if frac < 0.75:
            y[i] = low + (high - low) * (frac / 0.75)
        elif frac < 0.85:
            y[i] = high - (high - low) * ((frac - 0.75) / 0.10)
        else:
            y[i] = low
    return y


def test_segment_cycles_recovers_sawtooth():
    n = 720
    times = pd.date_range("2020-01-01", periods=n, freq="D")
    y = _sawtooth(n)
    # subsample like satellite acquisitions (every 7 d + noise)
    rng = np.random.default_rng(0)
    idx = np.arange(0, n, 7)
    cycles = cr.segment_cycles(times[idx], y[idx] + rng.normal(0, 0.01, len(idx)),
                               abs_drop=0.10, z_drop=1.5, min_cycle_days=45, smooth_window=15)
    # 720 days / 180d period -> 4 cycles expected (allow 3..5)
    assert 3 <= len(cycles) <= 5
    assert all(c["n_days"] >= 45 for c in cycles)
    assert any(c["method"] == "reset_detect" for c in cycles)


def test_ndti_sign():
    ndti = cr.ndti(np.array([0.30, 0.05]), np.array([0.05, 0.30]))
    assert ndti[0] > 0 > ndti[1]


def test_integrate_growth_without_stress():
    B = pf.integrate_B(120, 0.02, 1.0, s_prior=np.zeros(120), b0=0.05)
    assert B[0] == pytest.approx(0.05)
    assert B[-1] > B[30] > B[0]
    assert np.all(np.diff(B[:80]) >= -1e-9)  # mostly monotone early


def test_stress_slows_growth():
    B_no = pf.integrate_B(150, 0.02, 1.0, np.zeros(150))
    sp = np.zeros(150)
    sp[60:120] = 0.6
    B_s = pf.integrate_B(150, 0.02, 1.0, sp)
    assert B_s[120] < B_no[120]


def test_fit_full_cycle_recovers_product():
    n = 220
    kappa_star, alpha_star = 0.02, 1.0
    B = pf.integrate_B(n, kappa_star, alpha_star, np.zeros(n), b0=0.05)
    acq = np.arange(0, n, 14)          # 16 observations, realistic sparsity
    fit = pf.fit_full_cycle(acq, B[acq], s_prior=np.zeros(n), sigma_b=0.033)
    assert fit["success"] or fit["sse_sigma2"] < 50
    assert abs(fit["kappa_alpha_product"] - kappa_star * alpha_star) <= 0.010


def test_future_perturbation_invariance():
    n = 120
    B = pf.integrate_B(n, 0.02, 1.0, np.zeros(n), b0=0.05)
    acq = np.arange(0, n, 10)
    b_obs = B[acq] + 0.005
    k = 7  # prefix must have >=6 usable observations
    r1 = pf.causal_residual_at(acq, b_obs, k, s_prior=np.zeros(n))
    b_pert = b_obs.copy()
    b_pert[k + 1:] += 5.0
    r2 = pf.causal_residual_at(acq, b_pert, k, s_prior=np.zeros(n))
    assert abs(r1 - r2) <= 1e-6


def test_estimate_s_prior_proxy_high_during_stress():
    n = 100
    b = np.linspace(0.05, 0.6, n)
    s = np.zeros(n)
    s[60:] = 0.8
    ndmi = 0.5 * b - 0.3 * s  # low during stress
    proxy = pf.estimate_s_prior_from_obs(b, ndmi=ndmi)
    assert proxy[70:].mean() > proxy[:30].mean()
