"""Fast pytest checks for scratch/pissm_scratch.py (synthetic, design-only)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pissm_scratch import (  # noqa: E402
    KAPPA_TRUE,
    ac16_test,
    causal_anomaly_at,
    fit_kappa_alpha,
    simulate_field,
    spatial_coherence,
)


def test_synthetic_shapes_and_gaps():
    rng = np.random.default_rng(0)
    sim = simulate_field(rng, "control", alpha_true=1.0)
    assert sim["obs"].shape[1] == 4
    assert len(sim["acq"]) == len(sim["obs"])
    assert np.all(np.diff(sim["acq"]) >= 1)
    assert np.all((sim["B_true"] >= 0.01) & (sim["B_true"] <= 0.99))


def test_ac16_invariance():
    rng = np.random.default_rng(1)
    sim = simulate_field(rng, "gradual", alpha_true=1.0)
    kappa_est, alpha_est, _ = fit_kappa_alpha(sim["acq"], sim["obs"][:, 0])
    assert not np.isnan(kappa_est)
    diff = ac16_test(sim["acq"], sim["obs"], kappa_est, alpha_est, k=10)
    assert diff <= 1e-6, f"AC-16 violated: {diff}"


def test_kappa_recovery_synthetic():
    rng = np.random.default_rng(2)
    sim = simulate_field(rng, "control", alpha_true=1.0)
    kappa_est, alpha_est, _ = fit_kappa_alpha(sim["acq"], sim["obs"][:, 0])
    # loose scratch bound (synthetic only; frozen D3 target is 15% on real data)
    assert abs(kappa_est - KAPPA_TRUE) / KAPPA_TRUE < 0.35


def test_spatial_coherence_downweights_isolated():
    isolated = np.array([3.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    coherent = np.array([3.0, 3.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert spatial_coherence(isolated) < 0.5
    assert spatial_coherence(coherent) == 1.0


def test_causal_anomaly_uses_only_past():
    rng = np.random.default_rng(3)
    sim = simulate_field(rng, "shock", alpha_true=1.0)
    kappa_est, alpha_est, _ = fit_kappa_alpha(sim["acq"], sim["obs"][:, 0])
    z1 = causal_anomaly_at(sim["acq"], sim["obs"], 8, kappa_est, alpha_est)
    obs2 = sim["obs"].copy()
    obs2[9:] = 999.0
    z2 = causal_anomaly_at(sim["acq"], obs2, 8, kappa_est, alpha_est)
    assert abs(z1 - z2) <= 1e-12
