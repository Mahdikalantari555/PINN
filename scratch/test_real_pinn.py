"""Tests for train_real_pinn.py — gradient-nonzero test (spec §3) + sanity checks.

Assertion A: ||grad_{theta_phys}(L_phys)||_2 > epsilon  (physics params receive nonzero gradient)
Assertion B: lambda>0 vs lambda=0 trajectory difference beyond tolerance
Leakage/collapse sanity check: predictions vary (not collapsed), no target leakage.
"""

import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import torch
import train_real_pinn  # noqa: E402
from train_real_pinn import (  # noqa: E402
    PhysResidualMLP, ObservationMap, load_pixel_subset, build_sequences,
    gradient_nonzero_test, smoke_run,
    LAMBDA_PHYS, MU_PRIOR, EPS_GRAD, TOL_TRAJ,
    RUE_PLANT, K_EXT, PAR_FR, TBASE, TOPT, TCEIL,
)


def test_model_output_bounds():
    model = PhysResidualMLP()
    x = torch.randn(4, 5)
    B = model(x)
    assert torch.all(B > 0.0) and torch.all(B < 1.0), "B must be in (0,1) via sigmoid"


def test_observation_map_bounds():
    om = ObservationMap()
    B = torch.tensor([0.0, 0.5, 1.0])
    y = om(B)
    assert torch.all(torch.isfinite(y))


def test_f_T_range():
    from train_real_pinn import f_T_from_tmean
    t = np.array([0.0, 9.0, 20.0, 32.0, 38.5, 45.0, 50.0])
    f = f_T_from_tmean(t)
    assert f[0] == 0.0 and f[1] == 0.0
    assert f[3] == pytest.approx(1.0)
    assert np.all((f >= 0.0) & (f <= 1.0))


def test_apar_non_negative():
    from train_real_pinn import apar_from_rad_ndvi
    rad = np.array([10.0, 20.0])
    ndvi = np.array([0.3, 0.8])
    a = apar_from_rad_ndvi(rad, ndvi)
    assert np.all(a >= 0.0)


def test_gradient_nonzero_assertion_A():
    """Assertion A: ||grad_theta_phys(L_phys)||_2 > epsilon."""
    subsets = load_pixel_subset(n_fields=1, n_pixels_per_field=1)
    seqs = build_sequences(subsets, L=15)
    assert len(seqs) > 0, "need at least one sequence"
    model = PhysResidualMLP()
    om = ObservationMap()
    gt = gradient_nonzero_test(model, om, seqs[0], device="cpu")
    assert gt["assertion_A"], (
        f"Assertion A FAILED: grad_norm={gt['grad_norm']:.2e} <= eps={gt['epsilon']}. "
        f"Physics weight may still be zero (train_residual.py:135 issue)."
    )
    assert gt["grad_norm"] > 0.0, "physics gradient must be strictly positive"


def test_gradient_nonzero_assertion_B():
    """Assertion B: lambda>0 vs lambda=0 trajectory difference beyond tolerance."""
    subsets = load_pixel_subset(n_fields=1, n_pixels_per_field=1)
    seqs = build_sequences(subsets, L=15)
    assert len(seqs) > 0
    model = PhysResidualMLP()
    om = ObservationMap()
    gt = gradient_nonzero_test(model, om, seqs[0], device="cpu")
    assert gt["assertion_B"], (
        f"Assertion B FAILED: traj_diff={gt['traj_diff']:.2e} <= tol={gt['tol']}. "
        f"lambda>0 produces no trajectory difference vs lambda=0."
    )


def test_no_prediction_collapse():
    """Leakage/collapse sanity check: model output must vary across inputs."""
    model = PhysResidualMLP()
    xs = [torch.tensor([[i/10.0, 0.5, 0.8, 0.0, 1.0]]) for i in range(10)]
    outs = [float(model(x).item()) for x in xs]
    assert max(outs) - min(outs) > 1e-3, "model output collapsed to constant"


def test_s_prior_is_nan_stage0():
    """Stage-0 s_prior must be NaN (absent), not 0 (MEMORY.md; stage1_tensor.py:135)."""
    import numpy as np
    z = np.load("/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/stage1_tensor/tensor.npz")
    s_prior = z["f184_s_prior"]
    assert np.all(np.isnan(s_prior)), "Stage-0 s_prior must be NaN (absent), not 0"


def test_smoke_runs_end_to_end():
    """Bounded smoke: forward+backward+optimizer step without crash."""
    gt = smoke_run(n_fields=1, n_pixels_per_field=2, L=15, n_steps=2, device="cpu")
    assert gt["assertion_A"] is not None
    assert gt["assertion_B"] is not None


def test_rue_is_fixed_prior():
    """RUE is a fixed literature prior, not a learned parameter."""
    assert RUE_PLANT == 1.80
    from train_real_pinn import RUE_RATOON
    assert RUE_RATOON == 1.65
    # RUE_PLANT/RUE_RATOON are module constants, not nn.Parameter


def test_no_metric_input():
    """No METRIC ET variables enter the model (binding rule).

    Checks that train_real_pinn.py does not load or use any METRIC ET columns
    (et_metric, metric_et, etc.). The word 'metrics' in docstrings is not a
    METRIC input; we only check for actual METRIC data variable names.
    """
    import inspect
    src = inspect.getsource(train_real_pinn)
    metric_data_vars = ["et_metric", "metric_et", "metric_et0", "et0_metric",
                        "METRIC_ET", "METRIC_ET0", "read_metric", "load_metric"]
    for var in metric_data_vars:
        assert var not in src, f"METRIC data variable '{var}' must not appear"


def test_eval_all_arrays_counts_fields_and_minmax(tmp_path):
    """Regression: n_fields must count distinct fields (not files, not 0)
    and pred_min/pred_max must be tracked finite values, not NaN.
    Fixture: 2 sensor files for 1 field (999), 1 pixel, 20 dates, L=5."""
    import pandas as pd
    from train_real_pinn import _eval_all_arrays

    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    for sensor in ("L30", "S30"):
        pd.DataFrame({
            "pixel_id": [1] * 20,
            "date": date_strs,
            "NDVI": np.linspace(0.2, 0.8, 20),
        }).to_csv(tmp_path / f"field_999_{sensor}.csv", index=False)
    tensor_path = tmp_path / "tensor.npz"
    np.savez(tensor_path,
             f999_daily_dates=np.array(date_strs),
             f999_agdd=np.linspace(0.0, 100.0, 20),
             f999_tmean=np.full(20, 25.0),
             f999_rad=np.full(20, 15.0))
    ev = _eval_all_arrays(PhysResidualMLP(), ObservationMap(),
                          tmp_path, tensor_path, L=5, device="cpu")
    assert ev["n_fields"] == 1, ev
    assert ev["n_files"] == 2, ev
    assert np.isfinite(ev["pred_min"]) and np.isfinite(ev["pred_max"]), ev
    assert ev["pred_min"] <= ev["pred_max"], ev
    assert np.isfinite(ev["MAE"]) and ev["n_sequences"] > 0, ev


def test_loss_has_physics_term_lambda_gt_zero():
    """Loss L = L_obs + lambda*L_phys + mu*L_prior with lambda > 0."""
    assert LAMBDA_PHYS > 0.0, "lambda must be > 0 for physics gradient to flow"
    assert MU_PRIOR >= 0.0
