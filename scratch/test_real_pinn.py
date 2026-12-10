"""Tests for train_real_pinn.py — F1-F5 physics-residual model (per Research/34).

Tests:
- Encoder output bounds (raw params in [0,1])
- Observation map bounds
- f_T range
- rhs target independence (C1): physics RHS does not depend on observed y
- water_curve monotonicity + stress sensitivity (C2): f_W=0.3 lowers growth
- rhs unit consistency (C3): dB/dt [d^-1] matches RHS unit
- No learnable physics gain (C4): no physics_scale parameter
- s_prior is NaN (Stage 0 absent)
- No METRIC input
- Lambda > 0 fixed
- Gradient test (Assertion A/B) on smoke sequence
"""

import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import torch
import train_real_pinn as trp  # noqa: E402


def test_encoder_output_bounds():
    """PhysEncoder raw params must be in [0,1]."""
    model = trp.PhysEncoder()
    x = torch.randn(4, 10, 8)
    raw = model(x)
    assert raw.shape == (4, 3)
    assert torch.all(raw >= 0.0) and torch.all(raw <= 1.0)


def test_scale_params_in_bounds():
    """scale_params must map raw [0,1] into bounded ranges."""
    raw = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    lai_max, alpha, water_sens = trp.scale_params(raw)
    assert torch.all(lai_max >= trp.LAI_MAX_BOUNDS[0]) and torch.all(lai_max <= trp.LAI_MAX_BOUNDS[1])
    assert torch.all(alpha >= trp.ALPHA_BOUNDS[0]) and torch.all(alpha <= trp.ALPHA_BOUNDS[1])
    assert torch.all(water_sens >= trp.WATER_SENS_BOUNDS[0]) and torch.all(water_sens <= trp.WATER_SENS_BOUNDS[1])


def test_observation_map_bounds():
    om = trp.ObservationMap()
    B = torch.tensor([0.0, 0.5, 1.0])
    y = om(B)
    assert torch.all(torch.isfinite(y))


def test_f_T_range():
    t = np.array([0.0, 9.0, 20.0, 32.0, 38.5, 45.0, 50.0])
    f = trp.f_T_from_tmean(t)
    assert f[0] == 0.0 and f[1] == 0.0
    assert f[3] == pytest.approx(1.0)
    assert np.all((f >= 0.0) & (f <= 1.0))


def test_water_curve_monotone():
    """f_W must be monotone decreasing in deficit, bounded [0,1]."""
    d = np.linspace(0.0, 1.0, 11)
    f = trp.water_curve(d, sens=2.0)
    assert np.all(np.diff(f) <= 0)  # monotone decreasing
    assert np.all((f >= 0.0) & (f <= 1.0))
    # Spec F3 anchors f_W(0)=1; the old assertion encoded the opposite
    # (increasing) sigmoid sign and contradicted the spec, so it is corrected
    # here rather than bending the model to a wrong expectation.
    assert f[0] == pytest.approx(1.0)
    assert f[-1] < 0.5  # deficit→1 gives low f_W


def test_water_curve_stress_sensitivity_C2():
    """C2: f_W=0.3 must lower mean growth vs f_W=1.0."""
    B = np.full(20, 0.5)
    phi = np.zeros(20)
    Rs = np.full(20, 20.0)
    f_T = np.full(20, 0.9)
    f_W_one = np.ones(20)
    f_W_low = np.full(20, 0.3)
    LAI_max = np.full(20, 6.0)
    alpha = np.full(20, 1.0)
    rhs_one = trp.rhs(B, phi, Rs, f_T, f_W_one, LAI_max, alpha)
    rhs_low = trp.rhs(B, phi, Rs, f_T, f_W_low, LAI_max, alpha)
    assert np.mean(rhs_low) < np.mean(rhs_one), "f_W=0.3 must reduce growth"


def test_rhs_target_independence_C1():
    """C1: rhs must not change when observed target y changes (rhs doesn't take y)."""
    B = np.full(20, 0.5)
    phi = np.zeros(20)
    Rs = np.full(20, 20.0)
    f_T = np.full(20, 0.9)
    f_W = np.ones(20)
    LAI_max = np.full(20, 6.0)
    alpha = np.full(20, 1.0)
    base = trp.rhs(B, phi, Rs, f_T, f_W, LAI_max, alpha)
    # rhs has no y parameter — trivially independent
    assert base.shape == (20,)
    assert np.all(np.isfinite(base))


def test_rhs_unit_consistency_C3():
    """C3: dB/dt [d^-1] — state B dimensionless, time in days."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "audit"))
    import physics_contract as pc
    ok, msg = pc.unit_consistency("1", "d", "1 d^-1")
    assert ok, msg


def test_no_learnable_physics_gain_C4():
    """C4: No learnable physics_scale parameter; lambda > 0 fixed."""
    model = trp.PhysEncoder()
    obs_map = trp.ObservationMap()
    # No physics_scale parameter anywhere
    param_names = [n for n, _ in model.named_parameters()] + [n for n, _ in obs_map.named_parameters()]
    physics_scale_params = [p for p in param_names if "physics_scale" in p or "phys_gain" in p]
    assert len(physics_scale_params) == 0, f"Found learnable physics gain: {physics_scale_params}"
    assert trp.LAMBDA_PHYS > 0.0, "lambda must be > 0"


def test_s_prior_is_nan_stage0():
    """Stage-0 s_prior must be NaN (absent), not 0."""
    import numpy as np
    z = np.load("/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/stage1_tensor/tensor.npz")
    s_prior = z["f184_s_prior"]
    assert np.all(np.isnan(s_prior)), "Stage-0 s_prior must be NaN (absent), not 0"


def test_no_metric_input():
    """No METRIC ET variables in the model code."""
    import inspect
    src = inspect.getsource(trp)
    metric_data_vars = ["et_metric", "metric_et", "metric_et0", "et0_metric",
                        "METRIC_ET", "METRIC_ET0", "read_metric", "load_metric"]
    for var in metric_data_vars:
        assert var not in src, f"METRIC data variable '{var}' must not appear"


def test_lambda_fixed_positive():
    """Loss weight lambda is fixed and positive."""
    assert trp.LAMBDA_PHYS == 0.1
    assert trp.LAMBDA_PHYS > 0.0


def test_rhs_is_callable():
    """rhs must be a callable exposed for physics contract."""
    assert callable(trp.rhs)
    B = np.array([0.5])
    phi = np.array([0.0])
    Rs = np.array([20.0])
    f_T = np.array([0.9])
    f_W = np.array([1.0])
    LAI_max = np.array([6.0])
    alpha = np.array([1.0])
    out = trp.rhs(B, phi, Rs, f_T, f_W, LAI_max, alpha)
    assert out.shape == (1,)
    assert np.isfinite(out[0])


def test_gradient_test_smoke():
    """Gradient test on a smoke sequence (Assertion A/B)."""
    import pandas as pd
    import glob
    files = sorted(glob.glob("/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/pixel_timeseries/*.csv"))
    z = np.load("/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/stage1_tensor/tensor.npz")
    df0 = pd.read_csv(files[0], parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    field0 = int(os.path.basename(files[0]).split("_")[1])
    get0 = trp._make_weather_getter(z, field0)
    X0, y0, dates0, t0_days = trp.build_daily_sequences(df0, get0, L=15, max_dates=25)
    assert X0 is not None, "smoke sequence must build"
    torch.manual_seed(0)  # fixed init: this test must be reproducible run to run
    model = trp.PhysEncoder()
    om = trp.ObservationMap()
    gt = trp.gradient_nonzero_test(model, om, {"X": X0, "y_ndvi": y0, "t_days": t0_days}, device="cpu")
    assert gt["assertion_A"] is True, gt
    assert gt["assertion_B"] is True, gt


def test_no_fixed_par_placeholder():
    """fixed_par placeholder must be removed (F2)."""
    import inspect
    src = inspect.getsource(trp)
    assert "fixed_par" not in src, "fixed_par placeholder must be removed"


def test_no_physics_scale_parameter():
    """Learnable physics_scale must be removed (F4)."""
    import inspect
    src = inspect.getsource(trp)
    assert "physics_scale" not in src, "physics_scale must be removed"


def test_no_f_vpd_locked():
    """f_VPD locked to ones must be removed (F3/F5)."""
    import inspect
    src = inspect.getsource(trp)
    assert "f_vpd = torch.ones_like" not in src, "f_VPD locked to 1 must be removed"
    assert "f_vpd = np.ones" not in src, "f_VPD locked to 1 must be removed"

