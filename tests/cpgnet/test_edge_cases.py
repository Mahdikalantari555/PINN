import math
import numpy as np
import pytest
import torch

from cpgnet.physics import GrowthPhysics, PhysicsConfig
from cpgnet.model import CPGNet
from cpgnet.losses import cpgnet_loss

CFG = PhysicsConfig(0., 4., 1., .1, .1, "APAR unit", "RUE unit",
                    "proxy unit", 1., "synthetic-only fixture")


def test_physics_config_rejects_nonfinite_values():
    with pytest.raises(ValueError):
        PhysicsConfig(0., 4., 1., .1, .1, "a", "r", "p", float("nan"), "test")
    with pytest.raises(ValueError):
        PhysicsConfig(0., float("inf"), 1., .1, .1, "a", "r", "p", 1., "test")


def test_physics_rejects_bad_gate_and_nonfinite_forcing():
    kernel = GrowthPhysics(CFG)
    with pytest.raises(ValueError, match="senescence_gate"):
        kernel(torch.ones(2), torch.ones(2), torch.ones(2), torch.tensor([0., 1.1]))
    with pytest.raises(ValueError, match="finite"):
        kernel(torch.tensor([float("nan")]), torch.ones(1), torch.ones(1))


def test_model_rejects_nonfinite_time_and_fractional_sensor_ids():
    model = CPGNet(2, 8, CFG)
    x = torch.ones(1, 2, 2)
    forcing = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="dt_days"):
        model(x, forcing, torch.tensor([[0., float("nan")]]))
    with pytest.raises(ValueError, match="integer IDs"):
        model(x, forcing, torch.zeros(1, 2), sensor_ids=torch.tensor([[0., 1.5]]))


def test_model_zero_gap_does_not_apply_interval_physics():
    model = CPGNet(2, 8, CFG).eval()
    x = torch.ones(1, 2, 2)
    forcing = torch.tensor([[[100., 1., 0.], [100., 1., 0.]]])
    dt = torch.zeros(1, 2)
    with torch.no_grad():
        out = model(x, forcing, dt)
    assert torch.equal(out.physics_growth, torch.zeros_like(out.physics_growth))


def test_model_handles_fully_missing_observation_batch():
    model = CPGNet(2, 8, CFG).eval()
    x = torch.full((2, 4, 2), float("nan"))
    forcing = torch.zeros(2, 4, 3)
    dt = torch.tensor([[0., 8., 8., 8.]]).expand(2, -1)
    om = torch.zeros(2, 4, dtype=torch.bool)
    fm = torch.zeros(2, 4, 2, dtype=torch.bool)
    ff = torch.zeros(2, 4, 3, dtype=torch.bool)
    with torch.no_grad():
        out = model(x, forcing, dt, om, fm, forcing_mask=ff)
    assert torch.isfinite(out.state).all()
    assert torch.isfinite(out.anomaly_score).all()
    assert torch.equal(out.observation_residual, torch.zeros_like(out.observation_residual))


def test_loss_can_apply_observation_mask_and_reject_bad_weights():
    model = CPGNet(2, 8, CFG)
    x = torch.ones(1, 3, 2)
    forcing = torch.zeros(1, 3, 3)
    dt = torch.tensor([[0., 8., 8.]])
    out = model(x, forcing, dt)
    loss, _ = cpgnet_loss(out, x, torch.ones_like(x, dtype=torch.bool),
                          observation_mask=torch.tensor([[True, False, True]]))
    assert torch.isfinite(loss)
    with pytest.raises(ValueError, match="loss weights"):
        cpgnet_loss(out, x, torch.ones_like(x, dtype=torch.bool), lambda_phys=float("nan"))
