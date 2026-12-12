"""Runtime scientific contract for the process RHS, not a physics accuracy claim."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from radiant.config import RadiantConfig
from radiant.physics import growth_rhs
from radiant.evaluation import RadiantSplit
from scratch.audit.physics_contract import (assert_contract,target_independence,stress_sensitivity,
    unit_consistency,physics_not_gated,split_disjoint)


def test_growth_rhs_integrity_contract():
    inputs={"epsilon":np.array([1.5,1.8]),"apar_mj_m2_d":np.array([8.,12.]),
            "temp_factor":np.array([.8,.9]),"water_factor":np.array([.7,.95])}
    assert_contract(
        target_independence(growth_rhs,inputs,"observed_ndvi"),
        stress_sensitivity(growth_rhs,inputs,("temp_factor","water_factor")),
        unit_consistency("g m-2","d","g m-2 d-1"),
        physics_not_gated(RadiantConfig().dynamics_weight, process_integrated=True),
        split_disjoint({("farm-a",1,2023)},{("farm-b",2,2025)}),
    )


def test_split_rejects_overlap_and_unapproved_test():
    import pytest
    with pytest.raises(ValueError,match="leakage"):
        RadiantSplit((1,),(2,),(3,),(1,),("a",),("b",),("c",),("d",),owner_authorized=True).validate()

def test_soil_water_parameters_are_ordered_and_differentiable():
    import torch
    from radiant.physics import decode_traits
    raw=torch.randn(4096,18,requires_grad=True)
    traits=decode_traits(raw)
    assert torch.all(traits["theta_wp"] >= 0.04)
    assert torch.all(traits["theta_wp"] <= 0.22)
    assert torch.all(traits["theta_fc"] > traits["theta_wp"])
    assert torch.all(traits["theta_fc"] < 0.42)
    (traits["theta_fc"].mean()+traits["theta_wp"].mean()).backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()


def test_soil_brightness_is_bounded_per_pixel_and_differentiable():
    import torch
    from radiant.physics import decode_traits
    raw = torch.randn(128, 18, requires_grad=True)
    traits = decode_traits(raw)
    soil = traits["soil_brightness"]
    assert torch.all(soil >= 0.5) and torch.all(soil <= 2.0)
    soil.mean().backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad[..., 17]).all()
    assert torch.any(raw.grad[..., 17] != 0)


def test_c5_split_contract_detects_overlap_and_accepts_disjoint_keys():
    from scratch.audit.physics_contract import split_disjoint
    train = {("farm-a", 12, "2023-06-01"), ("farm-b", 4, "2023-06-17")}
    heldout = {("farm-c", 7, "2025-07-01")}
    ok, message = split_disjoint(train, heldout)
    assert ok and "0 overlapping" in message
    bad, message = split_disjoint(train, {("farm-a", 12, "2023-06-01")})
    assert not bad and "1 overlapping" in message
