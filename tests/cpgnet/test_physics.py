import pytest
import torch
from cpgnet.physics import GrowthPhysics, PhysicsConfig

CFG=PhysicsConfig(0.,4.,1.,.25,.25,"normalized APAR","relative RUE","latent proxy",1.,
                  "synthetic-only fixture; not a crop-calibrated physical parameter")

def test_rue_is_bounded_and_differentiable():
    m=GrowthPhysics(CFG); y=m(torch.ones(3),torch.ones(3),torch.ones(3))
    y.sum().backward()
    assert 0<float(m.rue.detach())<4 and m.raw_rue.grad is not None

def test_invalid_physical_inputs_fail_closed():
    m=GrowthPhysics(CFG)
    with pytest.raises(ValueError): m(torch.tensor([-1.]),torch.tensor([.5]),torch.tensor([1.]))
    with pytest.raises(ValueError): m(torch.tensor([1.]),torch.tensor([1.2]),torch.tensor([1.]))
    with pytest.raises(ValueError): m(torch.tensor([1.]),torch.tensor([.5]),torch.tensor([0.]))

def test_harvest_gate_can_make_growth_negative():
    cfg=PhysicsConfig(0.,4.,1.,0.,2.,"normalized APAR","relative RUE","latent proxy",1.,
                      "synthetic-only fixture; not a crop-calibrated physical parameter")
    m=GrowthPhysics(cfg)
    with torch.no_grad(): m.raw_senescence.fill_(8)
    y=m(torch.tensor([0.]),torch.tensor([0.]),torch.tensor([10.]),torch.tensor([1.]))
    assert y.item()<0
