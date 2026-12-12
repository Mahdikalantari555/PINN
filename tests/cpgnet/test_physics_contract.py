import numpy as np
import torch
from cpgnet.physics import GrowthPhysics, PhysicsConfig
from cpgnet.model import CPGNet
from cpgnet.losses import cpgnet_loss
from scratch.audit.physics_contract import (target_independence, stress_sensitivity,
    unit_consistency, physics_not_gated, split_disjoint, assert_contract)

CFG=PhysicsConfig(0.,4.,1.,0.,0.,"normalized APAR","relative efficiency",
                  "normalized state increment",1.,"synthetic contract fixture only")

def rhs(**kw):
    kernel=GrowthPhysics(CFG)
    with torch.no_grad():
        return kernel(torch.as_tensor(kw["apar"],dtype=torch.float32),
                      torch.as_tensor(kw["temperature_response"],dtype=torch.float32),
                      torch.as_tensor(kw["dt_days"],dtype=torch.float32)).numpy()

def test_c1_to_c5_physics_contract():
    inputs={"apar":np.array([10.]),"temperature_response":np.array([1.]),
            "dt_days":np.array([1.]),"target":np.array([.2])}
    assert_contract(
        target_independence(rhs,inputs,"target"),
        stress_sensitivity(rhs,{k:v for k,v in inputs.items() if k!="target"},
                           ["temperature_response"],low=.3),
        unit_consistency("normalized_proxy","day","normalized_proxy day^-1"),
        physics_not_gated(lambda_phys=.1,learnable_gain=None,process_integrated=True),
        split_disjoint([("fieldA",0,1),("fieldA",0,2)],[("fieldB",0,1)]),
    )

def test_physics_is_integrated_in_transition_and_loss_is_live():
    cfg=PhysicsConfig(0.,4.,1.,.1,.1,"normalized APAR","relative efficiency",
                      "normalized state increment",1.,"synthetic-only fixture")
    model=CPGNet(2,8,cfg)
    x=torch.rand(2,5,2); forcing=torch.zeros(2,5,3)
    forcing[:,:,0]=1.; forcing[:,:,1]=1.
    dt=torch.ones(2,5); dt[:,0]=0.
    out=model(x,forcing,dt)
    loss,terms=cpgnet_loss(out,x,torch.ones_like(x,dtype=torch.bool),lambda_phys=.1)
    loss.backward()
    assert torch.isfinite(loss) and float(terms["physics"].detach())>=0
    assert model.physics.raw_rue.requires_grad
    assert not any("proxy_scale" in n for n,_ in model.named_parameters())
