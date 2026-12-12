import numpy as np
import torch
from cpgnet.model import CPGNet
from cpgnet.physics import PhysicsConfig
from cpgnet.losses import cpgnet_loss
from cpgnet.synthetic import make_synthetic_batch

CFG=PhysicsConfig(0.,4.,1.,.25,.25,"normalized APAR","relative RUE","latent proxy",1.,
                  "synthetic-only fixture; not a crop-calibrated physical parameter")

def inputs():
    d=make_synthetic_batch(batch_size=3,steps=12,features=4,seed=11)
    x=torch.tensor(np.nan_to_num(d.observations),dtype=torch.float32)
    return d,x,torch.tensor(np.nan_to_num(d.forcing)),torch.tensor(d.dt_days),torch.tensor(d.observation_mask),torch.tensor(d.feature_mask),torch.tensor(d.forcing_mask)

def test_shapes_masks_and_finite_forward():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,CFG)
    y=m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    assert y.state.shape==(3,12,4) and y.phenology.shape==(3,12,2)
    assert torch.isfinite(y.anomaly_score).all()

def test_loss_backward():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,CFG)
    y=m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    loss,terms=cpgnet_loss(y,x,fm&om.unsqueeze(-1)); loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in terms.values())
    assert any(p.grad is not None for p in m.parameters())

def test_causal_prefix_invariance():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,CFG).eval()
    with torch.no_grad():
        full=m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids)).anomaly_score[:,:6]
        prefix=m(x[:,:6],f[:,:6],dt[:,:6],om[:,:6],fm[:,:6],forcing_mask=ff[:,:6],sensor_ids=torch.tensor(d.sensor_ids[:,:6])).anomaly_score
    assert torch.allclose(full,prefix,atol=1e-6)

def test_masked_observation_and_irregular_intervals():
    d,x,f,dt,om,fm,ff=inputs(); dt[:,3]=27.; om[:,4]=False
    m=CPGNet(4,16,CFG)
    assert torch.isfinite(m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids)).state).all()
    dt[:,3]=-1
    try: m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    except ValueError: pass
    else: raise AssertionError("negative dt must fail")

def test_cycle_dependent_comparator_requires_external_cycle_feature():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,CFG,cycle_conditioning=True)
    try: m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    except ValueError as e: assert "cycle_features" in str(e)
    else: raise AssertionError("external-cycle comparator must require its feature")
    cyc=torch.zeros((3,12,1))
    assert torch.isfinite(m(x,f,dt,om,fm,cycle_features=cyc,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids)).anomaly_score).all()

def test_cycle_free_model_rejects_external_cycle_feature():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,physics_enabled=False,phenology_enabled=False)
    try: m(x,f,dt,om,fm,cycle_features=torch.zeros((3,12,1)),forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    except ValueError: pass
    else: raise AssertionError("cycle-free model must reject external cycle features")

def test_sensor_ids_are_validated():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,CFG,num_sensors=3)
    ids=torch.ones((3,12),dtype=torch.long)
    assert torch.isfinite(m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=ids).state).all()
    try: m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.full((3,12),3))
    except ValueError: pass
    else: raise AssertionError("unknown sensor IDs must fail")

def test_missing_weather_is_masked():
    d,x,f,dt,om,fm,ff=inputs(); f[~ff]=float("nan")
    out=CPGNet(4,16,CFG)(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    assert torch.isfinite(out.state).all() and torch.isfinite(out.physics_growth).all()

def test_physics_config_is_mandatory_when_enabled():
    try: CPGNet(4,16)
    except ValueError as e: assert "physics_config" in str(e)
    else: raise AssertionError("physical defaults must not be silently invented")

def test_missing_physics_forcing_does_not_create_residual():
    d,x,f,dt,om,fm,ff=inputs(); ff[:,:,:2]=False
    out=CPGNet(4,16,CFG)(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    assert torch.all(out.physics_residual==0)


def test_current_observation_does_not_leak_into_its_own_prediction():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,CFG).eval()
    changed=x.clone(); changed[:,5,:]+=5.0
    with torch.no_grad():
        a=m(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
        b=m(changed,f,dt,om,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    assert torch.allclose(a.observation_mean[:,5],b.observation_mean[:,5],atol=1e-6)
    assert not torch.allclose(a.observation_mean[:,6],b.observation_mean[:,6],atol=1e-6)


def test_masked_observation_is_not_assimilated():
    d,x,f,dt,om,fm,ff=inputs(); m=CPGNet(4,16,CFG).eval()
    masked=om.clone(); masked[:,4]=False
    changed=x.clone(); changed[:,4,:]+=100.0
    with torch.no_grad():
        a=m(x,f,dt,masked,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
        b=m(changed,f,dt,masked,fm,forcing_mask=ff,sensor_ids=torch.tensor(d.sensor_ids))
    assert torch.allclose(a.observation_mean[:,4:6],b.observation_mean[:,4:6],atol=1e-6)
