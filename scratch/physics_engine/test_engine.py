import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pissm_growth_core import apar as legacy_apar, temperature_response as legacy_ft, vpd_from_t_rh as legacy_vpd
from physics_engine import (APARFromPARFAPAR,FAPARFromLAI,KcSaviET,PARFromRs,
                            PhysicsGraph,Quantity,RUEGrowth,TemperatureResponse,
                            VPDFromTemperatureRH,VPDLimitation)
from physics_engine.calibration import fit_parameters
from physics_engine.contracts import ParameterSpec
from physics_engine.evaluation import assert_temporal_order,make_lofo_split


def test_apar_graph_matches_existing_numpy_core():
    lai=np.array([0.,1.,2.,5.]); rs=np.array([0.,10.,20.,30.])
    graph=PhysicsGraph([PARFromRs(),FAPARFromLAI(),APARFromPARFAPAR()])
    out=graph.evaluate({"Rs":Quantity(rs,"MJ m-2 d-1"),"LAI":Quantity(lai,"m2 m-2")})
    np.testing.assert_allclose(out["APAR"].values,legacy_apar(.48*rs,lai),rtol=1e-12,atol=1e-12)
    assert out["APAR"].unit=="MJ m-2 d-1"


def test_numpy_temperature_and_vpd_match_reference():
    t=np.array([5.,9.,20.,32.,40.,45.,50.]); rh=np.array([30.,50.,65.,80.,45.,20.,10.])
    got=TemperatureResponse().evaluate({"Tmean":Quantity(t,"degC")})["fT"].values
    np.testing.assert_allclose(got,legacy_ft(t))
    vpd=VPDFromTemperatureRH().evaluate({"Tmean":Quantity(t,"degC"),"RH":Quantity(rh,"%")})["VPD"].values
    np.testing.assert_allclose(vpd,legacy_vpd(t,rh),rtol=1e-12,atol=1e-12)


def test_torch_kernels_preserve_gradients_and_match_numpy():
    lai=torch.tensor([.5,1.5,3.],requires_grad=True)
    rs=torch.tensor([10.,15.,20.],requires_grad=True)
    temp=torch.tensor([18.,28.,36.],requires_grad=True)
    graph=PhysicsGraph([PARFromRs(),FAPARFromLAI(),APARFromPARFAPAR(),TemperatureResponse()])
    out=graph.evaluate({"Rs":Quantity(rs,"MJ m-2 d-1"),"LAI":Quantity(lai,"m2 m-2"),
                        "Tmean":Quantity(temp,"degC")})
    (out["APAR"].values.sum()+out["fT"].values.sum()).backward()
    assert torch.all(torch.isfinite(lai.grad)) and torch.all(lai.grad>0)
    assert torch.all(torch.isfinite(rs.grad)) and torch.all(rs.grad>0)
    assert torch.all(torch.isfinite(temp.grad))
    np.testing.assert_allclose(out["APAR"].values.detach().numpy(),
        PhysicsGraph([PARFromRs(),FAPARFromLAI(),APARFromPARFAPAR()]).evaluate(
              {"Rs":Quantity(rs.detach().numpy(),"MJ m-2 d-1"),"LAI":Quantity(lai.detach().numpy(),"m2 m-2")})["APAR"].values,rtol=1e-6,atol=1e-6)


def test_validity_masks_propagate_without_silent_filling():
    q=Quantity([20.,np.nan],"MJ m-2 d-1",valid=[True,False])
    out=PARFromRs().evaluate({"Rs":q})["PAR"]
    assert out.valid.tolist()==[True,False]
    assert np.isnan(out.values[1])
    with pytest.raises(ValueError,match="finite"):
        Quantity([np.nan],"1",valid=True)


def test_unit_domain_dependency_and_graph_collision_fail_fast():
    with pytest.raises(ValueError,match="unit"):
        PARFromRs().evaluate({"Rs":Quantity([1.],"W m-2")})
    with pytest.raises(ValueError,match="non-negative"):
        PARFromRs().evaluate({"Rs":Quantity([-1.],"MJ m-2 d-1")})
    with pytest.raises(ValueError,match="fAPAR must"):
        APARFromPARFAPAR().evaluate({"PAR":Quantity([2.],"MJ m-2 d-1"),"fAPAR":Quantity([1.2],"1")})
    with pytest.raises(KeyError,match="unavailable"):
        PhysicsGraph([APARFromPARFAPAR()]).evaluate({"PAR":Quantity([2.],"MJ m-2 d-1")})
    class Collision:
        name="collision"; requires={"Rs":"MJ m-2 d-1"}; provides={"Rs":"MJ m-2 d-1"}
        def evaluate(self,inputs): return {"Rs":inputs["Rs"]}
    with pytest.raises(ValueError,match="overwrite"):
        PhysicsGraph([Collision()]).evaluate({"Rs":Quantity([1.],"MJ m-2 d-1")})


def test_rue_and_et_prior_are_bounded_and_unit_labelled():
    growth=RUEGrowth(rue_g_mj=2.0).evaluate({
        "APAR":Quantity([10.,20.],"MJ m-2 d-1"),
        "fT":Quantity([1.,.5],"1"),"fW":Quantity([.5,1.],"1"),"fVPD":Quantity([1.,1.],"1")})["dBiomass"]
    np.testing.assert_allclose(growth.values,[10.,20.])
    et=KcSaviET(slope_per_savi=.5,intercept=.3,offset_mm_d=.1).evaluate({
        "ET0":Quantity([4.,6.],"mm d-1"),"SAVI":Quantity([.2,.8],"1")})["ETa_prior"]
    np.testing.assert_allclose(et.values,[1.7,4.3])
    assert et.unit=="mm d-1"


def test_bounded_prior_calibrator_recovers_small_known_fixture():
    x=np.linspace(0,1,40); y=0.6+1.2*x
    specs=[ParameterSpec("intercept","1",0.,2.,.5,10.,"fixture prior"),
           ParameterSpec("slope","1",0.,2.,1.,10.,"fixture prior")]
    fit=fit_parameters(lambda p:p["intercept"]+p["slope"]*x-y,specs,
                       {"intercept":.4,"slope":.8},fitted_on="synthetic-unit-test-train")
    assert fit.success and fit.estimates["intercept"].value==pytest.approx(.6,abs=.02)
    assert fit.estimates["slope"].value==pytest.approx(1.2,abs=.02)
    assert fit.estimates["slope"].interval95 is not None
    assert fit.estimates["slope"].fitted_on=="synthetic-unit-test-train"


def test_lofo_and_temporal_leakage_guards():
    groups=np.array(["a","a","b","b","c","c"])
    split=make_lofo_split(groups,"c",validation_group="b")
    assert set(split.train_groups)=={"a"} and set(split.validation_groups)=={"b"} and set(split.test_groups)=={"c"}
    with pytest.raises(ValueError,match="validation group"):
        make_lofo_split(groups,"c",validation_group="c")
    assert_temporal_order(["2020-01-01","2020-01-03"],["2020-01-05"],["2020-01-07"],buffer_days=2)
    with pytest.raises(ValueError,match="embargo"):
        assert_temporal_order(["2020-01-01"],["2020-01-02"],["2020-01-03"],buffer_days=2)
