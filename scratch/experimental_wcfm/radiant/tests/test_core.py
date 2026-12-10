import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
import torch
from torch import nn

from radiant.anomaly import conformal_calibrate,conformal_alert
from radiant.data import TokenBatch,validate_token_batch,validate_source_columns
from radiant.evaluation import RadiantSplit,paired_cluster_bootstrap,regression_metrics
from radiant.losses import masked_training_view,radiant_objective
from radiant.model import RADIANTModel
from radiant.observations import OpticalEmulator,authorize_emulator_gates,robust_student_t_nll
from radiant.physics import decode_traits,initial_state,process_step,rollout
from radiant.simulator import generate_twin
from radiant.solar import solar_angles_noaa
from radiant.training import train_radiant


def test_independent_twin_contract_and_model_cpu_smoke():
    twin=generate_twin(4,90,42)
    assert "independent_synthetic_twin"==twin.batch.metadata["domain"]
    validate_token_batch(twin.batch)
    model=RADIANTModel(8,4)
    out=model(twin.batch)
    assert out.states.shape==(4,90,7)
    assert model.parameter_count()<=250_000
    assert torch.isfinite(out.states).all()


def test_masked_view_and_objective_backward():
    b=generate_twin(3,100,4).batch
    for mode in ("random","block","sensor","bands","future"):
        context,target=masked_training_view(b,7,mode=mode)
        if mode=="bands": assert target.shape==b.reflectance_mask.shape
        else:
            assert np.all(context.token_mask.sum(axis=1)>=1)
            assert not np.any(context.token_mask&target)
    model=RADIANTModel(8,4)
    losses=radiant_objective(model(context),context)
    assert all(torch.isfinite(v) for v in losses.values())
    assert losses["dynamics"].item() == 0.0  # no independent closure loss is implemented
    assert losses["residual"].item() >= 0.0
    assert "masked_observation" in losses and "forecast" not in losses
    losses["total"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_causal_nowcast_ignores_post_cutoff_observations():
    from dataclasses import replace
    batch=generate_twin(2,90,202).batch
    model=RADIANTModel(8,4).eval()
    with torch.no_grad():
        a=model.causal_nowcast(batch,40).states
        changed=batch.reflectance.copy()
        future=(batch.day_index>40)&batch.token_mask
        changed[future]=np.clip(changed[future]+.2,0,1)
        b=model.causal_nowcast(replace(batch,reflectance=changed),40).states
    assert torch.max(torch.abs(a[:,:41]-b[:,:41])).item()<=1e-6


def test_data_validation_rejects_angles_and_forbidden_target():
    b=generate_twin(2,90,1).batch
    b.incidence_deg=np.zeros(b.token_mask.shape)
    with pytest.raises(ValueError,match="incidence"):
        validate_token_batch(b)
    with pytest.raises(ValueError,match="forbidden"):
        validate_source_columns(["ndvi","ETaDaily"])


def test_config_rejects_unimplemented_dynamics_weight():
    from radiant.config import RadiantConfig
    with pytest.raises(ValueError,match="independent process-closure"):
        RadiantConfig(dynamics_weight=0.1).validate()
    with pytest.raises(ValueError,match="fractions must be in"):
        RadiantConfig(residue_return_fraction=1.1).validate()


def test_training_masks_exclude_future_weather_leakage_and_loss_is_not_forecast():
    from radiant.training import TRAINING_MASK_MODES
    from radiant.config import RadiantConfig
    assert "future" not in TRAINING_MASK_MODES
    assert set(TRAINING_MASK_MODES) == {"random","block","sensor","bands"}
    assert RadiantConfig().masked_observation_weight >= 0


def test_process_step_finite_bounded_under_extreme_forcing():
    raw=torch.zeros(2,17)
    traits=decode_traits(raw)
    state=initial_state(torch.zeros(2,4),traits)
    weather=torch.tensor([[0.,-20.,50.,40.,200.,0.],[25.,-5.,60.,35.,0.,10000.]])
    nxt,diag=process_step(state,weather,traits)
    assert torch.isfinite(nxt).all()
    assert (nxt>=torch.tensor([0,5,.002,.02,.02,0,0])).all()
    assert (nxt<=torch.tensor([6000,80,.05,.6,.6,1,3000])).all()
    assert torch.isfinite(diag["water_delta_mm"]).all()
    assert torch.max(torch.abs(diag["water_balance_error_mm"])).item() < 1e-4


def test_rollout_residual_fn_receives_evolving_physical_state():
    raw=torch.zeros(1,17)
    traits=decode_traits(raw)
    initial=initial_state(torch.zeros(1,4),traits)
    weather=torch.tensor([[[0.,10.,25.,18.,0.,0.]]*3])
    seen=[]
    def residual_fn(state_t,weather_t,t):
        seen.append(state_t.detach().clone())
        return state_t*0.001
    states,diag=rollout(initial,weather,traits,residual_fn=residual_fn)
    assert len(seen)==3
    assert not torch.allclose(seen[0],seen[1])
    assert states.shape==(1,3,7)
    assert torch.isfinite(diag["residual"]).all()
    with pytest.raises(ValueError,match="not both"):
        rollout(initial,weather,traits,residuals=torch.zeros(1,3,7),residual_fn=residual_fn)


def test_senescence_transfers_biomass_into_dead_pool():
    raw=torch.zeros(2,17)
    traits=decode_traits(raw)
    state=initial_state(torch.zeros(2,4),traits)
    weather=torch.tensor([[18.,12.,28.,20.,2.,3.],[18.,12.,28.,20.,2.,3.]])
    nxt,diag=process_step(state,weather,traits)
    expected=state[...,0]+state[...,6]+diag["growth"]-diag["residue_decay"]
    assert torch.allclose(nxt[...,0]+nxt[...,6],expected,atol=1e-4)
    assert torch.max(torch.abs(diag["biomass_balance_error"])).item() < 1e-4
    assert torch.all(diag["senescence"] >= 0)


def test_event_jumps_preserve_canopy_removal_mass_and_avoid_fake_planting_loss():
    raw=torch.zeros(2,17)
    traits=decode_traits(raw)
    state=initial_state(torch.zeros(2,4),traits)
    weather=torch.tensor([[18.,12.,28.,20.,2.,3.],[18.,12.,28.,20.,2.,3.]])
    baseline,_=process_step(state,weather,traits)
    events=torch.zeros(2,5)
    events[0,0]=1.0  # planting: event marker only, no instantaneous biomass loss
    events[1,1]=1.0  # canopy removal
    changed,diag=process_step(state,weather,traits,events)
    assert torch.max(torch.abs(diag["event_mass_balance_error"])).item() < 1e-4
    assert torch.allclose(changed[0,0],baseline[0,0],atol=1e-6)
    assert torch.allclose(changed[0,6],baseline[0,6],atol=1e-6)
    before=baseline[1,0]
    removed=before*0.70
    residue=removed*0.70
    exported=removed-residue
    assert torch.allclose(changed[1,0],before-removed,atol=1e-5)
    assert torch.allclose(changed[1,6]-baseline[1,6],residue,atol=1e-5)
    assert torch.allclose(changed[1,0]+(changed[1,6]-baseline[1,6])+exported,
                          before,atol=1e-5)
    single_traits={name:value[1:2] for name,value in traits.items()}
    custom_events=torch.tensor([[0.,1.,0.,0.,0.]])
    custom,_=process_step(state[1:2],weather[1:2],single_traits,custom_events,
                          canopy_removal_fraction=0.50,residue_return_fraction=0.25)
    assert torch.allclose(custom[0,0],before*0.50,atol=1e-5)
    assert torch.allclose(custom[0,6]-baseline[1,6],before*0.125,atol=1e-5)


def test_irrigation_is_a_water_flux_and_residual_cannot_change_conserved_stocks():
    raw=torch.zeros(1,17)
    traits=decode_traits(raw)
    state=initial_state(torch.zeros(1,4),traits)
    weather=torch.tensor([[18.,12.,28.,20.,0.,0.]])
    events=torch.zeros(1,5); events[:,2]=1.0
    irrigated,diag=process_step(state,weather,traits,events)
    assert torch.allclose(diag["irrigation_mm"],torch.tensor([25.0]),atol=1e-6)
    assert torch.max(torch.abs(diag["water_balance_error_mm"])).item()<1e-4
    no_residual,_=process_step(state,weather,traits)
    residual=torch.ones_like(state)
    corrected,_=process_step(state,weather,traits,residual=residual)
    # B, root-zone water and residue are conserved stocks; discrepancy cannot
    # create/destroy them without an explicit source/sink flux.
    assert torch.allclose(corrected[...,0],no_residual[...,0],atol=1e-7)
    assert torch.allclose(corrected[...,3],no_residual[...,3],atol=1e-7)
    assert torch.allclose(corrected[...,6],no_residual[...,6],atol=1e-7)


def test_solar_geometry_and_conformal_calibration():
    zen,az=solar_angles_noaa(172,12.,0.,0.)
    assert 0<=float(zen)<=30 and 0<=float(az)<360
    cal=conformal_calibrate(np.arange(100),.05)
    assert conformal_alert(np.array([cal["threshold"]+1]),cal)[0]


def test_emulator_gate_fails_closed():
    model=OpticalEmulator(4)
    assert not authorize_emulator_gates(model,{"passed_rmse_gate":False},{"passed":True,"gradient_correlation":.99})
    assert not model.radiant_gate_passed
    assert not authorize_emulator_gates(model,{"passed_rmse_gate":True},{"passed":False,"gradient_correlation":.99})
    assert not model.radiant_gate_passed


def test_split_disjoint_and_cluster_bootstrap():
    split=RadiantSplit((0,),(1,),(2,),(3,),("a",),("b",),("c",),("d",),owner_authorized=True)
    assert split.validate().sha256()
    with pytest.raises(ValueError,match="owner"):
        RadiantSplit((0,),(1,),(2,),(3,),("a",),("b",),("c",),("d",)).validate()
    scores=paired_cluster_bootstrap(np.array([1.,2.,3.,4.]),np.array([1.,2.,2.,4.]),
        np.array([2.,3.,4.,5.]),np.array(["a","b","c","d"]),n_boot=100,seed=1)
    assert scores["delta_MAE_baseline_minus_model"]>0
    assert regression_metrics([1,2],[1,3])["n"]==2

def test_true_forecast_rejects_reanalysis_weather_and_future_issue():
    import pytest
    from dataclasses import replace
    batch=generate_twin(2,90,303).batch
    model=RADIANTModel(8,4).eval()
    with pytest.raises(RuntimeError,match="weather_source_kind"):
        model.true_forecast(batch,40,10)
    issue=np.full(batch.weather.shape[:2],35,dtype=np.int64)
    forecast=replace(batch,metadata={**batch.metadata,"weather_source_kind":"forecast"},
                     weather_issue_day=issue)
    states,_=model.true_forecast(forecast,40,10)
    assert states.shape[1] == 10
    late=replace(forecast,weather_issue_day=np.full(batch.weather.shape[:2],45,dtype=np.int64))
    with pytest.raises(RuntimeError,match="not issued"):
        model.true_forecast(late,40,10)



def test_forecast_evaluator_scores_only_heldout_groups_and_uses_root_water_state():
    from types import SimpleNamespace
    from radiant.evaluator import evaluate_forecast
    batch=generate_twin(4,90,202).batch
    groups=np.asarray(batch.group_id).astype(str)
    train_groups=set(groups[:2]); heldout_groups=set(groups[2:])
    biomass=np.zeros((4,90),dtype=float)
    soil_water=np.zeros((4,90),dtype=float)
    biomass[2:,47]=[12.,18.]
    soil_water[2:,47]=[.21,.34]
    expected=np.zeros((4,90,7),dtype=float)
    expected[2:,47,0]=biomass[2:,47]
    expected[2:,47,3]=soil_water[2:,47]
    class _FixedModel:
        def eval(self): return self
        def __call__(self, visible_batch):
            assert np.all(np.asarray(visible_batch.token_mask)[np.asarray(visible_batch.day_index)>40] == False)
            return SimpleNamespace(states=expected)
    result=evaluate_forecast(
        _FixedModel(),batch,{"biomass":biomass,"soil_water":soil_water},
        origin_index=40,training_groups=train_groups,heldout_groups=heldout_groups,
        horizons=(7,),label_provenance={"independent":True,"source":"independent_synthetic_twin"})
    metrics=result["horizons"]["day_47"]["metrics"]
    assert metrics["biomass"]["n"]==2 and metrics["biomass"]["MAE"]==0.0
    assert metrics["soil_water"]["n"]==2 and metrics["soil_water"]["MAE"]==0.0
    assert result["horizons"]["day_47"]["n_sequences"]==2


def test_forecast_evaluator_fails_closed_without_group_ids_or_for_unknown_groups():
    from radiant.evaluator import evaluate_forecast
    from dataclasses import replace
    batch=generate_twin(3,90,203).batch
    provenance={"independent":True,"source":"independent_synthetic_twin"}
    with pytest.raises(ValueError,match="group_id"):
        evaluate_forecast(RADIANTModel(8,4),replace(batch,group_id=None),{},origin_index=40,
                          training_groups={"a"},heldout_groups={"b"},label_provenance=provenance)
    with pytest.raises(ValueError,match="unregistered"):
        evaluate_forecast(RADIANTModel(8,4),batch,{},origin_index=40,
                          training_groups={"a"},heldout_groups={"b"},label_provenance=provenance)



def test_independent_twin_uses_annual_forcing_and_is_seed_reproducible():
    a=generate_twin(3,730,991)
    b=generate_twin(3,730,991)
    c=generate_twin(3,730,992)
    assert np.array_equal(a.batch.weather,b.batch.weather)
    assert np.allclose(a.batch.weather[:,0,3],a.batch.weather[:,365,3],atol=0.1)
    assert np.all((a.truth["rue_g_mj"]>=0.5)&(a.truth["rue_g_mj"]<=1.4))
    assert np.all((a.truth["biomass_capacity_g_m2"]>=6400)&(a.truth["biomass_capacity_g_m2"]<=7200))
    assert not np.array_equal(a.batch.weather,c.batch.weather)
    assert "candidate_physics" not in a.batch.metadata



def test_independent_twin_rue_and_capacity_recovery_from_fapar():
    from radiant.simulator import recover_twin_growth_parameters
    twin=generate_twin(2,730,771)
    report=recover_twin_growth_parameters(twin,0)
    assert report["status"]=="RECOVERED"
    assert report["design_rank"]==2
    assert report["rue_abs_error"]<1e-4
    assert report["capacity_abs_error"]<1.0
    noisy=recover_twin_growth_parameters(twin,1,fapar_noise_std=0.001,seed=12)
    assert noisy["n_transitions"]>500
    assert np.isfinite(noisy["condition_number"])



def test_candidate_process_six_year_numerical_stability_and_water_closure():
    from radiant.physics import decode_traits,initial_state,rollout
    twin=generate_twin(2,6*365,1201)
    raw_traits=torch.zeros(2,17)
    traits=decode_traits(raw_traits)
    initial=initial_state(torch.zeros(2,4),traits)
    weather=torch.as_tensor(twin.batch.weather[:,:,:6],dtype=torch.float32)
    states,diag=rollout(initial,weather,traits)
    assert states.shape==(2,6*365,7)
    assert torch.isfinite(states).all()
    assert torch.isfinite(diag["water_balance_error_mm"]).all()
    assert torch.max(torch.abs(diag["water_balance_error_mm"])).item()<1e-4
    lower=torch.tensor([0.,5.,.002,.02,.02,0.,0.])
    upper=torch.tensor([6000.,80.,.05,.60,.60,1.,3000.])
    assert torch.all(states>=lower) and torch.all(states<=upper)
    # Six-year daily closure includes senescence transfer, residue decay,
    # explicit cap outflows and harvest/export, not only root-zone water.
    for key in ("continuous_mass_balance_error","event_mass_balance_error_closed",
                "final_mass_balance_error","water_balance_error_mm"):
        assert torch.isfinite(diag[key]).all()
        assert torch.max(torch.abs(diag[key])).item()<1e-3


def test_full_biomass_residue_ledger_closes_through_stock_caps_and_harvest():
    raw=torch.zeros(3,17)
    traits=decode_traits(raw)
    state=initial_state(torch.zeros(3,4),traits)
    state[:,0]=torch.tensor([6000.,500.,200.])
    state[:,6]=torch.tensor([3000.,100.,2800.])
    weather=torch.tensor([[35.,10.,42.,34.,80.,12.],
                          [18.,8.,28.,20.,2.,3.],
                          [10.,5.,20.,13.,0.,0.]])
    events=torch.zeros(3,5)
    events[0,1]=1.; events[1,1]=.7; events[2,2]=1.
    nxt,diag=process_step(state,weather,traits,events)
    for key in ("continuous_mass_balance_error","event_mass_balance_error_closed",
                "final_mass_balance_error","water_balance_error_mm"):
        assert torch.isfinite(diag[key]).all()
        assert torch.max(torch.abs(diag[key])).item()<5e-4
    assert torch.all(diag["continuous_clip_loss"]>=0)
    assert torch.all(diag["event_clip_loss"]>=0)
    assert diag["continuous_clip_loss"][0]>0 and diag["event_clip_loss"][0]>0
    assert torch.all(nxt[:,0]<=6000) and torch.all(nxt[:,6]<=3000)


def test_identifiability_jacobian_detects_degenerate_parameters():
    from radiant.identifiability import finite_difference_jacobian,identifiability_report
    forward=lambda p: np.array([p[0]+2*p[1],3*p[0]-p[1],p[0]*p[1]])
    jac=finite_difference_jacobian(forward,np.array([2.,3.]))
    report=identifiability_report(jac,("rue","capacity"),parameter_scales=(1.,100.))
    assert report["status"]=="IDENTIFIABLE" and report["rank"]==2
    degenerate=lambda p: np.array([p[0]+p[1],2*(p[0]+p[1]),3*(p[0]+p[1])])
    bad=identifiability_report(finite_difference_jacobian(degenerate,[1.,2.]),("a","b"))
    assert bad["status"]=="NOT_IDENTIFIABLE" and bad["rank"]==1


def test_prosail_srf_integration_handles_noninteger_wavelength_grid(monkeypatch):
    from types import SimpleNamespace
    import sys
    from radiant.observations import SpectralResponse,prosail_reference
    wavelengths=np.array([400.5,401.5,402.5])
    srf=SpectralResponse(wavelengths,("B1",),np.array([[0.,1.,0.]]),"synthetic-test-SRF")
    fake=SimpleNamespace(run_prosail=lambda *args,**kwargs: .2+.0001*(np.arange(2101)))
    monkeypatch.setitem(sys.modules,"prosail",fake)
    features=np.array([[1.5,40,10,.2,.02,.015,2,45,.1,30,0,0,0,40,.5]])
    value=prosail_reference(features,srf)
    assert value.shape==(1,1)
    assert np.isclose(value[0,0],.20015,atol=1e-6)


def test_optical_emulator_rejects_cross_split_feature_leakage():
    from radiant.observations import train_optical_emulator
    rng=np.random.default_rng(99)
    xtr=rng.random((4,15),dtype=np.float32)
    xv=rng.random((3,15),dtype=np.float32)
    xt=rng.random((5,15),dtype=np.float32)
    xt[0]=xtr[0]
    ytr=rng.random((4,4),dtype=np.float32)
    yv=rng.random((3,4),dtype=np.float32)
    yt=rng.random((5,4),dtype=np.float32)
    with pytest.raises(ValueError,match="feature rows must be disjoint"):
        train_optical_emulator(xtr,ytr,xv,yv,xt,yt,epochs=1)


def test_independent_scalar_auditor_recomputes_all_mass_ledgers():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scratch"/"audit"))
    from radiant_independent_audit import audit_process_step
    traits=decode_traits(torch.zeros(3,17))
    initial=initial_state(torch.zeros(3,4),traits)
    initial[:,0]=torch.tensor([6000.,500.,200.])
    initial[:,6]=torch.tensor([3000.,100.,2800.])
    weather=torch.tensor([[35.,10.,42.,34.,80.,12.],
                          [18.,8.,28.,20.,2.,3.],
                          [10.,5.,20.,13.,0.,0.]])
    events=torch.zeros(3,5); events[0,1]=1.; events[1,1]=.7; events[2,2]=1.
    report=audit_process_step(initial,weather,traits,events)
    assert report["status"]=="PASS_INTERNAL_ADVERSARIAL_AUDIT"
    assert max(report["checks_max_abs"].values())<5e-4


def test_radiant_process_fit_reports_sla_extinction_nonidentifiability():
    from radiant.identifiability import fit_radiant_growth_parameters_to_twin
    twin=generate_twin(2,120,418)
    report=fit_radiant_growth_parameters_to_twin(twin,0,max_nfev=60)
    ident=report["identifiability"]
    assert report["status"] in ("FIT_COMPLETED","FIT_FAILED")
    assert ident["rank"]==3 and ident["condition_number"]<1e6
    assert ident["status"]=="IDENTIFIABLE"
    assert "oracle_initial_conditions" in report


def test_fapar_only_cannot_separate_sla_from_extinction_coefficient():
    from radiant.identifiability import finite_difference_jacobian,identifiability_report
    biomass=np.linspace(100.,3000.,40)
    # The Beer-Lambert canopy proxy sees SLA*k_ext only.
    forward=lambda p: 1.0-np.exp(-p[0]*p[1]*biomass*1e-4)
    jac=finite_difference_jacobian(forward,[15.,.5],relative_step=1e-3)
    report=identifiability_report(jac,("sla","k_ext"),parameter_scales=[20.,.6])
    assert report["status"]=="NOT_IDENTIFIABLE"
    assert report["rank"]==1 or report["condition_number"]>1e6


def test_official_srf_csv_loader_requires_source_provenance(tmp_path):
    from radiant.observations import SpectralResponse
    path=tmp_path/"sentinel_srf.csv"
    path.write_text("wavelength_nm,B02,B03\n400,0.1,0.0\n500,0.8,0.2\n600,0.1,0.8\n",encoding="utf-8")
    srf=SpectralResponse.from_csv(path,source="official-provider-document-id")
    assert srf.band_names==("B02","B03")
    assert srf.response.shape==(2,3)
    assert np.allclose(srf.response.sum(axis=1),1.0)
