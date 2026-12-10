import json
from pathlib import Path

import numpy as np
import torch

from synthetic_experiment.simulator import SimConfig, generate_dataset, OBS_NAMES
from synthetic_experiment.models import (build_features, ssm_local_trend,
                                         _physics_residual)
from synthetic_experiment.experiment import run_experiment


def test_simulator_is_seed_reproducible_and_truth_separate():
    cfg=SimConfig(n_farms=7,n_days=90,seed=31,split="train")
    a=generate_dataset(cfg); b=generate_dataset(cfg)
    for key in a["inputs"]: np.testing.assert_array_equal(a["inputs"][key],b["inputs"][key])
    for key in a["truth"]: np.testing.assert_array_equal(a["truth"][key],b["truth"][key])
    assert set(a["inputs"])=={"weather","observations","observation_mask"}
    assert "stress" not in a["inputs"] and "scenario" not in a["inputs"]
    assert np.all(a["truth"]["canopy_relative"]>=0) and np.all(a["truth"]["canopy_relative"]<=1)
    assert np.all(a["truth"]["apar_mj"]>=0)


def test_irregular_multisensor_masks_and_causal_feature_shift():
    ds=generate_dataset(SimConfig(n_farms=7,n_days=100,seed=17,split="train",cloud_probability=.35))
    obs=ds["inputs"]["observations"]; mask=ds["inputs"]["observation_mask"]
    assert np.array_equal(mask,np.isfinite(obs))
    for channel in range(len(OBS_NAMES)):
        assert np.any(mask[:,:,channel])
    feat=build_features(ds)
    farm=0; t=int(np.flatnonzero(mask[farm,:,0])[0])
    changed={"inputs":{k:v.copy() for k,v in ds["inputs"].items()},"truth":ds["truth"],"metadata":ds["metadata"]}
    changed["inputs"]["observations"][farm,t,0]=.9
    later=build_features(changed)
    np.testing.assert_array_equal(feat["x"][farm,t],later["x"][farm,t])
    assert not np.array_equal(feat["x"][farm,min(t+1,99)],later["x"][farm,min(t+1,99)])


def test_ood_scenario_only_in_test_split_and_splits_are_disjoint():
    tr=generate_dataset(SimConfig(n_farms=7,n_days=90,seed=2,split="train"))
    te=generate_dataset(SimConfig(n_farms=8,n_days=90,seed=2,split="test"))
    assert "novel_suppression" not in {m["scenario"] for m in tr["metadata"]}
    assert "novel_suppression" in {m["scenario"] for m in te["metadata"]}
    assert not ({m["farm_id"] for m in tr["metadata"]}&{m["farm_id"] for m in te["metadata"]})


def test_kalman_forecast_is_causal_to_current_observation():
    ds=generate_dataset(SimConfig(n_farms=7,n_days=90,seed=19,split="train"))
    x=build_features(ds); obs=ds["inputs"]["observations"]
    idx=np.flatnonzero(ds["inputs"]["observation_mask"][0,:,0] & (np.arange(90)<89))
    t=int(idx[1])
    altered={"inputs":{k:v.copy() for k,v in ds["inputs"].items()},"truth":ds["truth"],"metadata":ds["metadata"]}
    altered["inputs"]["observations"][0,t,0]=min(.99,float(obs[0,t,0])+.25)
    a=ssm_local_trend(x["proxy"] if False else {**x,"proxy":x["proxy"].copy()})
    xb=build_features(altered)
    b=ssm_local_trend(xb)
    assert a["forecast"][0,t]==b["forecast"][0,t]
    assert a["filtered"][0,t]!=b["filtered"][0,t]


def test_physics_transition_residual_is_finite_and_detects_large_jumps():
    weather=torch.zeros((1,3,5)); weather[:,:,0]=28.; weather[:,:,1]=20.; weather[:,:,4]=1200.
    water_factor=torch.ones((1,3))
    plausible=torch.tensor([[.2,.204,.208]])
    jump=torch.tensor([[.2,.9,.9]])
    reset=torch.tensor([[.8,.1,.1]])
    l_phys=_physics_residual(plausible,water_factor,weather).item()
    l_jump=_physics_residual(jump,water_factor,weather).item()
    l_reset=_physics_residual(reset,water_factor,weather).item()
    assert np.isfinite([l_phys,l_jump,l_reset]).all()
    assert l_jump>l_phys
    # Robust residual contains a reset, but does not label it as water stress.
    assert l_reset>0


def test_end_to_end_pipeline_writes_reproducible_artifacts(tmp_path):
    out=tmp_path/"e2e"
    result=run_experiment(output_dir=out,seed=9,train_farms=7,val_farms=7,
        test_farms=9,n_days=75,epochs=2,label_fraction=.15,ablation_suite=False)
    required=["config.json","run_manifest.json","metrics.json","training_log.json",
              "predictions.npz","research_report.md","trajectory_example.png",
              "model_comparison.png","datasets/train/inputs.npz",
              "datasets/train/ground_truth.npz","checkpoints/gru/model.pt",
              "checkpoints/hybrid_physics/model.pt"]
    for path in required: assert (out/path).exists(),path
    manifest=json.loads((out/"run_manifest.json").read_text())
    assert manifest["farm_splits_disjoint"] is True and manifest["labels_in_inputs"] is False
    assert result["runtime_seconds"]>0
    metrics=json.loads((out/"metrics.json").read_text())
    assert "hybrid_physics" in metrics and "ssm_local_trend" in metrics
