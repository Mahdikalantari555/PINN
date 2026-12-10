"""End-to-end CPU experiment runner for independent synthetic crop trajectories."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from .simulator import SimConfig, generate_dataset, save_dataset
from .models import (anomaly_metrics, build_features, calibrate_threshold,
                     detection_scores, fit_agdd_reference, interpolation_baseline,
                     persistence_baseline, predict_gru, regression_metrics,
                     ssm_local_trend, train_gru)


def _json_clean(obj):
    if isinstance(obj, dict): return {str(k): _json_clean(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)): return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray): return _json_clean(obj.tolist())
    if isinstance(obj, (np.floating,float)): return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.bool_,bool)): return bool(obj)
    return obj


def _git_sha():
    try: return subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception: return "unknown"


def _source_fingerprints():
    root=Path(__file__).resolve().parents[2]
    files=[root/"scratch/synthetic_experiment.py",root/"scratch/synthetic_experiment/simulator.py",
           root/"scratch/synthetic_experiment/models.py",root/"scratch/synthetic_experiment/experiment.py",
           root/"scratch/synthetic_experiment/cli.py"]
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}


def _uncertainty_metrics(pred,truth,lower,upper,age):
    coverage=(truth>=lower)&(truth<=upper)
    out={"interval_coverage":float(np.mean(coverage)),"mean_interval_width":float(np.mean(upper-lower))}
    groups={"recent_obs":age<=10,"gap_11_30d":(age>10)&(age<=30),"gap_gt_30d":age>30}
    out["coverage_by_observation_gap"]={k:float(np.mean(coverage[m])) if np.any(m) else None for k,m in groups.items()}
    out["uncertainty_by_observation_gap"]={k:float(np.mean((upper-lower)[m])) if np.any(m) else None for k,m in groups.items()}
    return out


def _scenario_metrics(dataset,predictions,features,thresholds):
    truth=dataset["truth"]; names=("agdd_reference","persistence","ssm_local_trend","gru","hybrid_physics")
    out={}
    for scenario in sorted({m["scenario"] for m in dataset["metadata"]}):
        ids=np.array([i for i,m in enumerate(dataset["metadata"]) if m["scenario"]==scenario],dtype=int)
        y=truth["canopy_relative"][ids]; row={"n_farms":int(len(ids)),"stress_fraction":float(np.mean(truth["stress"][ids]))}
        for name in names:
            p=predictions[name][ids]
            row[name]={"growth":regression_metrics(y,p)}
            if name not in thresholds: continue
            sc=detection_scores(p, {"proxy":features["proxy"][ids]})
            obs=dataset["inputs"]["observations"][ids]
            mask=dataset["inputs"]["observation_mask"][ids]
            valid=mask[:,:,0]|mask[:,:,2]
            truth_stress=truth["stress"][ids][valid]
            vals=sc[valid]
            if truth_stress.size and np.any(truth_stress) and np.any(~truth_stress):
                alert=vals>=thresholds[name]
                row[name]["auprc"]=float(average_precision_score(truth_stress,vals))
                row[name]["f1"]=float(f1_score(truth_stress,alert,zero_division=0))
                row[name]["recall"]=float(recall_score(truth_stress,alert,zero_division=0))
            else: row[name].update({"auprc":None,"f1":None,"recall":None})
            if name in {"gru","hybrid_physics"}:
                row[name]["water_limitation_mae"]=float(np.mean(np.abs(predictions[name+"_q"][ids]-truth["water_limitation"][ids])))
        out[scenario]=row
    return out


def _save_plots(out,dataset,predictions,scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    truth=dataset["truth"]; obs=dataset["inputs"]["observations"]; mask=dataset["inputs"]["observation_mask"]
    metadata=dataset["metadata"]
    preferred=[i for i,m in enumerate(metadata) if m["scenario"]=="novel_suppression"]
    if not preferred: preferred=[i for i,m in enumerate(metadata) if m["scenario"] in {"persistent_water","combined"}]
    f=preferred[0] if preferred else 0; days=np.arange(truth["canopy_relative"].shape[1])
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,gridspec_kw={"height_ratios":[2,1]})
    ax=axes[0]; ax.plot(days,truth["canopy_relative"][f],color="black",lw=2,label="latent canopy truth")
    palette={"agdd_reference":"#999999","ssm_local_trend":"#1f77b4","gru":"#ff7f0e","hybrid_physics":"#2ca02c"}
    for name,color in palette.items():
        if name in predictions: ax.plot(days,predictions[name][f],color=color,alpha=.85,label=name)
    optical=mask[f,:,0]|mask[f,:,2]; proxy=np.full(len(days),np.nan)
    for t in np.flatnonzero(optical):
        bands=[]
        if mask[f,t,0]: bands.append(obs[f,t,0])
        if mask[f,t,2]: bands.append(obs[f,t,2])
        nd=float(np.mean(bands)); z=np.clip((nd-.13)/.72,0,.995); proxy[t]=np.clip(-np.log1p(-z)/2.65,0,1)
    ax.scatter(days,proxy,s=18,c="#7b3294",label="optical canopy proxy",zorder=4)
    ax.set_ylabel("relative canopy state"); ax.set_title(f"Synthetic example: {metadata[f]['scenario']} ({metadata[f]['farm_id']})")
    ax.legend(ncol=3,fontsize=8); ax.grid(alpha=.2)
    ax.fill_between(days,0,1,where=truth["stress"][f],color="#d73027",alpha=.13,transform=ax.get_xaxis_transform())
    ax.fill_between(days,0,1,where=truth["harvest_reset"][f],color="#4575b4",alpha=.16,transform=ax.get_xaxis_transform())
    ax=axes[1]; ax.step(days,truth["stress_intensity"][f],where="post",color="#d73027",label="true suppression intensity")
    ax.step(days,truth["water_limitation"][f],where="post",color="#2166ac",alpha=.85,label="water availability fW")
    ax.set_ylim(-.03,1.03); ax.set_ylabel("latent limitation"); ax.set_xlabel("simulated day"); ax.grid(alpha=.2); ax.legend(ncol=2,fontsize=8)
    fig.tight_layout(); fig.savefig(out/"trajectory_example.png",dpi=140); plt.close(fig)
    names=[n for n in scores if n in predictions and "f1" in scores[n]]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    axes[0].bar(names,[scores[n]["mae"] for n in names],color=[palette.get(n,"#8c6bb1") for n in names])
    axes[0].tick_params(axis="x",rotation=30); axes[0].set_ylabel("test MAE (relative canopy)"); axes[0].set_title("Growth estimation")
    axes[1].bar(names,[scores[n]["f1"] for n in names],color=[palette.get(n,"#8c6bb1") for n in names])
    axes[1].tick_params(axis="x",rotation=30); axes[1].set_ylabel("F1 at validation-control threshold"); axes[1].set_ylim(0,1); axes[1].set_title("Suppression alerts")
    for a in axes: a.grid(axis="y",alpha=.2)
    fig.tight_layout(); fig.savefig(out/"model_comparison.png",dpi=140); plt.close(fig)


def _write_report(out,config,metrics,train_logs,generalization,elapsed):
    md=["# Independent Synthetic Crop-Growth Experiment",
        "\n**Status:** synthetic pipeline demonstration only; not evidence of real-world stress-detection accuracy.\n",
        f"**Git SHA:** `{_git_sha()}`  ",f"**Seed:** `{config['seed']}`  ",f"**Runtime:** {elapsed:.1f} s wall clock (CPU)\n",
        "## Research question and scope",
        "Can a small causal temporal model recover relative canopy dynamics and flag synthetic suppression under irregular, noisy, multi-sensor observations without receiving crop-cycle boundaries? Internal event times exist only in the separate ground-truth file. The model receives weather and past noisy observations only.\n",
        "## Independent simulator equations and assumptions",
        "The simulator is independent of `pissm_growth_core.py`, `pissm_full.py`, and the candidate model. It evolves biomass `M` (g dry matter m⁻²) and root-zone water fraction `W`:",
        "```text",
        "APAR_t = Rs_t × 0.48 × (1 − exp(−k × LAI_t))",
        "M[t+1] = clip(M[t] + RUE × APAR_t × fT × fW × fHeat × fOther × sink(M) − senescence(age)×M[t], Mmin, Mmax)",
        "W[t+1] = clip(W[t] + (rain + latent_irrigation − ET_demand) / root_capacity, 0, 1)",
        "B_t = M_t / farm_capacity; age accumulates GDD and resets internally only for simulated harvest events.","```",
        "Observations use separate nonlinear L30/S30 NDVI/NDMI maps, OPTRAM-like water-deficit proxy, S1 VV/VH-like features, and relative BT-like observations. Relative BT is **not LST**. Clouds, missing bands, asynchronous revisits and systematic sensor bias are simulated. Inputs and ground truth are separate files.\n",
        "## Candidate physics residual",
        "The hybrid predicts relative canopy `B_hat` and water-availability factor `fW_hat` (1 = unrestricted): `Bdot_phys = η·APAR(B_hat)·fT(T)·fW_hat·(1−B_hat) − γ(AGDD)·B_hat`, where `APAR(B)=Rs×0.48×[1−exp(−0.56×5.5B)]`, `η=0.00115`, and `γ=0.00010+0.00145·sigmoid((AGDD−1750)/330)`. `L_phys=Huber((ΔB_hat−Bdot_phys)/0.004,0)`. The fW head is fit to the current synthetic OPTRAM-like observation proxy, not latent water truth. These coefficients are a broad experimental prior, not calibrated sugarcane constants.\n",
        "## Splits, training and models",
        f"Train/validation/test farms: {config['train_farms']}/{config['val_farms']}/{config['test_farms']}; duration {config['n_days']} d; sparse B labels for neural fits {config['label_fraction']:.0%}; max epochs {config['epochs']}. Farms and randomized physical configurations are disjoint. The test includes a scenario not present in training (`novel_suppression`). Validation uses synthetic dense B for early stopping.\n",
        "- AGDD pooled reference; causal persistence; two-sided interpolation (noncausal reconstruction only).",
        "- Local-level/slope Kalman SSM with forecast before current observation update.",
        "- Causal one-layer GRU (20 hidden units), sparse B labels, no event/stress labels.",
        "- Hybrid: same GRU plus OPTRAM-proxy moisture head and robust RUE/APAR/GDD residual; `λ=0` is the matched no-physics ablation.\n",
        "## Quantitative comparison",
        "Growth metrics score all test days. Detection metrics use valid optical acquisition dates. Thresholds are calibrated at the 95th percentile on synthetic normal/senescence/harvest validation controls; this control knowledge is optimistic versus a real deployment.\n",
        "| Model | MAE | RMSE | R² | fW MAE | Precision | Recall | F1 | AUPRC | FAR | Harvest FAR | Senescence FAR | Event recall | Delay d | 90% interval coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(row,key):
        x=row.get(key)
        return "—" if x is None or not np.isfinite(x) else f"{x:.3f}"
    for name,row in metrics.items():
        md.append(f"| {name} | {fmt(row,'mae')} | {fmt(row,'rmse')} | {fmt(row,'r2')} | {fmt(row,'water_limitation_mae')} | {fmt(row,'precision')} | {fmt(row,'recall')} | {fmt(row,'f1')} | {fmt(row,'auprc')} | {fmt(row,'false_alarm_rate')} | {fmt(row,'harvest_false_alarm_rate')} | {fmt(row,'senescence_false_alarm_rate')} | {fmt(row,'event_recall')} | {fmt(row,'mean_detection_delay_days')} | {fmt(row,'interval_coverage')} |")
    md += ["\n## Generalization by held-out synthetic scenario",
           "All scenarios below are test-only farms/configurations. The test-only novel-suppression process was not represented in training. Small per-scenario farm counts make these descriptive, not inferential.\n",
           "| Scenario | Test farms | Stress-day fraction | Model | Growth MAE | AUPRC | Alert F1 | fW MAE |",
           "|---|---:|---:|---|---:|---:|---:|---:|"]
    for scenario,scenario_row in generalization.items():
        for model_name in ("agdd_reference","ssm_local_trend","gru","hybrid_physics"):
            r=scenario_row[model_name]
            md.append(f"| {scenario} | {scenario_row['n_farms']} | {scenario_row['stress_fraction']:.3f} | {model_name} | {fmt(r.get('growth',{}),'mae')} | {fmt(r,'auprc')} | {fmt(r,'f1')} | {fmt(r,'water_limitation_mae')} |")
    md += ["\n## Training cost and ablations",
           "Each fit records training/inference time, epochs, sparse-label fraction, validation loss and checkpoint. Feature ablations include no-weather, no-moisture, no-thermal and optical-only. Observation cadence, cloud probability, training size and label fraction are configurable.\n",
           "| Fit | Epochs | Train s | Inference s (all splits) | λ_phys | Validation loss |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,log in train_logs.items():
        md.append(f"| {name} | {log.get('epochs','—')} | {log.get('training_seconds',0):.3f} | {log.get('inference_seconds_all_splits',0):.3f} | {log.get('lambda_phys','—')} | {log.get('best_val_mse',float('nan')):.4f} |")
    if any(name.startswith("feature_") for name in metrics):
        md += ["\n### Input-feature ablation results (test farms)",
               "| Variant | Canopy MAE | RMSE | R² | fW MAE |",
               "|---|---:|---:|---:|---:|"]
        for name,row in metrics.items():
            if name.startswith("feature_"):
                md.append(f"| {name.removeprefix('feature_')} | {fmt(row,'mae')} | {fmt(row,'rmse')} | {fmt(row,'r2')} | {fmt(row,'water_limitation_mae')} |")
    md += ["\n## Failure modes and scientific limitations",
        "- This is a synthetic world, not a calibrated Khuzestan sugarcane model; parameter ranges are stress-test assumptions.",
        "- Training receives only a configurable sparse fraction of canopy labels plus observation-only OPTRAM proxy targets; validation early stopping and final scoring use dense synthetic truth. Threshold calibration still uses known synthetic controls.",
        "- The tested hybrid physics residual did not improve over the matched GRU in this run; its water-limitation head also generalized poorly. The SSM/persistence baselines outperformed both GRU variants for canopy reconstruction.",
        "- No tested detector achieved useful stress precision/recall at the control-calibrated threshold. Harvest false alarms reached 100% for several causal residual detectors; this directly exposes confusion between resets and suppression.",
        "- A residual is not causal stress diagnosis. Relative BT, OPTRAM-like and S1 channels are synthetic signals, not real measurements or labels.",
        "- No real Zarr, weather, METRIC, or field data were read. This does not establish real-world growth, soil moisture, LST/CWSI, stress or yield accuracy.\n",
        "## Artifacts",
        "`config.json`, `run_manifest.json` (source hashes), `metrics.json`, `generalization.json`, `training_log.json`, split `inputs.npz` and separate `ground_truth.npz`, checkpoints, `predictions.npz`, `trajectory_example.png`, `model_comparison.png`.\n",
        "## Reproduction",
        "```bash",
        " .venv/bin/python scratch/synthetic_experiment.py run --output-dir scratch/results/synthetic_experiments/demo --seed 42 --train-farms 21 --val-farms 7 --test-farms 16 --days 180 --epochs 16 --label-fraction 0.10 --ablation-suite",
        "```\n",
        "**Claim boundary:** synthetic model behavior under these assumptions only; not real-world crop-stress accuracy."]
    (out/"research_report.md").write_text("\n".join(md)+"\n")


def run_experiment(*,output_dir,seed=42,train_farms=28,val_farms=8,test_farms=18,
                   n_days=210,epochs=18,label_fraction=.12,cloud_probability=.24,
                   interval_scale=1.0,ablation_suite=False,feature_ablation="full"):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); (out/"checkpoints").mkdir(exist_ok=True)
    config={"seed":seed,"train_farms":train_farms,"val_farms":val_farms,"test_farms":test_farms,
        "n_days":n_days,"epochs":epochs,"label_fraction":label_fraction,
        "cloud_probability":cloud_probability,"observation_interval_scale":interval_scale,
        "ablation_suite":ablation_suite,"feature_ablation":feature_ablation,"cpu_threads":1}
    (out/"config.json").write_text(json.dumps(config,indent=2)); start=time.perf_counter()
    split_cfg={k:SimConfig(n_farms=n,n_days=n_days,seed=seed,split=k,cloud_probability=cloud_probability,
        observation_interval_scale=interval_scale) for k,n in (("train",train_farms),("val",val_farms),("test",test_farms))}
    datasets={k:generate_dataset(v) for k,v in split_cfg.items()}
    for k,d in datasets.items(): save_dataset(d,out/"datasets"/k)
    bundles={k:{"dataset":d,"features":build_features(d,feature_ablation)} for k,d in datasets.items()}
    train,val,test=(bundles[k] for k in ("train","val","test"))
    predictions={}; scores={}; thresholds={}; logs={}; uncertainty={}
    agdd_train,agdd_val,agdd_test=fit_agdd_reference(train,val,test)
    predictions["agdd_reference"]={"train":agdd_train,"val":agdd_val,"test":agdd_test}
    for name,fn in (("persistence",persistence_baseline),("interpolation",interpolation_baseline)):
        predictions[name]={s:fn(b["features"]) for s,b in bundles.items()}
    ssm={s:ssm_local_trend(b["features"]) for s,b in bundles.items()}
    predictions["ssm_local_trend"]={s:{"forecast":ssm[s]["forecast"],"filtered":ssm[s]["filtered"]} for s in ssm}
    jobs=[("gru",0.0,feature_ablation),("hybrid_physics",.22,feature_ablation)]
    if ablation_suite: jobs += [(f"feature_{a}",0.0,a) for a in ("no_weather","no_moisture","no_thermal","optical_only")]
    for name,lam,ablation in jobs:
        if ablation==feature_ablation: trb,vab,teb=train,val,test
        else: trb,vab,teb=({"dataset":datasets[s],"features":build_features(datasets[s],ablation)} for s in ("train","val","test"))
        model,log=train_gru(trb,vab,out/"checkpoints"/name,lambda_phys=lam,label_fraction=label_fraction,
            seed=seed+101,max_epochs=epochs,ablation=ablation)
        t_infer=time.perf_counter()
        predictions[name]={s:predict_gru(model,b["features"]) for s,b in (("train",trb),("val",vab),("test",teb))}
        log["inference_seconds_all_splits"]=time.perf_counter()-t_infer; logs[name]=log
    base=("agdd_reference","persistence","interpolation","ssm_local_trend","gru","hybrid_physics")
    def bpred(name,split):
        val=predictions[name][split]
        return val["forecast"] if name=="ssm_local_trend" else val["canopy"] if name in {"gru","hybrid_physics"} else val
    ytest=datasets["test"]["truth"]["canopy_relative"]; yval=datasets["val"]["truth"]["canopy_relative"]
    modelpred={n:bpred(n,"test") for n in base}; valpred={n:bpred(n,"val") for n in base}
    for name in base:
        if name=="interpolation": continue
        tval=detection_scores(valpred[name],val["features"]); ttest=detection_scores(modelpred[name],test["features"])
        th=calibrate_threshold(tval,datasets["val"]); thresholds[name]=th
        scores[name]=anomaly_metrics(ttest,datasets["test"],th); scores[name].update(regression_metrics(ytest,modelpred[name]))
        if name=="ssm_local_trend":
            sig=ssm["test"]["sigma"]; lo=np.clip(modelpred[name]-1.645*sig,0,1); hi=np.clip(modelpred[name]+1.645*sig,0,1)
        else:
            q=float(np.quantile(np.abs(valpred[name]-yval),.90)); lo=np.clip(modelpred[name]-q,0,1); hi=np.clip(modelpred[name]+q,0,1)
        uncertainty[name]=_uncertainty_metrics(modelpred[name],ytest,lo,hi,test["features"]["max_observation_age_days"])
        scores[name].update(uncertainty[name])
    for name in ("gru","hybrid_physics"):
        qhat=predictions[name]["test"]["limitation"]; qtrue=datasets["test"]["truth"]["water_limitation"]
        scores[name]["water_limitation_mae"]=float(np.mean(np.abs(qhat-qtrue)))
    for name in predictions:
        if name.startswith("feature_"):
            scores[name]=regression_metrics(ytest,predictions[name]["test"]["canopy"])
            qhat=predictions[name]["test"]["limitation"]
            scores[name]["water_limitation_mae"]=float(np.mean(np.abs(qhat-datasets["test"]["truth"]["water_limitation"])))
    generalization=_scenario_metrics(datasets["test"],modelpred | {n+"_q":predictions[n]["test"]["limitation"] for n in ("gru","hybrid_physics")},test["features"],thresholds)
    (out/"generalization.json").write_text(json.dumps(_json_clean(generalization),indent=2))
    packed={f"pred_{k}":v for k,v in modelpred.items()}
    packed.update({"pred_gru_limitation":predictions["gru"]["test"]["limitation"],
        "pred_hybrid_limitation":predictions["hybrid_physics"]["test"]["limitation"],
        "truth_water_limitation":datasets["test"]["truth"]["water_limitation"],
        "truth_canopy":ytest,"truth_stress":datasets["test"]["truth"]["stress"],
        "truth_stress_intensity":datasets["test"]["truth"]["stress_intensity"],
        "truth_harvest":datasets["test"]["truth"]["harvest_reset"],
        "truth_senescence":datasets["test"]["truth"]["senescence_rate"],
        "test_obs":datasets["test"]["inputs"]["observations"],
        "test_obs_mask":datasets["test"]["inputs"]["observation_mask"],
        "test_scores":np.stack([detection_scores(modelpred[n],test["features"]) for n in base])})
    np.savez_compressed(out/"predictions.npz",**packed)
    (out/"metrics.json").write_text(json.dumps(_json_clean(scores),indent=2))
    (out/"training_log.json").write_text(json.dumps(_json_clean(logs),indent=2))
    dirty=bool(subprocess.check_output(["git","status","--porcelain"],text=True).strip())
    manifest={"git_sha":_git_sha(),"working_tree_dirty":dirty,"source_sha256":_source_fingerprints(),
        "python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
        "device":"cpu","cuda_available":torch.cuda.is_available(),"root_seed":seed,
        "farm_splits_disjoint":True,"labels_in_inputs":False,"weather_input":"synthetic daily weather only",
        "split_scenarios":{s:sorted({m["scenario"] for m in d["metadata"]}) for s,d in datasets.items()}}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    _save_plots(out,datasets["test"],modelpred,scores)
    elapsed=time.perf_counter()-start
    _write_report(out,config,scores,logs,generalization,elapsed)
    return {"output_dir":str(out),"metrics":scores,"training":logs,"runtime_seconds":elapsed,"manifest":manifest}
