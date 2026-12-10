"""Causal/forecast and locked held-out evaluation for isolated RADIANT runs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from .evaluation import regression_metrics,paired_cluster_bootstrap,real_data_preflight,write_blocked_report


def evaluate_forecast(model,batch,truth,*,origin_index,training_groups,heldout_groups,
                      horizons=(7,14,30),label_provenance=None):
    """Forecast unseen days from observations at/before origin; no teacher forcing."""
    if origin_index<0 or origin_index>=batch.weather.shape[1]-1: raise ValueError("forecast origin outside forcing horizon")
    train_groups=set(map(str,training_groups)); test_groups=set(map(str,heldout_groups))
    if not train_groups or not test_groups or train_groups & test_groups:
        raise ValueError("forecast evaluation requires non-empty disjoint training/held-out groups")
    if label_provenance is None or not label_provenance.get("independent",False):
        raise ValueError("forecast labels require explicit independent provenance")
    if str(label_provenance.get("source","")).upper() in {"METRIC","ETADAILY"}:
        raise ValueError("METRIC/ETaDaily are not independent ET truth")
    # Mask post-origin observations at inference; the model's daily rollout continues under forcing.
    from dataclasses import replace
    visible=np.asarray(batch.token_mask,bool).copy(); visible &= np.asarray(batch.day_index)<=origin_index
    forecast_batch=replace(batch,token_mask=visible)
    model.eval()
    with torch.no_grad(): out=model(forecast_batch)
    results={}
    for h in horizons:
        t=origin_index+int(h)
        if t>=batch.weather.shape[1]: continue
        if "biomass" in truth:
            pred=float(out.states[:,t,0].mean()); actual=float(np.asarray(truth["biomass"])[...,t].mean())
            results[f"biomass_day_{t}"]={"prediction":pred,"truth":actual,"metrics":regression_metrics([actual],[pred])}
        if "soil_water" in truth:
            pred=float(out.states[:,t,2].mean()); actual=float(np.asarray(truth["soil_water"])[...,t].mean())
            results[f"soil_water_day_{t}"]={"prediction":pred,"truth":actual,"metrics":regression_metrics([actual],[pred])}
    return {"origin_index":int(origin_index),"training_groups":sorted(train_groups),"heldout_groups":sorted(test_groups),
            "horizons":results,"label_provenance":label_provenance,
            "claim":"forecast evaluation only; synthetic truth is simulator truth"}


def evaluate_real_holdout(*,preflight,owner_authorized,split,baseline_metrics,model_metrics,
                          y,pred,baseline,groups,out_dir,seed=0):
    """Guarded report: accepts only pre-approved holdout artifacts and computes paired evidence."""
    if preflight.get("status")!="READY_FOR_OWNER_AUTHORIZATION":
        return write_blocked_report(out_dir,preflight)
    if not owner_authorized: raise PermissionError("owner approval required before any test labels are opened")
    split.validate()
    if not getattr(split,"owner_authorized",False): raise PermissionError("locked split lacks owner authorization")
    # Metric content must be generated from supplied locked arrays; provided metric args are identifiers only.
    result={"status":"EVALUATED","split_sha256":split.sha256(),"seed":int(seed),
      "model":regression_metrics(y,pred),"baseline":regression_metrics(y,baseline),
      "paired_cluster_bootstrap":paired_cluster_bootstrap(y,pred,baseline,groups,seed=seed),
      "baseline_id":baseline_metrics,"model_id":model_metrics,
      "acceptance":{"measurable_improvement":False,"reason":"requires positive preregistered threshold and CI lower bound"},
      "note":"evaluation result is not acceptance until owner thresholds and preregistered gates are attached"}
    Path(out_dir).mkdir(parents=True,exist_ok=True)
    (Path(out_dir)/"real_holdout_metrics.json").write_text(json.dumps(result,indent=2))
    return result
