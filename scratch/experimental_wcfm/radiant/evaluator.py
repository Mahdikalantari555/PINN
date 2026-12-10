"""Causal/forecast and locked held-out evaluation for isolated RADIANT runs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from .evaluation import regression_metrics,paired_cluster_bootstrap,real_data_preflight,write_blocked_report


def evaluate_forecast(model,batch,truth,*,origin_index,training_groups,heldout_groups,
                      horizons=(7,14,30),label_provenance=None):
    """Forecast held-out groups from observations at/before origin; never score training groups.

    `batch.group_id` must identify one stable farm/block group per sequence.
    Truth arrays are [B,D]. The state contract is B at index 0 and root-zone
    volumetric water content (theta_root) at index 3; index 2 is canopy Cw.
    """
    if origin_index<0 or origin_index>=batch.weather.shape[1]-1:
        raise ValueError("forecast origin outside forcing horizon")
    train_groups=set(map(str,training_groups)); test_groups=set(map(str,heldout_groups))
    if not train_groups or not test_groups or train_groups & test_groups:
        raise ValueError("forecast evaluation requires non-empty disjoint training/held-out groups")
    if batch.group_id is None:
        raise ValueError("forecast evaluation requires stable batch.group_id values")
    group_ids=np.asarray(batch.group_id).astype(str).reshape(-1)
    if group_ids.shape[0]!=batch.reflectance.shape[0]:
        raise ValueError("group_id must align with batch sequences")
    unknown=set(group_ids)-train_groups-test_groups
    if unknown:
        raise ValueError(f"unregistered groups in forecast batch: {sorted(unknown)}")
    selected=np.flatnonzero(np.isin(group_ids,list(test_groups)))
    if selected.size==0 or set(group_ids[selected])!=test_groups:
        raise ValueError("every declared held-out group must be represented in the evaluation batch")
    if label_provenance is None or not label_provenance.get("independent",False):
        raise ValueError("forecast labels require explicit independent provenance")
    if str(label_provenance.get("source","")).upper() in {"METRIC","ETADAILY"}:
        raise ValueError("METRIC/ETaDaily are not independent ET truth")
    from dataclasses import replace
    visible=np.asarray(batch.token_mask,bool).copy()
    visible &= np.asarray(batch.day_index)<=origin_index
    forecast_batch=replace(batch,token_mask=visible)
    model.eval()
    with torch.no_grad():
        out=model(forecast_batch)
    states=out.states.detach().cpu().numpy() if hasattr(out.states,"detach") else np.asarray(out.states)
    results={}
    for h in horizons:
        t=origin_index+int(h)
        if int(h)<1:
            raise ValueError("forecast horizons must be positive")
        if t>=states.shape[1]:
            continue
        row={}
        if "biomass" in truth:
            actual=np.asarray(truth["biomass"],float)
            if actual.shape!=states.shape[:2]:
                raise ValueError("biomass truth must align with [batch, daily time]")
            row["biomass"]=regression_metrics(actual[selected,t],states[selected,t,0])
        if "soil_water" in truth:
            actual=np.asarray(truth["soil_water"],float)
            if actual.shape!=states.shape[:2]:
                raise ValueError("soil_water truth must align with [batch, daily time]")
            row["soil_water"]=regression_metrics(actual[selected,t],states[selected,t,3])
        if row:
            results[f"day_{t}"]={"horizon_days":int(h),"heldout_groups":sorted(test_groups),
                                "n_sequences":int(selected.size),"metrics":row}
    return {"origin_index":int(origin_index),"training_groups":sorted(train_groups),
            "heldout_groups":sorted(test_groups),"horizons":results,
            "label_provenance":label_provenance,
            "claim":"forecast evaluation only; truth provenance controls the evidence level"}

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
