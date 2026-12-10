"""Leakage checks, locked split manifest, paired metrics and real-data preflight."""
from __future__ import annotations
from dataclasses import dataclass,asdict
import hashlib,json
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class RadiantSplit:
    train_indices:tuple[int,...]
    validation_indices:tuple[int,...]
    calibration_indices:tuple[int,...]
    test_indices:tuple[int,...]
    train_groups:tuple[str,...]
    validation_groups:tuple[str,...]
    calibration_groups:tuple[str,...]
    test_groups:tuple[str,...]
    train_years:tuple[int,...]=(2020,2021,2022,2023)
    validation_years:tuple[int,...]=(2024,)
    test_years:tuple[int,...]=(2025,)
    spatial_holdout_id:str|None=None
    owner_authorized:bool=False
    protocol_version:str="radiant-split-0.1"
    def validate(self):
        sets=[set(self.train_indices),set(self.validation_indices),set(self.calibration_indices),set(self.test_indices)]
        if any(not s for s in sets): raise ValueError("all split partitions, including calibration, must be non-empty")
        for i in range(len(sets)):
            for j in range(i):
                if sets[i]&sets[j]: raise ValueError("row index leakage between split partitions")
        groups=[set(self.train_groups),set(self.validation_groups),set(self.calibration_groups),set(self.test_groups)]
        for i in range(len(groups)):
            for j in range(i):
                if groups[i]&groups[j]: raise ValueError("farm/group leakage between partitions")
        years=[set(self.train_years),set(self.validation_years),set(self.test_years)]
        if years[0]&years[1] or years[0]&years[2] or years[1]&years[2]: raise ValueError("temporal year leakage")
        if not self.owner_authorized: raise ValueError("locked real split requires owner authorization")
        return self
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()


def regression_metrics(y,pred,mask=None):
    y=np.asarray(y,float); p=np.asarray(pred,float)
    ok=np.isfinite(y)&np.isfinite(p)
    if mask is not None: ok &= np.asarray(mask,bool)
    if not ok.any(): return {"n":0,"MAE":None,"RMSE":None,"R2":None}
    e=p[ok]-y[ok]; var=float(np.sum((y[ok]-y[ok].mean())**2))
    return {"n":int(ok.sum()),"MAE":float(np.mean(np.abs(e))),"RMSE":float(np.sqrt(np.mean(e**2))),
            "R2":float(1-np.sum(e**2)/var) if var>0 else None}


def paired_cluster_bootstrap(y,pred,baseline,groups,*,n_boot=2000,seed=0):
    """Paired MAE improvement (baseline MAE - model MAE), resampling farms as clusters."""
    y=np.asarray(y,float); p=np.asarray(pred,float); b=np.asarray(baseline,float); g=np.asarray(groups).astype(str)
    ok=np.isfinite(y)&np.isfinite(p)&np.isfinite(b)
    y,p,b,g=y[ok],p[ok],b[ok],g[ok]; uniq=np.unique(g)
    if len(uniq)<2: raise ValueError("cluster bootstrap requires at least two held-out groups")
    delta=np.abs(b-y)-np.abs(p-y); point=float(delta.mean()); rng=np.random.default_rng(seed)
    means=[]
    for _ in range(n_boot):
        sampled=rng.choice(uniq,size=len(uniq),replace=True)
        vals=np.concatenate([delta[g==u] for u in sampled])
        means.append(float(vals.mean()))
    return {"delta_MAE_baseline_minus_model":point,"CI95":[float(np.quantile(means,.025)),float(np.quantile(means,.975))],
            "n_groups":int(len(uniq)),"n":int(len(y)),"seed":int(seed)}


def real_data_preflight(required_paths,expected_hashes=None):
    """Return BLOCKED unless all files and hashes are available; never emits scores."""
    missing=[str(p) for p in required_paths if not Path(p).exists()]
    mismatch=[]
    for p,expected in (expected_hashes or {}).items():
        path=Path(p)
        if not path.exists(): continue
        if path.is_file():
            h=hashlib.sha256(path.read_bytes()).hexdigest()
            if h!=expected: mismatch.append(str(path))
    if missing or mismatch:
        return {"status":"BLOCKED","missing_inputs":missing,"hash_mismatch":mismatch,
                "metrics_written":False,"reason":"approved real inputs/provenance are incomplete"}
    return {"status":"READY_FOR_OWNER_AUTHORIZATION","missing_inputs":[],"hash_mismatch":[],
            "metrics_written":False,"reason":"preflight only; split approval and run authorization still required"}


def write_blocked_report(out_dir,preflight):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    p=out/"real_evaluation_status.json"; p.write_text(json.dumps(preflight,indent=2))
    (out/"real_evaluation_status.md").write_text("# RADIANT real-data evaluation\n\n**Status: " +
        str(preflight.get("status","BLOCKED")) + "**\n\n"
        "No real-data metric was computed or written. Missing inputs: " + ", ".join(preflight.get("missing_inputs",[])) +
        ". Hash mismatches: " + ", ".join(preflight.get("hash_mismatch",[])) + ".\n")
    return p
