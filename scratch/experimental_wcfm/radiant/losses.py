"""Explicit, independently switchable RADIANT objective terms."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import torch
from .data import TokenBatch
from .model import RadiantOutput
from .observations import robust_student_t_nll,mix_contamination


def masked_training_view(batch:TokenBatch,seed:int,*,mode="block",fraction=.15):
    """Mask observations without changing QA-derived cloud/shadow targets.

    Modes: random token, contiguous 15–60 day block, leave-one-sensor-out,
    within-token band masking, and 16–32 day terminal forecast holdout.
    Returns `(context_batch, target_mask)`; band mode uses [B,N,K], others [B,N].
    """
    rng=np.random.default_rng(seed); original=np.asarray(batch.token_mask,bool)
    keep=original.copy(); b,n=keep.shape; target=np.zeros_like(keep)
    if mode=="random":
        drop=(rng.random((b,n))<fraction)&original
        keep &= ~drop; target=drop
    elif mode=="block":
        day=np.asarray(batch.day_index)
        for i in range(b):
            valid=np.flatnonzero(original[i])
            if len(valid)<2: continue
            first,last=int(day[i,valid].min()),int(day[i,valid].max())
            span=int(rng.integers(15,61))
            start=int(rng.integers(first,max(first+1,last-span+2))) if last-first+1>span else first
            drop=original[i]&(day[i]>=start)&(day[i]<start+span)
            if drop.sum()==len(valid): drop[valid[0]]=False
            keep[i,drop]=False; target[i,drop]=True
    elif mode=="sensor":
        sid=np.asarray(batch.sensor_id)
        for i in range(b):
            present=np.unique(sid[i,original[i]])
            if len(present)>1:
                selected=int(rng.choice(present)); drop=original[i]&(sid[i]==selected)
                if drop.sum()<original[i].sum(): keep[i,drop]=False; target[i,drop]=True
    elif mode=="bands":
        bands=np.asarray(batch.reflectance_mask,bool); band_target=np.zeros_like(bands)
        for i in range(b):
            # Mask independently within each token and always retain at least
            # one observed band. A global sample can otherwise remove all six
            # bands from one token even while other tokens remain untouched.
            for token in np.flatnonzero(original[i]):
                valid_bands=np.flatnonzero(bands[i,token])
                if len(valid_bands)<2:
                    continue
                count=min(max(1,int(np.ceil(fraction*len(valid_bands)))),len(valid_bands)-1)
                chosen=rng.choice(valid_bands,size=count,replace=False)
                band_target[i,token,chosen]=True
        new_band_mask=bands&~band_target
        context=replace(batch,reflectance_mask=new_band_mask)
        return context,band_target
    elif mode=="future":
        day=np.asarray(batch.day_index)
        for i in range(b):
            valid=np.flatnonzero(original[i])
            if len(valid)<2: continue
            last=int(day[i,valid].max()); span=int(rng.integers(16,33)); cutoff=last-span
            drop=original[i]&(day[i]>cutoff)
            if drop.sum()==len(valid): drop[valid[-1]]=False
            keep[i,drop]=False; target[i,drop]=True
    else: raise ValueError(f"unknown masking mode {mode!r}")
    for i in range(b):
        if not keep[i].any() and original[i].any():
            restore=np.flatnonzero(target[i])[0]; keep[i,restore]=True; target[i,restore]=False
    return replace(batch,token_mask=keep),target


def _masked_mean(values,mask):
    # Invalid observations are represented by NaN in the data contract.
    # Multiplying NaN by a zero weight is still NaN, so sanitize excluded
    # entries before arithmetic rather than relying on zero weights.
    weight=mask.to(values.dtype)
    active=weight>0
    safe_values=torch.where(active,values,torch.zeros_like(values))
    return (safe_values*weight).sum()/weight.sum().clamp_min(1)


def radiant_objective(output:RadiantOutput,batch:TokenBatch,*,weights=None,target_mask=None):
    """Compute separately named losses; no target-derived METRIC/ET branch exists."""
    w={"observation":1.0,"sar":1.0,"dynamics":.0,"prior":1e-3,"events":1e-3,
       "residual":.1,"contamination":.05,"masked_observation":0.0}
    if weights: w.update(weights)
    device=output.states.device; losses={}
    if output.optical_prediction is not None:
        y=torch.as_tensor(batch.reflectance,dtype=output.states.dtype,device=device)
        band_mask=torch.as_tensor(batch.reflectance_mask,dtype=torch.bool,device=device)
        tokens=torch.as_tensor(batch.token_mask,dtype=torch.bool,device=device)
        sid=torch.as_tensor(batch.sensor_id,dtype=torch.long,device=device)
        mask=band_mask & tokens.unsqueeze(-1) & (sid!=2).unsqueeze(-1)
        if target_mask is not None:
            tm=torch.as_tensor(target_mask,dtype=torch.bool,device=device)
            if tm.ndim==2: tm=tm.unsqueeze(-1)
            mask=band_mask & tm & (sid!=2).unsqueeze(-1)
        contam=output.contamination_prob
        reliability=((1-contam[...,0])*(1-contam[...,1])*(1-contam[...,2])).clamp(.05,1)
        cloud=torch.full_like(output.optical_prediction,.78)
        obs_prediction=mix_contamination(output.optical_prediction,cloud,contam[...,0],contam[...,1],
                                          dust_amplitude=.05*contam[...,2])
        # Keep NaN sentinels out of the likelihood arithmetic. Masking only
        # after subtraction is too late: NaN - prediction remains NaN.
        safe_y=torch.where(mask,y,torch.zeros_like(y))
        safe_prediction=torch.where(mask,obs_prediction,torch.zeros_like(obs_prediction))
        nll=robust_student_t_nll(safe_prediction-safe_y,torch.full_like(y,.03))
        val=_masked_mean(nll,reliability.unsqueeze(-1)*mask)
        losses["observation"]=val if target_mask is None else output.states.sum()*0
        losses["masked_observation"]=val if target_mask is not None else output.states.sum()*0
    else:
        losses["observation"]=output.states.sum()*0
    if output.sar_prediction_linear is not None and batch.s1_vv_vh is not None:
        target=torch.as_tensor(batch.s1_vv_vh,dtype=output.states.dtype,device=device)
        sm=torch.as_tensor(batch.s1_mask,dtype=torch.bool,device=device).unsqueeze(-1).expand_as(target)
        safe_target=torch.where(sm,target,torch.ones_like(target))
        safe_prediction=torch.where(sm,output.sar_prediction_linear,torch.ones_like(target))
        losses["sar"]=_masked_mean((torch.log(safe_prediction.clamp_min(1e-8))-torch.log(safe_target.clamp_min(1e-8))).abs(),sm)
    else: losses["sar"]=output.states.sum()*0
    qa=torch.as_tensor(batch.qa,dtype=output.states.dtype,device=device)
    token_mask=torch.as_tensor(batch.token_mask,dtype=torch.bool,device=device)
    schema=list((batch.metadata or {}).get("qa_schema",[]))
    cloud_ix=schema.index("cloud") if "cloud" in schema else 0
    shadow_ix=schema.index("shadow") if "shadow" in schema else 1
    if max(cloud_ix,shadow_ix)<qa.shape[-1]:
        selected=qa[...,torch.tensor([cloud_ix,shadow_ix],device=device)]
        qmask=torch.isfinite(selected) & token_mask.unsqueeze(-1)
        qtarget=torch.nan_to_num(selected,nan=0.).clamp(0,1)
        qloss=torch.nn.functional.binary_cross_entropy(output.contamination_prob[...,:2].clamp(1e-5,1-1e-5),qtarget,reduction="none")
        losses["contamination"]=_masked_mean(qloss,qmask)
    else: losses["contamination"]=output.states.sum()*0
    residual=output.diagnostics["residual"]
    scale=torch.tensor([2.5,0.1,2e-4,5e-4,5e-4,2e-3,.2],device=device)
    # The state transition is already imposed by the differentiable rollout.
    # A separate process-closure loss is not yet defined; do not mislabel the
    # residual-head penalty as a second, independent dynamics objective.
    losses["dynamics"]=output.states.sum()*0
    prior_spec={"epsilon":(1.75,.7),"topt":(30.,4.),"twidth":(11.,4.),"sla":(15.,5.),
        "k_sen":(.004,.003),"theta_fc":(.30,.07),"theta_wp":(.12,.05),"z_root_m":(1.0,.4),
        "k_ext":(.50,.15),"soil_vv":(.16,.08),"soil_vh":(.08,.05),"sla_chl":(45.,15.),
        "car":(10.,5.),"cbrown":(.3,.25),"cm":(.015,.008),"leaf_n":(1.5,.3),"lidfa":(50.,15.),
        "soil_brightness":(1.0,.35)}
    trait_terms=[torch.mean(((value-mu)/sd)**2) for name,value in output.traits.items()
                 for mu,sd in [prior_spec[name]]]
    losses["prior"]=torch.stack(trait_terms).mean() if trait_terms else output.states.sum()*0
    losses["events"]=output.event_prob.mean(); losses["residual"]=torch.mean((residual/scale)**2)
    losses.setdefault("masked_observation",output.states.sum()*0)
    losses["total"]=sum(w[k]*losses[k] for k in losses)
    return losses
