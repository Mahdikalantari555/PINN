"""Causal baselines, a small SSM, and sparse-label GRU/hybrid estimators."""
from __future__ import annotations

import copy
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, r2_score)

from .simulator import OBS_NAMES


def _ndvi_to_b(ndvi):
    ndvi = np.asarray(ndvi, dtype=float)
    z = np.clip((ndvi-.13)/.72, 0.0, .995)
    return np.clip(-np.log1p(-z)/2.65, 0.0, 1.0)


def observation_proxies(dataset):
    obs = dataset["inputs"]["observations"]
    mask = dataset["inputs"]["observation_mask"]
    n_farms, n_days, _ = obs.shape
    proxy = np.full((n_farms,n_days), np.nan, dtype=np.float32)
    for f in range(n_farms):
        for t in range(n_days):
            vals=[]
            for j in (0,2):
                if mask[f,t,j]: vals.append(float(_ndvi_to_b(obs[f,t,j])))
            if vals: proxy[f,t]=float(np.mean(vals))
    return proxy


def build_features(dataset, ablation="full"):
    """Build causal features using weather and observations strictly before t.

    At day t, each optical/SAR/BT value is the last available observation at a
    date < t. Ground-truth arrays, scenario names, event labels, latent soil
    water and simulator parameters never enter this function.
    """
    if ablation not in {"full","no_weather","no_moisture","no_thermal","optical_only"}:
        raise ValueError(f"unknown feature ablation {ablation}")
    weather=dataset["inputs"]["weather"].astype(np.float32)
    obs=dataset["inputs"]["observations"].astype(np.float32)
    mask=dataset["inputs"]["observation_mask"].astype(bool)
    nf,nd,no=obs.shape
    w=np.stack([(weather[:,:,0]-25)/12, weather[:,:,1]/25, weather[:,:,2]/15,
                weather[:,:,3]/4, weather[:,:,4]/4500],axis=-1).astype(np.float32)
    if ablation=="no_weather": w[:]=0.0
    scales=np.array([.35,.38,.35,.65,8.0,10.0,5.0],dtype=np.float32)
    centers=np.array([.45,.10,.45,.50,-13.0,-20.0,0.0],dtype=np.float32)
    normalized=(obs-centers)/scales
    normalized=np.clip(normalized,-3,3)
    active=mask.copy()
    if ablation=="no_moisture":
        active[:,:,1]=False; active[:,:,3]=False
    elif ablation=="no_thermal":
        active[:,:,6]=False
    elif ablation=="optical_only":
        active[:,:,4:]=False
    normalized=np.where(active,normalized,0.0)
    values=np.zeros((nf,nd,no),dtype=np.float32)
    seen=np.zeros_like(values)
    age=np.ones_like(values)
    for f in range(nf):
        last=np.zeros(no,dtype=np.float32)
        last_day=np.full(no,-1,dtype=int)
        for t in range(nd):
            # Features at t are assembled before the observations from t arrive.
            values[f,t]=last
            seen[f,t]=(last_day>=0).astype(np.float32)
            age[f,t]=np.where(last_day>=0,np.minimum((t-last_day)/30.0,4.0),4.0)
            use=active[f,t]
            last[use]=normalized[f,t,use]
            last_day[use]=t
    x=np.concatenate([w,values,seen,age],axis=-1).astype(np.float32)
    # Age of the freshest prior optical NDVI (L30 or S30); unlike max age over
    # all channels, this measures the gap relevant to canopy-state uncertainty.
    optical_age=np.minimum(age[:,:,0],age[:,:,2])
    optical_seen=np.maximum(seen[:,:,0],seen[:,:,2])>0
    max_age=np.where(optical_seen,optical_age*30.0,120.0).astype(np.float32)
    proxy=observation_proxies(dataset)
    return {"x":x,"weather":weather,"proxy":proxy,"obs_mask":np.isfinite(proxy),
            "max_observation_age_days":max_age,"feature_ablation":ablation}


def fit_agdd_reference(train, val, test, n_bins=16):
    """Fit a pooled AGDD -> observed optical canopy curve; no cycle boundaries."""
    dtrain=train["dataset"]; ptrain=train["features"]["proxy"]
    gdd=dtrain["inputs"]["weather"][:,:,4]
    valid=np.isfinite(ptrain)
    xmax=max(1.0,float(np.nanpercentile(gdd,99)))
    edges=np.linspace(0,xmax,n_bins+1)
    centers=.5*(edges[:-1]+edges[1:])
    means=np.full(n_bins,np.nan)
    for k in range(n_bins):
        sel=valid & (gdd>=edges[k]) & (gdd<(edges[k+1] if k<n_bins-1 else edges[k+1]+1))
        if np.any(sel): means[k]=float(np.nanmedian(ptrain[sel]))
    good=np.isfinite(means)
    if not good.any(): means[:]=.4
    else: means=np.interp(np.arange(n_bins),np.where(good)[0],means[good])
    predictions=[]
    for split in (train,val,test):
        g=split["dataset"]["inputs"]["weather"][:,:,4]
        predictions.append(np.interp(g.ravel(),centers,means,left=means[0],right=means[-1]).reshape(g.shape).astype(np.float32))
    return predictions


def persistence_baseline(features, initial=.12):
    p=features["proxy"]; out=np.empty_like(p)
    for f in range(p.shape[0]):
        last=float(initial)
        for t in range(p.shape[1]):
            out[f,t]=last
            if np.isfinite(p[f,t]): last=float(p[f,t])
    return out


def interpolation_baseline(features, initial=.12):
    p=features["proxy"]; out=np.empty_like(p)
    grid=np.arange(p.shape[1])
    for f in range(p.shape[0]):
        idx=np.flatnonzero(np.isfinite(p[f]))
        out[f]=np.interp(grid,idx,p[f,idx],left=initial,right=(p[f,idx[-1]] if len(idx) else initial)) if len(idx) else initial
    return out


def ssm_local_trend(features, process_level=.0014, process_slope=.00005, obs_var=.018**2):
    """Two-state local-linear-trend Kalman filter, with causal forecast + update."""
    p=features["proxy"]; nf,nd=p.shape
    forecast=np.zeros_like(p); filtered=np.zeros_like(p); sigma=np.zeros_like(p)
    H=np.array([[1.,0.]])
    R=np.array([[obs_var]])
    Q=np.diag([process_level,process_slope])
    F=np.array([[1.,1.],[0.,1.]])
    for f in range(nf):
        x=np.array([.12,0.0]); cov=np.diag([.12,.02])
        for t in range(nd):
            xp=F@x; Pp=F@cov@F.T+Q
            xp[0]=np.clip(xp[0],0,1)
            forecast[f,t]=xp[0]; sigma[f,t]=np.sqrt(max(Pp[0,0],0))
            if np.isfinite(p[f,t]):
                innovation=np.array([[p[f,t]]])-H@xp[:,None]
                S=H@Pp@H.T+R
                K=Pp@H.T@np.linalg.inv(S)
                x=(xp[:,None]+K@innovation).ravel()
                cov=(np.eye(2)-K@H)@Pp
                x[0]=np.clip(x[0],0,1)
            else: x=xp; cov=Pp
            filtered[f,t]=x[0]
    return {"forecast":forecast,"filtered":filtered,"sigma":sigma}


class SmallGRU(nn.Module):
    def __init__(self,input_size,hidden=20,dropout=.08):
        super().__init__()
        self.gru=nn.GRU(input_size,hidden,batch_first=True)
        self.drop=nn.Dropout(dropout)
        self.canopy_head=nn.Linear(hidden,1)
        self.limitation_head=nn.Linear(hidden,1)
    def forward(self,x):
        h,_=self.gru(x); h=self.drop(h)
        return (torch.sigmoid(self.canopy_head(h)).squeeze(-1),
                torch.sigmoid(self.limitation_head(h)).squeeze(-1))


def _physics_residual(canopy, limitation, weather):
    """RUE/APAR-inspired daily transition residual, not a calibrated crop law.

    dB/dt is compared to a bounded absorbed-radiation growth tendency attenuated
    by the model's latent limitation estimate and a smooth GDD senescence term.
    A Huber residual (rather than a hard reset penalty) tolerates regime jumps.
    """
    t=weather[:,:-1,0]; rad=weather[:,:-1,1]; agdd=weather[:,:-1,4]
    ft=torch.clamp(1.0-torch.abs(t-28.0)/22.0,min=0.0,max=1.0)
    b=canopy[:,:-1]; q=limitation[:,:-1]
    lai=5.5*b
    fapar=1.0-torch.exp(-.56*lai)
    apar=rad*.48*fapar
    eta=.00115 # g m-2 -> dimensionless B/day scale; deliberately weak prior
    sen=.00010+.00145*torch.sigmoid((agdd-1750.0)/330.0)
    rate_expected=eta*apar*ft*q*torch.clamp(1.0-b,min=0.0)-sen*b
    rate_observed=canopy[:,1:]-canopy[:,:-1]
    # Normalize by a typical daily relative-canopy increment, then use Huber.
    err=(rate_observed-rate_expected)/.004
    return torch.nn.functional.smooth_l1_loss(err,torch.zeros_like(err),beta=.7)


def train_gru(train, val, output_dir, *, lambda_phys=.0, label_fraction=.12,
              seed=123, max_epochs=24, patience=5, batch_size=8, ablation="full"):
    """Train a small causal GRU using sparse latent-state labels.

    The simulator's dense truth is used only for test scoring. Training sees a
    configurable random fraction of B labels plus self-supervised OPTRAM-like
    moisture observations; no stress/event labels or latent water truth are used.
    """
    from pathlib import Path
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)
    xtr=train["features"]["x"]; ytr=train["dataset"]["truth"]["canopy_relative"]
    xva=val["features"]["x"]; yva=val["dataset"]["truth"]["canopy_relative"]
    def optram_targets(bundle,feature_ablation):
        obs=bundle["dataset"]["inputs"]["observations"][:,:,3]
        mask=bundle["dataset"]["inputs"]["observation_mask"][:,:,3].copy()
        if feature_ablation in {"no_moisture","optical_only"}: mask[:]=False
        # Self-supervised observation target: synthetic OPTRAM-like channel is
        # generated as .12 + .76 × (1 - fW) + sensor error; fW=1 is unrestricted.
        q=1.0-np.clip((obs-.12)/.76,0,1)
        return torch.as_tensor(np.nan_to_num(q),dtype=torch.float32),torch.as_tensor(mask,dtype=torch.bool)
    Qtr,Qm=optram_targets(train,ablation); Qva,Qvm=optram_targets(val,ablation)
    rng=np.random.default_rng(seed+17)
    label_mask=rng.random(ytr.shape)<label_fraction
    # Ensure every training farm has labels.
    for f in range(len(label_mask)):
        if not label_mask[f].any(): label_mask[f,rng.integers(ytr.shape[1])]=True
    device=torch.device("cpu")
    model=SmallGRU(xtr.shape[-1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1.5e-3,weight_decay=1e-4)
    Xt=torch.as_tensor(xtr,dtype=torch.float32); Yt=torch.as_tensor(ytr,dtype=torch.float32)
    Mt=torch.as_tensor(label_mask,dtype=torch.bool)
    Xv=torch.as_tensor(xva,dtype=torch.float32); Yv=torch.as_tensor(yva,dtype=torch.float32)
    Wt=torch.as_tensor(train["features"]["weather"],dtype=torch.float32)
    Wv=torch.as_tensor(val["features"]["weather"],dtype=torch.float32)
    best=float("inf"); best_state=None; no_improve=0; history=[]; start=time.perf_counter()
    for epoch in range(1,max_epochs+1):
        model.train(); order=rng.permutation(len(Xt)); train_loss=0.; sup_sum=0.; q_sum=0.; phys_sum=0.; seen=0
        for start_i in range(0,len(order),batch_size):
            ids=order[start_i:start_i+batch_size]
            pred,qpred=model(Xt[ids])
            sup=((pred-Yt[ids]).pow(2)*Mt[ids]).sum()/Mt[ids].sum().clamp(min=1)
            qmask=Qm[ids]
            qloss=((qpred-Qtr[ids]).pow(2)*qmask).sum()/qmask.sum().clamp(min=1)
            phys=_physics_residual(pred,qpred,Wt[ids]) if lambda_phys>0 and ablation!="no_weather" else pred.new_tensor(0.)
            loss=sup+.28*qloss+float(lambda_phys)*phys
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            train_loss+=float(loss.detach())*len(ids); sup_sum+=float(sup.detach())*len(ids)
            q_sum+=float(qloss.detach())*len(ids); phys_sum+=float(phys.detach())*len(ids); seen+=len(ids)
        model.eval()
        with torch.no_grad():
            vb,vq=model(Xv)
            vq_loss=((vq-Qva).pow(2)*Qvm).sum()/Qvm.sum().clamp(min=1)
            val_loss=float((vb-Yv).pow(2).mean()+.28*vq_loss)
        history.append({"epoch":epoch,"train_loss":train_loss/max(seen,1),
                        "train_canopy_loss":sup_sum/max(seen,1),"train_optram_proxy_loss":q_sum/max(seen,1),
                        "train_physics_residual":phys_sum/max(seen,1),"val_mse":val_loss,
                        "val_canopy_mse":float((vb-Yv).pow(2).mean()),"val_optram_proxy_mse":float(vq_loss)})
        if val_loss < best-1e-6:
            best=val_loss; best_state=copy.deepcopy(model.state_dict()); no_improve=0
        else: no_improve+=1
        if no_improve>=patience: break
    if best_state is not None: model.load_state_dict(best_state)
    torch.save({"state_dict":model.state_dict(),"input_size":xtr.shape[-1],
                "lambda_phys":lambda_phys,"label_fraction":label_fraction,
                "seed":seed,"ablation":ablation},output_dir/"model.pt")
    elapsed=time.perf_counter()-start
    return model,{"lambda_phys":float(lambda_phys),"label_fraction":float(label_fraction),
                  "seed":int(seed),"epochs":len(history),"best_val_mse":best,
                  "training_seconds":elapsed,"history":history,"checkpoint":str(output_dir/"model.pt")}


def predict_gru(model, features):
    torch.set_num_threads(1); model.eval()
    with torch.no_grad():
        canopy,limitation=model(torch.as_tensor(features["x"],dtype=torch.float32))
    return {"canopy":canopy.cpu().numpy().astype(np.float32),
            "limitation":limitation.cpu().numpy().astype(np.float32)}


def regression_metrics(y,p):
    y=np.asarray(y).ravel(); p=np.asarray(p).ravel(); valid=np.isfinite(y)&np.isfinite(p)
    y=y[valid]; p=p[valid]
    if not len(y): return {"n":0,"mae":float("nan"),"rmse":float("nan"),"r2":float("nan")}
    return {"n":int(len(y)),"mae":float(np.mean(np.abs(y-p))),
            "rmse":float(np.sqrt(np.mean((y-p)**2))),
            "r2":float(r2_score(y,p)) if len(y)>1 else float("nan")}


def detection_scores(predicted_b, features):
    predicted_b=np.asarray(predicted_b)
    proxy=np.asarray(features["proxy"])
    proxy=np.where(np.isfinite(proxy),proxy,predicted_b)
    return np.maximum(0.0,predicted_b-proxy)


def anomaly_metrics(score, dataset, threshold):
    truth=dataset["truth"]; y=truth["stress"].astype(bool)
    valid=np.isfinite(dataset["inputs"]["observations"][:,:,0]) | np.isfinite(dataset["inputs"]["observations"][:,:,2])
    yv=y[valid]; sv=np.asarray(score)[valid]
    if len(yv) and yv.any(): ap=float(average_precision_score(yv,sv))
    else: ap=float("nan")
    pred=sv>=threshold
    precision=float(precision_score(yv,pred,zero_division=0)) if len(yv) else float("nan")
    recall=float(recall_score(yv,pred,zero_division=0)) if len(yv) else float("nan")
    f1=float(f1_score(yv,pred,zero_division=0)) if len(yv) else float("nan")
    normal=~yv
    far=float(np.mean(pred[normal])) if normal.any() else float("nan")
    # Class-specific false alarm checks: harvest resets and natural senescence.
    h=truth["harvest_reset"][valid]; sen=(truth["senescence_rate"][valid]>.0012)&normal
    hfar=float(np.mean(pred[h])) if h.any() else float("nan")
    sfar=float(np.mean(pred[sen])) if sen.any() else float("nan")
    # Event-level detection at valid optical observations. Onset is scored only
    # if the event has at least one observed optical date during its duration.
    alerts=np.zeros_like(y,dtype=bool); alerts[valid]=pred
    delays=[]; found=0; events=0; localization=[]
    for f in range(y.shape[0]):
        starts=np.flatnonzero(truth["stress_onset"][f])
        for start in starts:
            ends=np.flatnonzero(truth["recovery"][f][start:])
            end=start+int(ends[0]) if len(ends) else y.shape[1]-1
            obs_days=np.flatnonzero(valid[f,start:end+1])
            if not len(obs_days): continue
            events+=1; hitdays=np.flatnonzero(alerts[f,start:end+1])
            if len(hitdays):
                hit=start+int(hitdays[0]); found+=1; delays.append(hit-start)
                localization.append(abs(hit-start)<=7)
    regime_valid=truth["regime_change"] | truth["harvest_reset"]
    non_event=~y & ~regime_valid & valid
    false_changes=float(np.sum(alerts & non_event)/max(np.sum(valid),1)*100.0)
    return {"precision":precision,"recall":recall,"f1":f1,"auprc":ap,
            "false_alarm_rate":far,"harvest_false_alarm_rate":hfar,
            "senescence_false_alarm_rate":sfar,"threshold":float(threshold),
            "events_scored":events,"event_recall":float(found/events) if events else float("nan"),
            "mean_detection_delay_days":float(np.mean(delays)) if delays else float("nan"),
            "event_localization_within_7d":float(np.mean(localization)) if localization else float("nan"),
            "false_regime_change_per_100_observation_days":false_changes}


def calibrate_threshold(score, dataset, quantile=.95):
    normal=np.array([m["scenario"] in {"normal","natural_senescence","harvest"}
                     for m in dataset["metadata"]])
    s=np.asarray(score); valid=np.isfinite(dataset["inputs"]["observations"][:,:,0]) | np.isfinite(dataset["inputs"]["observations"][:,:,2])
    sel=valid & normal[:,None]
    vals=s[sel]
    return float(np.quantile(vals,quantile)) if len(vals) else .1
