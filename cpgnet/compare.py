"""Four-arm synthetic comparison; exploratory only."""
import argparse,json,time
import numpy as np
import torch
from .model import CPGNet
from .physics import PhysicsConfig
from .losses import cpgnet_loss
from .synthetic import make_synthetic_batch

def average_precision(y_true,score):
    y=np.asarray(y_true,dtype=bool).ravel(); s=np.asarray(score,dtype=float).ravel()
    if y.sum()==0 or y.sum()==len(y): return float("nan")
    order=np.argsort(-s,kind="stable"); ranked=y[order]
    precision=np.cumsum(ranked)/(np.arange(len(ranked))+1)
    return float(precision[ranked].sum()/ranked.sum())

def compare(seed=7,epochs=8):
    torch.manual_seed(seed); torch.set_num_threads(1)
    train=make_synthetic_batch(batch_size=24,steps=40,seed=seed)
    test=make_synthetic_batch(batch_size=12,steps=40,seed=seed+100,anomaly_probability=.3)
    def tensors(d):
        return (torch.tensor(np.nan_to_num(d.observations),dtype=torch.float32),
                torch.tensor(np.nan_to_num(d.forcing),dtype=torch.float32),torch.tensor(d.dt_days),
                torch.tensor(d.observation_mask),torch.tensor(d.feature_mask),
                torch.tensor(d.forcing_mask),torch.tensor(d.sensor_ids))
    tx,tf,td,to,tm,tff,tsid=tensors(train); vx,vf,vd,vo,vm,vff,vsid=tensors(test)
    cfg=PhysicsConfig(0.,4.,1.,.25,.25,"normalized APAR","relative RUE","latent proxy",1.,
                      "synthetic-only fixture; not a crop-calibrated physical parameter")
    specs={"data_only_cycle_free":dict(physics_enabled=False,phenology_enabled=False),
           "hybrid_cycle_free":dict(physics_enabled=True,phenology_enabled=False),
           "hybrid_cycle_aware":dict(physics_enabled=True,phenology_enabled=True),
           "cycle_dependent_comparator":dict(physics_enabled=True,phenology_enabled=True,cycle_conditioning=True)}
    results={}
    for name,kwargs in specs.items():
        model=CPGNet(tx.shape[-1],24,cfg if kwargs["physics_enabled"] else None,**kwargs)
        opt=torch.optim.Adam(model.parameters(),lr=1e-3); start=time.perf_counter()
        for _ in range(epochs):
            model.train(); opt.zero_grad()
            cyc=torch.tensor(train.phenology_proxy,dtype=torch.float32).unsqueeze(-1) if kwargs.get("cycle_conditioning") else None
            out=model(tx,tf,td,to,tm,cycle_features=cyc,forcing_mask=tff,sensor_ids=tsid)
            loss,_=cpgnet_loss(out,tx,tm&to.unsqueeze(-1)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        model.eval()
        with torch.no_grad():
            cyc=torch.tensor(test.phenology_proxy,dtype=torch.float32).unsqueeze(-1) if kwargs.get("cycle_conditioning") else None
            out=model(vx,vf,vd,vo,vm,cycle_features=cyc,forcing_mask=vff,sensor_ids=vsid)
        scores=out.anomaly_score.numpy()
        normal=(~test.anomaly_mask&~test.management_event_mask&test.observation_mask)
        threshold=float(np.quantile(scores[normal],.95)) if normal.any() else float("inf")
        event=test.management_event_mask&test.observation_mask
        results[name]={"synthetic_anomaly_auprc":average_precision(test.anomaly_mask&test.observation_mask,scores),
                       "management_event_alarm_rate_at_normal_p95":float((scores[event]>=threshold).mean()) if event.any() else float("nan"),
                       "parameters":sum(p.numel() for p in model.parameters()),
                       "seconds":round(time.perf_counter()-start,3),
                       "finite":bool(torch.isfinite(out.anomaly_score).all())}
    return {"status":"synthetic_comparison_complete","seed":seed,"epochs":epochs,"results":results,
            "claim_boundary":"synthetic-only exploratory benchmark; no real-data or cross-crop validation"}

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--seed",type=int,default=7); p.add_argument("--epochs",type=int,default=8)
    a=p.parse_args(); print(json.dumps(compare(a.seed,a.epochs),indent=2))
