"""Small deterministic CPU smoke benchmark."""
import argparse,json,time
import numpy as np
import torch
from .model import CPGNet
from .physics import PhysicsConfig
from .losses import cpgnet_loss
from .synthetic import make_synthetic_batch

def run(steps=48,batch_size=16,seed=7,epochs=3):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    d=make_synthetic_batch(batch_size=batch_size,steps=steps,seed=seed)
    x=torch.tensor(np.nan_to_num(d.observations),dtype=torch.float32)
    f=torch.tensor(np.nan_to_num(d.forcing),dtype=torch.float32)
    dt=torch.tensor(d.dt_days); om=torch.tensor(d.observation_mask); fm=torch.tensor(d.feature_mask)
    ff=torch.tensor(d.forcing_mask); sid=torch.tensor(d.sensor_ids)
    cfg=PhysicsConfig(0.,4.,1.,.25,.25,"normalized APAR","relative RUE","latent proxy",1.,
                      "synthetic-only fixture; not a crop-calibrated physical parameter")
    model=CPGNet(x.shape[-1],24,cfg); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    start=time.perf_counter(); losses=[]
    for _ in range(epochs):
        opt.zero_grad(); out=model(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=sid)
        loss,_=cpgnet_loss(out,x,fm&om.unsqueeze(-1))
        if not torch.isfinite(loss): raise RuntimeError("non-finite training loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        losses.append(float(loss.detach()))
    out=model(x,f,dt,om,fm,forcing_mask=ff,sensor_ids=sid)
    return {"status":"synthetic_smoke_passed","seed":seed,"epochs":epochs,
            "loss_initial":losses[0],"loss_final":losses[-1],
            "finite_outputs":bool(torch.isfinite(out.anomaly_score).all()),
            "parameters":sum(p.numel() for p in model.parameters()),
            "elapsed_seconds":round(time.perf_counter()-start,3),
            "claim_boundary":"synthetic software smoke test; not real-data validation"}

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--steps",type=int,default=48)
    p.add_argument("--batch-size",type=int,default=16); p.add_argument("--seed",type=int,default=7)
    p.add_argument("--epochs",type=int,default=3); a=p.parse_args()
    print(json.dumps(run(a.steps,a.batch_size,a.seed,a.epochs),indent=2))
