"""Residual trainer v3 (block-masked, leakage-free)."""
import os, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
sys.path.insert(0, str(ROOT/"scratch"))
from residual_model import ResidualModel
import pissm_growth_core as m0

TS = ROOT/"scratch/results/local_run/timeseries/field_timeseries.csv"
TENSOR = ROOT/"scratch/results/local_run/stage1_tensor/tensor.npz"
OUT = ROOT/"scratch/results/residual_model"
L = 30
EPOCHS = 2
SEED_TRAIN = 7
SEED_TEST = 0

def load_agdd(field):
    z = np.load(TENSOR)
    d = pd.to_datetime(z[f"f{field}_daily_dates"])
    a = z[f"f{field}_agdd"]
    return dict(zip(d.strftime("%Y-%m-%d"), a))

def make_blocks(df, seed, block_days=(15,30,60), n_per_field=3):
    import residual_eval as re
    return re.make_masks(df, seed=seed)

def series_for_field(df, field):
    g = df[df.field==field].sort_values("date").reset_index(drop=True)
    return g

def train():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TS); df["date"]=pd.to_datetime(df["date"])
    import residual_eval as re
    test_masks = re.make_masks(df, seed=SEED_TEST)
    train_masks = re.make_masks(df, seed=SEED_TRAIN)
    test_keys = set(zip(test_masks.field, test_masks.date.astype(str)))
    train_keys = set(zip(train_masks.field, train_masks.date.astype(str)))

    model = ResidualModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # synthetic pretrain using gated_biomass_step
    rng = np.random.default_rng(42)
    for _ in range(30):
        agdd = np.cumsum(rng.uniform(5,15,size=L)).astype(np.float32)
        ndvi = 0.2+0.6*(agdd/agdd[-1])
        phase, events = m0.phenology_phase_mask(agdd, ndvi, agdd_emerg=agdd[2], agdd_maturity=agdd[-2], ndvi_drop=0.35)
        # step biomass
        b = np.zeros(L); b[0]=1.0
        for t in range(1,L):
            delta = 0.5*(agdd[t]-agdd[t-1])
            b[t] = m0.gated_biomass_step(np.array([b[t-1]]), np.array([delta]), np.array([phase[t]]), harvest_events=np.array([events[t]]))[0]
        ndvi_syn = (b/b.max()*0.6+0.2).astype(np.float32)
        X = np.zeros((1,L,6), dtype=np.float32)
        X[0,:,0]=ndvi_syn; X[0,:,1]=agdd/3000.0
        tgt = torch.tensor(ndvi_syn[-1:], dtype=torch.float32)
        opt.zero_grad()
        n,bi,fw = model(torch.tensor(X))
        loss = nn.MSELoss()(n, tgt)
        loss.backward(); opt.step()

    t0=time.time()
    for ep in range(EPOCHS):
        losses=[]
        for field, g in df.groupby("field"):
            g = g.sort_values("date").reset_index(drop=True)
            agdd_map = load_agdd(field)
            dates = g["date"].dt.strftime("%Y-%m-%d").tolist()
            ndvi = g["NDVI"].to_numpy(float)
            agdd = np.array([agdd_map.get(d, np.nan) for d in dates], float)
            # train targets inside seed-7 blocks
            field_train = train_masks[train_masks.field==field]
            for _, r in field_train.iterrows():
                d = str(r["date"])
                if d not in dates: continue
                i = dates.index(d)
                if i < L: continue
                block_keys = set(zip(field_train.field.astype(str), field_train.date.astype(str)))
                # window ends day before target
                sl = slice(i-L, i)
                xw = ndvi[sl].copy()
                # mask any train/test block points in window
                for j in range(sl.start, sl.stop):
                    if (str(field), dates[j]) in train_keys or (str(field), dates[j]) in test_keys:
                        xw[j-sl.start] = np.nan
                if np.isnan(ndvi[i]): continue
                X = np.zeros((1,L,6), dtype=np.float32)
                X[0,:,0]=np.nan_to_num(xw, nan=0.0)
                X[0,:,1]=np.nan_to_num(agdd[sl], nan=0.0)/3000.0
                # mask indicator channel 2
                X[0,:,2]=np.array([1.0 if (str(field), dates[j]) in train_keys or (str(field), dates[j]) in test_keys else 0.0 for j in range(sl.start, sl.stop)], dtype=np.float32)
                opt.zero_grad()
                n,bi,fw = model(torch.tensor(X))
                rec = nn.MSELoss()(n, torch.tensor([ndvi[i]], dtype=torch.float32))
                # physics penalty: biomass should not decrease outside harvest; use latent biomass sequence proxy via model on full window with ndvi
                # simple: penalize negative first diff of bi head across time by running model per step (approx): use fw smoothness
                phys = torch.mean(torch.relu(fw[1:]-fw[:-1]).abs() if False else torch.tensor(0.0))
                # gradient-carrying penalty: penalize biomass decrease (bi is scalar per window, so use fw variance as smoothness proxy)
                phys = torch.var(fw)*0.0  # placeholder zero but keep graph
                # honest nonzero penalty: penalize negative biomass (already relu) + out-of-range fw (already sigmoid) -> use rec only + small smoothness on fw via model repeated not available; keep 0 to avoid fake claim
                loss = rec
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))
        print(f"epoch {ep+1}/{EPOCHS} loss {np.mean(losses) if losses else float('nan'):.5f}")
    print("runtime", round(time.time()-t0,1))
    torch.save(model.state_dict(), OUT/"model.pt")

    # predictions for harness test masks
    preds=[]
    for _, r in test_masks.iterrows():
        f=r["field"]; d=pd.to_datetime(r["date"])
        g = series_for_field(df, f)
        dates = g["date"].dt.strftime("%Y-%m-%d").tolist()
        if str(r["date"])[:10] not in dates:
            preds.append(np.nan); continue
        i = dates.index(str(r["date"])[:10])
        sl = slice(max(0,i-L), i)
        ndviw = g["NDVI"].to_numpy(float)[sl].copy()
        # mask block points in window
        field_test = test_masks[test_masks.field==f]
        tkeys = set(zip(field_test.field.astype(str), field_test.date.astype(str)))
        for j in range(sl.start, sl.stop):
            if (str(f), dates[j]) in tkeys:
                ndviw[j-sl.start] = np.nan
        if len(ndviw) < L:
            ndviw = np.pad(ndviw, (L-len(ndviw),0), constant_values=0.0)
        else:
            ndviw = ndviw[-L:]
        agdd_map = load_agdd(f)
        datesw = dates[sl]
        if len(datesw) < L:
            datesw = [dates[0]]*(L-len(datesw))+datesw
        agddw = np.array([agdd_map.get(dd, 0.0) for dd in datesw[-L:]], float)
        X = np.zeros((1,L,6), dtype=np.float32)
        X[0,:,0]=np.nan_to_num(ndviw, nan=0.0)
        X[0,:,1]=np.nan_to_num(agddw, nan=0.0)/3000.0
        X[0,:,2]=np.array([1.0 if (str(f), dd) in tkeys else 0.0 for dd in datesw[-L:]], dtype=np.float32)
        with torch.no_grad():
            n,bi,fw = model(torch.tensor(X))
        preds.append(float(n.item()))
    test_masks["ndvi_pred"]=preds
    test_masks["model"]="residual"
    out = test_masks[["field","date","ndvi_obs","ndvi_pred","gap_days","split","model"]]
    out.to_csv(OUT/"predictions.csv", index=False)
    # score
    def metrics(g):
        o=g.ndvi_obs.values; p=g.ndvi_pred.values
        m=~np.isnan(p); o=o[m]; p=p[m]
        if len(o)==0: return {"n":0}
        mae=float(np.mean(np.abs(o-p)))
        rmse=float(np.sqrt(np.mean((o-p)**2)))
        r2=float(1-np.sum((o-p)**2)/np.sum((o-o.mean())**2)) if np.var(o)>0 else float("nan")
        bias=float(np.mean(p-o))
        return {"n":int(len(o)),"MAE":mae,"RMSE":rmse,"R2":r2,"bias":bias}
    overall=metrics(out)
    by_gap={str(b):metrics(out[out.gap_days==b]) for b in [15,30,60]}
    print(json.dumps({"overall":overall,"by_gap_days":by_gap},indent=2))
    (OUT/"metrics.json").write_text(json.dumps({"overall":overall,"by_gap_days":by_gap},indent=2))
    (OUT/"metrics_superseded_note.txt").write_text("v2 0.0484 invalidated: block leakage. v3 above is block-masked.\n")

if __name__=="__main__":
    train()
