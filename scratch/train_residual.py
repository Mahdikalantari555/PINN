"""Residual trainer v4 (shared builder, block-masked, DOY, sigmoid head)."""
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
EPOCHS = 3
SEED_TRAIN = 7
SEED_TEST = 0

def load_agdd(field):
    z = np.load(TENSOR)
    d = pd.to_datetime(z[f"f{field}_daily_dates"])
    a = z[f"f{field}_agdd"]
    return dict(zip(d.strftime("%Y-%m-%d"), a))

def norm_key(field, date):
    return (str(field), str(date)[:10])

def window_builder(df, field, target_date, L, masks_set, agdd_map):
    """Shared builder. Returns (X (L,6), target_ndvi, n_masked). Masked block points zeroed + indicator=1; DOY sin/cos in channels 4,5."""
    g = df[df.field==field].sort_values("date").reset_index(drop=True)
    dates = g["date"].dt.strftime("%Y-%m-%d").tolist()
    ndvi = g["NDVI"].to_numpy(float)
    if target_date not in dates:
        return None
    i = dates.index(target_date)
    sl = slice(max(0, i-L), i)
    idxs = list(range(sl.start, sl.stop))
    if len(idxs) == 0:
        return None  # F1: skip first-row targets (empty window), never fabricate
    # pad if needed
    pad = L - len(idxs)
    if pad > 0:
        idxs = [idxs[0]]*pad + idxs
    xw = np.zeros(L, dtype=float)
    agddw = np.zeros(L, dtype=float)
    mask_ind = np.zeros(L, dtype=float)
    doy_sin = np.zeros(L, dtype=float)
    doy_cos = np.zeros(L, dtype=float)
    n_masked = 0
    for k, j in enumerate(idxs):
        dj = dates[j] if j < len(dates) else dates[-1]
        j_clamped = min(j, len(dates)-1)
        dj = dates[j_clamped]
        val = ndvi[j_clamped]
        if norm_key(field, dj) in masks_set:
            val = np.nan
            mask_ind[k] = 1.0
            n_masked += 1
        xw[k] = 0.0 if (isinstance(val,float) and np.isnan(val)) else val
        agddw[k] = agdd_map.get(dj, 0.0)
        doy = pd.to_datetime(dj).dayofyear
        doy_sin[k] = np.sin(2*np.pi*doy/365.25)
        doy_cos[k] = np.cos(2*np.pi*doy/365.25)
    X = np.zeros((L,6), dtype=np.float32)
    X[:,0] = np.nan_to_num(xw, nan=0.0)
    X[:,1] = np.nan_to_num(agddw, nan=0.0)/3000.0
    X[:,2] = mask_ind
    X[:,3] = 0.0  # placeholder channel (no weather beyond AGDD; documented)
    X[:,4] = doy_sin
    X[:,5] = doy_cos
    target_val = ndvi[i]
    return X, float(target_val), n_masked

def train():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TS); df["date"]=pd.to_datetime(df["date"])
    import residual_eval as re
    test_masks = re.make_masks(df, seed=SEED_TEST)
    train_masks = re.make_masks(df, seed=SEED_TRAIN)
    test_keys = set(norm_key(r.field, r.date) for _, r in test_masks.iterrows())
    train_keys = set(norm_key(r.field, r.date) for _, r in train_masks.iterrows())
    all_mask_keys = train_keys | test_keys

    model = ResidualModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # synthetic pretrain with varied target
    rng = np.random.default_rng(42)
    targets_log=[]
    for _ in range(40):
        agdd = np.cumsum(rng.uniform(5,15,size=L)).astype(np.float32)
        ndvi = 0.2+0.6*(agdd/agdd[-1])
        phase, events = m0.phenology_phase_mask(agdd, ndvi, agdd_emerg=agdd[2], agdd_maturity=agdd[-2], ndvi_drop=0.35)
        b = np.zeros(L); b[0]=1.0
        for t in range(1,L):
            delta = 0.5*float(agdd[t]-agdd[t-1])
            b[t] = m0.gated_biomass_step(np.array([b[t-1]]), np.array([delta]), np.array([bool(phase[t])]), harvest_events=np.array([bool(events[t])]))[0]
        end_ndvi = float((b[-1]/max(b.max(),1e-6))*0.6+0.2)
        targets_log.append(end_ndvi)
        X = np.zeros((1,L,6), dtype=np.float32)
        X[0,:,0]= (b/b.max()*0.6+0.2).astype(np.float32)
        X[0,:,1]=agdd/3000.0
        # F2: real day-of-year encoding, matches window_builder lines 62-64
        doy_pre = pd.date_range(start="2020-01-01", periods=L, freq="D").dayofyear.to_numpy(float)
        X[0,:,4]=np.sin(2*np.pi*doy_pre/365.25)
        X[0,:,5]=np.cos(2*np.pi*doy_pre/365.25)
        tgt = torch.tensor([end_ndvi], dtype=torch.float32)
        opt.zero_grad()
        n,bi,fw = model(torch.tensor(X))
        loss = nn.MSELoss()(n, tgt)
        loss.backward(); opt.step()
    print("pretrain target mean", float(np.mean(targets_log)), "std", float(np.std(targets_log)))

    t0=time.time()
    epoch_losses=[]
    for ep in range(EPOCHS):
        losses=[]
        for field, g in df.groupby("field"):
            g = g.sort_values("date").reset_index(drop=True)
            agdd_map = load_agdd(field)
            field_train = train_masks[train_masks.field==field]
            for _, r in field_train.iterrows():
                td = str(r["date"])[:10]
                res = window_builder(df, field, td, L, all_mask_keys, agdd_map)
                if res is None: continue
                X, target_val, n_masked = res
                if not np.isfinite(target_val): continue
                if n_masked == 0: continue
                xt = torch.tensor(X).unsqueeze(0)
                opt.zero_grad()
                n,bi,fw = model(xt)
                rec = nn.MSELoss()(n, torch.tensor([target_val], dtype=torch.float32))
                loss = rec
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))
        el = float(np.mean(losses)) if losses else float("nan")
        epoch_losses.append(el)
        print(f"epoch {ep+1}/{EPOCHS} loss {el:.5f}")
    print("epoch_losses", epoch_losses)
    print("runtime", round(time.time()-t0,1))

    # F3: real target-exclusion check over several samples (skip empty/unusable safely)
    checked = 0
    attempted = 0
    for sk in list(train_keys):
        if checked >= 5:
            break
        sf, sd = sk
        g = df[df.field==int(sf)].sort_values('date').reset_index(drop=True)
        dates = g['date'].dt.strftime('%Y-%m-%d').tolist()
        if sd not in dates:
            continue
        i = dates.index(sd)
        if i == 0:  # first-row target -> empty window, guarded in window_builder; skip safely
            continue
        attempted += 1
        agdd_map = load_agdd(int(sf))
        res = window_builder(df, int(sf), sd, L, all_mask_keys, agdd_map)
        if res is None:
            continue
        X, tv, nm = res
        if nm == 0:  # no other masked point in this 30d window; skip, don't crash
            continue
        # window date keys must not contain the target date
        win_dates = [dates[max(0, i-L) + k] if max(0, i-L) + k < len(dates) else dates[min(i-1, len(dates)-1)] for k in range(len(X))]
        assert sd not in win_dates, f"target {sd} leaked into window for {sk}"
        # channel 0 zeroed exactly where indicator channel 2 == 1 (masked points excluded as inputs)
        assert np.all(X[X[:, 2] == 1, 0] == 0.0), f"masked point not zeroed for {sk}"
        checked += 1
    assert checked >= 1, f"no usable samples checked (attempted={attempted})"
    print("leakage-builder check: samples checked=", checked, "attempted=", attempted)

    # predictions
    preds=[]
    for _, r in test_masks.iterrows():
        f = r["field"]; td = str(r["date"])[:10]
        agdd_map = load_agdd(f)
        res = window_builder(df, f, td, L, all_mask_keys, agdd_map)
        if res is None:
            preds.append(np.nan); continue
        X, _, _ = res
        with torch.no_grad():
            n,bi,fw = model(torch.tensor(X).unsqueeze(0))
        preds.append(float(n.item()))
    test_masks["ndvi_pred"]=preds
    test_masks["model"]="residual"
    out = test_masks[["field","date","ndvi_obs","ndvi_pred","gap_days","split","model"]]
    out.to_csv(OUT/"predictions.csv", index=False)

    # sanity gate
    p = out["ndvi_pred"].to_numpy(float)
    print("pred mean", float(np.nanmean(p)), "std", float(np.nanstd(p)), "frac_in_01", float(np.mean((p>=0)&(p<=1))))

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

    # F4 sanity gate assert: prediction must vary meaningfully (std > 1e-3) and beat the trivial mean baseline
    assert float(np.nanstd(p)) > 1e-3, "prediction near-constant (std too small)"
    assert bool(np.all((p>=0)&(p<=1))), "prediction out of [0,1]"
    train_mean = float(df["NDVI"].mean())
    trivial_pred = np.full(len(out), train_mean)
    trivial_mae = float(np.mean(np.abs(out["ndvi_obs"].values - trivial_pred)))
    model_mae = float(overall["MAE"])
    print("trivial_mean_baseline_MAE", trivial_mae)
    assert model_mae < trivial_mae, f"model MAE {model_mae} not better than trivial baseline {trivial_mae}"
    print(json.dumps({"overall":overall,"by_gap_days":by_gap},indent=2))
    (OUT/"metrics.json").write_text(json.dumps({"overall":overall,"by_gap_days":by_gap,"epoch_losses":epoch_losses,"trivial_baseline_MAE":trivial_mae},indent=2))
    (OUT/"metrics_superseded_note.txt").write_text("v2 0.0484 and v3 0.5953 invalidated. v4 above is block-masked + DOY + sigmoid head.\n")
    torch.save(model.state_dict(), OUT/"model.pt")

if __name__=="__main__":
    train()
