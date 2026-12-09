"""Tests for residual model hygiene."""
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from residual_model import ResidualModel

def test_no_nan_predictions():
    from pathlib import Path
    p = Path("/home/mahdi/RS/Thesis/PINN/scratch/results/residual_model/predictions.csv")
    if not p.exists():
        return
    df = pd.read_csv(p)
    assert not df["ndvi_pred"].isna().any(), "NaN predictions present"

def test_leakage_block():
    # import window_builder
    import importlib.util
    spec = importlib.util.spec_from_file_location("tr", os.path.join(os.path.dirname(__file__), "train_residual.py"))
    # avoid running main
    src = open(os.path.join(os.path.dirname(__file__), "train_residual.py")).read()
    # extract function by exec module with __name__ guard (main guarded)
    ns = {}
    exec(compile(src, "tr", "exec"), ns)
    window_builder = ns["window_builder"]
    load_agdd = ns["load_agdd"]
    norm_key = ns["norm_key"]
    df = pd.read_csv("/home/mahdi/RS/Thesis/PINN/scratch/results/local_run/timeseries/field_timeseries.csv")
    df["date"] = pd.to_datetime(df["date"])
    import residual_eval as re
    masks = re.make_masks(df, seed=7)
    all_keys = set(norm_key(r.field, r.date) for _, r in masks.iterrows())
    # pick a masked target
    row = masks.iloc[0]
    field = int(row["field"]); td = str(row["date"])[:10]
    agdd_map = load_agdd(field)
    res = window_builder(df, field, td, 30, all_keys, agdd_map)
    assert res is not None
    X, tv, nm = res
    assert nm > 0
    # channel 0 zeroed at masked positions; channel 2 == 1 there
    assert np.all(X[X[:,2]==1, 0] == 0.0)
    assert np.all(X[X[:,2]==1, 2] == 1.0)
    # target day not included in window (window length 30, target excluded)
    assert X.shape == (30, 6)

def test_finite_loss_grad():
    m = ResidualModel()
    x = torch.zeros(4,30,6)
    y = torch.zeros(4)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    opt.zero_grad()
    n,b,fw = m(x)
    loss = torch.nn.MSELoss()(n, y)
    loss.backward()
    for p in m.ndvi_head.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
