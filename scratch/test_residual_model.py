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
    # model output finite on masked window
    m = ResidualModel()
    x = np.zeros((1,30,6), dtype=np.float32)
    x[0,:,2] = 1.0  # all masked
    with torch.no_grad():
        a,_,_ = m(torch.tensor(x))
    assert np.isfinite(a.item())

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
