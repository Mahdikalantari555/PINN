"""Fast synthetic-fixture checks for the PINN gap-fill pipeline (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinn_gapfill import FEATURES, PINN, merge_s1, paired_delta, prepare  # noqa: E402


def test_merge_s1_nearest_and_tolerance():
    rows = pd.DataFrame({"field": [184, 184], "date": pd.to_datetime(["2025-06-10", "2025-06-20"]),
                         "ndvi": [0.4, 0.5], "th_pred": [0.4, 0.5]})
    s1 = pd.DataFrame({"field": [184, 184],
                       "date": pd.to_datetime(["2025-06-08", "2025-01-01"]),
                       "s1_vv_db": [-8.0, -9.0], "s1_vh_db": [-14.0, -15.0],
                       "s1_vh_minus_vv_db": [-6.0, -6.0], "s1_orbit_state": ["ascending", "descending"],
                       "s1_relative_orbit": [108, 108], "s1_absolute_orbit": [1, 2],
                       "s1_scene": ["a", "b"]})
    out = merge_s1(rows, s1, tolerance_days=6)
    assert out.loc[out.date == pd.Timestamp("2025-06-10"), "s1_vv_db"].iloc[0] == -8.0
    assert out.loc[out.date == pd.Timestamp("2025-06-10"), "s1_dt"].iloc[0] == 2.0
    assert out.loc[out.date == pd.Timestamp("2025-06-20"), "s1_missing"].iloc[0] == 1.0


def test_prepare_uses_train_stats_only():
    df = pd.DataFrame({c: np.arange(6, dtype=float) + 1 for c in FEATURES})
    df["ndvi"] = 0.5
    df["th_pred"] = 0.4
    X, sd = prepare(df, np.arange(3))
    assert np.isclose(X[:3].mean(axis=0), 0.0).all()
    assert np.isclose(sd[0], np.std(np.arange(3) + 1))


def test_pinn_starts_at_physics_baseline():
    model = PINN(len(FEATURES))
    x = torch.zeros((4, len(FEATURES)), dtype=torch.float32)
    assert np.allclose(model(x).detach().numpy(), 0.0)


def test_paired_delta_sign():
    y = np.array([0.2, 0.4, 0.6, 0.8])
    a = y + 0.05
    b = y + 0.01
    out = paired_delta(y, a, b, n_boot=50)
    assert out["delta_MAE"] > 0
    assert out["better_frac"] > 0.5
