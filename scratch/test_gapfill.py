"""Fast unit checks for scratch/gapfill_* (tests use synthetic fixtures only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gapfill_experiment import build_rows, metrics  # noqa: E402
from gapfill_local import local_predict  # noqa: E402


def test_metrics_perfect_and_known_bias():
    y = np.array([0.2, 0.4, 0.6])
    m = metrics(y, y)
    assert m["MAE"] == pytest.approx(0.0)
    assert m["R2"] == pytest.approx(1.0)
    m2 = metrics(y, y + 0.1)
    assert m2["MAE"] == pytest.approx(0.1)
    assert m2["bias"] == pytest.approx(0.1)
    assert metrics(np.array([np.nan]), np.array([1.0]))["n"] == 0


def test_local_predict_recovers_linear_function():
    x = np.arange(8.0) * 10.0
    y = 0.2 + 0.01 * x
    assert local_predict(35.0, x, y, 160.0, degree=1) == pytest.approx(0.55, abs=1e-6)


def test_local_predict_rejects_too_few_points():
    assert np.isnan(local_predict(5.0, np.array([1.0]), np.array([0.3]), 10.0))


def test_build_rows_uses_neighbours_and_thermal_time():
    dates = pd.to_datetime(["2025-01-01", "2025-01-11", "2025-01-21"])
    series = pd.DataFrame({"field": [184] * 3, "date": dates,
                           "NDVI": [0.2, 0.4, 0.6], "NDMI": [0.1, 0.2, 0.3],
                           "SAVI": [0.2, 0.3, 0.4], "EVI2": [0.2, 0.3, 0.4]})
    dd = np.array([d.strftime("%Y-%m-%d") for d in dates])
    weather = {184: {"agdd": dict(zip(dd, [0.0, 10.0, 20.0])),
                     "tmean": dict(zip(dd, [10.0, 11.0, 12.0]))}}
    rows = build_rows(series, weather)
    assert len(rows) == 1
    r = rows.iloc[0]
    assert r["cal_pred"] == pytest.approx(0.4)   # invalid middle date is skipped
    assert r["th_pred"] == pytest.approx(0.4)
    assert r["gap_days"] == 20 and r["ndvi"] == pytest.approx(0.4)
