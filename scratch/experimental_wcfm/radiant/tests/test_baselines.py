"""Synthetic tests for leakage-safe RADIANT baselines."""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from radiant.baselines import calendar_climatology, persistence_last_valid


def test_calendar_climatology_uses_training_season_only():
    values = np.array([[0.2, 0.4, 0.8, 0.9], [0.1, np.nan, 0.5, 0.7]])
    train_doy = np.array([100, 105, 200, 205])
    pred = calendar_climatology(values, train_doy, np.array([103, 202]),
                                half_window_days=7)
    np.testing.assert_allclose(pred, [[0.3, 0.85], [0.1, 0.6]], atol=1e-12)


def test_calendar_climatology_wraps_year_boundary_and_fails_empty_window():
    values = np.array([[0.2, 0.6]])
    pred = calendar_climatology(values, np.array([360, 20]), np.array([2, 180]),
                                half_window_days=25)
    assert pred[0, 0] == pytest.approx(0.4)
    assert np.isnan(pred[0, 1])


def test_persistence_excludes_same_day_and_future_observations():
    values = np.array([[0.2, 0.4, 0.8], [0.1, np.nan, 0.7]])
    dates = np.array(["2024-01-01", "2024-01-10", "2024-01-20"], dtype="datetime64[D]")
    targets = np.array(["2023-12-31", "2024-01-10", "2024-01-11", "2024-01-21"],
                       dtype="datetime64[D]")
    pred = persistence_last_valid(values, dates, targets)
    np.testing.assert_allclose(pred[0, 1:], [0.2, 0.4, 0.8])
    assert np.isnan(pred[0, 0])
    np.testing.assert_allclose(pred[1, 1:], [0.1, 0.1, 0.7])


def test_persistence_validates_masks_and_duplicate_dates():
    values = np.array([[1.0, 2.0]])
    dates = np.array(["2024-01-01", "2024-01-01"], dtype="datetime64[D]")
    with pytest.raises(ValueError, match="strictly increasing"):
        persistence_last_valid(values, dates, dates[:1])
    with pytest.raises(ValueError, match="mask shape"):
        persistence_last_valid(values, np.array(["2024-01-01", "2024-01-02"],
                                                dtype="datetime64[D]"),
                               dates[:1], mask=np.ones((2, 2), dtype=bool))


def test_calendar_climatology_accepts_iso_date_strings():
    values = np.array([[0.2, 0.4, 0.8]])
    pred = calendar_climatology(
        values,
        np.array(["2020-04-09", "2021-04-10", "2022-07-19"]),
        np.array(["2023-04-10"]),
        half_window_days=3,
    )
    assert pred[0, 0] == pytest.approx(0.3)
