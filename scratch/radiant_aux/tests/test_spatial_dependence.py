"""Unit tests for the between-farm spatial dependence diagnostic (pure functions)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
AUX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUX))
import spatial_dependence_check as dep


def test_shared_scene_signal_correlates_and_independent_farms_do_not():
    rng = np.random.default_rng(0)
    n = 400
    values = rng.normal(size=(n, 8)) * 0.5
    values[:, 1] += values[:, 0]            # farms 0 and 1 share one scene signal
    values[:40, 0] = np.nan
    values[100, 2] = np.nan                   # gaps are handled pair by pair
    correlation, common = dep.farm_anomaly_correlations(values, min_common=30)
    assert correlation[0, 1] > 0.5
    # The scene mean carries part of the shared signal, so an independent farm comes out mildly negative;
    # that bias is the same for every pair and therefore cancels between distance classes.
    assert -0.4 < correlation[0, 2] < 0.0
    assert common[0, 1] == n - 40 and common[0, 2] == n - 41

def test_too_few_common_scenes_gives_no_correlation():
    values = np.arange(40.0).reshape(20, 2)
    correlation, common = dep.farm_anomaly_correlations(values, min_common=30)
    assert np.isnan(correlation[0, 1]) and common[0, 1] == 20

def test_class_summary_bins_every_pair_once():
    distances = np.array([[0, 10, 50, 400], [10, 0, 400, 1000], [50, 400, 0, 1200], [400, 1000, 1200, 0.]])
    correlation = np.array([[0, .9, .5, .1], [.9, 0, .2, .3], [.5, .2, 0, .4], [.1, .3, .4, 0]])
    rows = dep.class_summary(correlation, distances)
    assert [row["n_pairs"] for row in rows] == [1, 1, 0, 2, 2]
    assert rows[0]["mean_r"] == .9 and rows[2]["mean_r"] is None
    assert rows[3]["mean_r"] == pytest.approx(.15) and rows[4]["mean_r"] == pytest.approx(.35)   # 1000 m is in the last class

def test_permutation_detects_structure_and_ignores_none():
    # Four neighbouring pairs 10-15 m apart; every other pair is 300-1000 m or >= 1000 m apart.
    x = np.array([0, 12, 500, 512, 1000, 1012, 1500, 1522], float)
    near = np.abs(x[:, None] - x[None, :])
    structured = np.where(near < 30, 0.8, 0.0)
    detected = dep.permutation_pvalue(structured, near, n_perm=2000, seed=1)
    assert detected["contrast_near_minus_far"] == pytest.approx(0.8) and detected["p_two_sided"] < 0.05
    rng = np.random.default_rng(3)
    flat = rng.uniform(-0.2, 0.2, (8, 8))
    flat = (flat + flat.T) / 2
    np.fill_diagonal(flat, 0.0)
    undetected = dep.permutation_pvalue(flat, near, n_perm=2000, seed=1)
    assert undetected["p_two_sided"] > 0.05

