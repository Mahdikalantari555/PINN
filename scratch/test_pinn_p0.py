"""Unit tests for phenology-phase gate + harvest reset (P0)."""

import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from pissm_growth_core import phenology_phase_mask, gated_biomass_step, accumulated_gdd


def test_phase_mask_bounds():
    agdd = np.array([0.0, 100.0, 500.0, 1000.0, 1500.0])
    ndvi = np.array([0.1, 0.3, 0.7, 0.8, 0.4])
    mask, events = phenology_phase_mask(agdd, ndvi, agdd_emerg=100.0, agdd_maturity=1000.0)
    assert mask.tolist() == [False, True, True, True, False]
    assert events.shape == agdd.shape


def test_harvest_event_detection():
    agdd = np.arange(5, dtype=float)
    ndvi = np.array([0.8, 0.8, 0.8, 0.3, 0.3])
    mask, events = phenology_phase_mask(agdd, ndvi, agdd_emerg=0.0, agdd_maturity=10.0, ndvi_drop=0.4, window=2)
    assert events[3] is np.bool_(True) or events[3] == True


def test_gated_step_zeros_outside_phase():
    b_prev = np.array([10.0, 10.0])
    delta = np.array([2.0, 2.0])
    mask = np.array([True, False])
    out = gated_biomass_step(b_prev, delta, mask)
    assert np.isclose(out[0], 12.0)
    assert np.isclose(out[1], 10.0)


def test_gated_step_harvest_reset():
    b_prev = np.array([10.0])
    delta = np.array([2.0])
    mask = np.array([True])
    events = np.array([True])
    out = gated_biomass_step(b_prev, delta, mask, harvest_events=events)
    assert np.isclose(out[0], 0.0)


def test_shape_validation():
    with pytest.raises(ValueError):
        phenology_phase_mask(np.array([1.0,2.0]), np.array([0.5]))
    with pytest.raises(ValueError):
        gated_biomass_step(np.array([1.0]), np.array([2.0]), np.array([True,True]))

