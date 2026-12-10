import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from synthetic_piml_lab.physics import fapar_from_lai, root_zone_bucket_step, rue_growth_increment


def test_rue_growth_units_and_limitation_monotonicity():
    fapar = fapar_from_lai(np.array([0.0, 2.0, 5.0]))
    assert fapar[0] == 0.0
    assert np.all(np.diff(fapar) > 0)
    full = rue_growth_increment(2.0, 18.0, fapar, 1.0, 1.0)
    water_limited = rue_growth_increment(2.0, 18.0, fapar, 1.0, .4)
    assert np.all(full >= water_limited)
    assert np.all(full >= 0)


def test_root_zone_bucket_closes_water_balance_and_respects_bounds():
    theta = np.array([.30, .38, .12])
    capacity = np.array([.40, .40, .35])
    rain = np.array([0.0, 30.0, 2.0])
    demand = np.array([10.0, 8.0, 100.0])
    next_theta, et_actual, runoff, error = root_zone_bucket_step(
        theta, rain, demand, capacity, root_depth_mm=1000.0, theta_min=.04)
    assert np.all(next_theta >= .04)
    assert np.all(next_theta <= capacity)
    assert np.all(et_actual <= demand)
    assert np.all(runoff >= 0)
    assert np.max(np.abs(error)) < 1e-9


def test_physics_primitives_reject_non_finite_or_nonphysical_parameters():
    import pytest
    with pytest.raises(ValueError, match="finite"):
        fapar_from_lai([1.0, np.nan])
    with pytest.raises(ValueError, match="non-negative"):
        rue_growth_increment(-1.0, 15.0, .5, 1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        rue_growth_increment(2.0, np.inf, .5, 1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        root_zone_bucket_step(.2, np.nan, 3.0, .4)


def test_rue_matches_closed_form_reference_and_zero_radiation_limit():
    expected = 2.3 * .48 * 20.0 * .5
    actual = rue_growth_increment(2.3, 20.0, .5, 1.0, 1.0, par_fraction=.48)
    assert np.isclose(actual, expected)
    assert rue_growth_increment(2.3, 0.0, .5, 1.0, 1.0) == 0.0


def test_fapar_matches_beer_lambert_reference():
    lai = np.array([0.0, 1.0, 2.5])
    actual = fapar_from_lai(lai, extinction_coefficient=.6)
    expected = 1.0 - np.exp(-.6 * lai)
    assert np.allclose(actual, expected)
