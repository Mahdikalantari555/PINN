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
