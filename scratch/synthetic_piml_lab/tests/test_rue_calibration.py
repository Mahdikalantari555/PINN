import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import numpy as np
from synthetic_piml_lab.rue_calibration import calibrate_rue_baseline
from synthetic_piml_lab.simulator import SimulationConfig


def test_rue_calibration_uses_disjoint_train_and_frozen_validation_seeds():
    config = SimulationConfig(n_fields=1, pixels_per_field=2, days=60,
                              cloud_probability=0.0, missing_probability=0.0)
    grid = {
        "rue_g_mj": (1.5, 2.5),
        "initial_biomass_g_m2": (20.0, 30.0),
        "ndvi_min": (0.10,),
        "ndvi_max": (0.80,),
    }
    result = calibrate_rue_baseline(config, [101, 102], [201, 202],
                                    parameter_grid=grid)
    assert result["calibration_seeds"] == [101, 102]
    assert result["validation_seeds"] == [201, 202]
    assert result["candidate_count"] == 4
    assert result["selected_parameters"]["rue_g_mj"] in grid["rue_g_mj"]
    assert result["selected_parameters"]["initial_biomass_g_m2"] in grid["initial_biomass_g_m2"]
    assert len(result["validation"]) == 2
    assert result["validation_rmse_mean"] >= 0
    assert result["default_validation_rmse_mean"] >= 0
    assert len(result["default_validation"]) == 2
    assert np.isfinite(result["calibrated_minus_default_rmse"])
    assert "not crop- or field-validated" in result["claim_boundary"]


def test_rue_calibration_rejects_seed_overlap_and_empty_grid():
    config = SimulationConfig(n_fields=1, pixels_per_field=1, days=45)
    with pytest.raises(ValueError, match="disjoint"):
        calibrate_rue_baseline(config, [1, 2], [2, 3])
    with pytest.raises(ValueError, match="non-empty"):
        calibrate_rue_baseline(config, [1], [2], parameter_grid={"rue_g_mj": ()})
