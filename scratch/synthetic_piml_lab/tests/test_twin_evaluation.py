import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from synthetic_piml_lab.simulator import SimulationConfig
from synthetic_piml_lab.twin_evaluation import evaluate_rue_cross_generator


def test_cross_generator_evaluation_freezes_primary_calibration_parameters():
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=65,
                           cloud_probability=0, missing_probability=.1)
    result = evaluate_rue_cross_generator(
        cfg, [301], [401, 402],
        parameter_grid={"rue_g_mj": (1.8, 2.4), "ndvi_min": (.1,), "ndvi_max": (.8,)},
    )
    assert result["calibration_generator"] == "primary_simulator"
    assert result["validation_generator"] == "independent_twin"
    assert result["calibration_seeds"] == [301]
    assert result["twin_validation_seeds"] == [401, 402]
    assert len(result["twin_validation"]) == 2
    assert result["twin_rmse_mean"] >= 0
    assert "not field-validated" in result["claim_boundary"]


def test_cross_generator_evaluation_rejects_seed_overlap():
    cfg = SimulationConfig(n_fields=1, pixels_per_field=1, days=45)
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_rue_cross_generator(cfg, [1], [1])
