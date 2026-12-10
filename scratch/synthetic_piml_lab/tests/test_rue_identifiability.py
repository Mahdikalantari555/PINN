import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from synthetic_piml_lab.rue_identifiability import analyze_rue_parameter_identifiability
from synthetic_piml_lab.simulator import SimulationConfig


def test_pairwise_rue_identifiability_returns_finite_profile_surface():
    config = SimulationConfig(n_fields=1, pixels_per_field=2, days=60,
                              cloud_probability=0.0, missing_probability=0.0)
    result = analyze_rue_parameter_identifiability(
        config, [301, 302],
        parameter_pairs=(("rue_g_mj", "ndvi_min"),),
        parameter_grids={
            "rue_g_mj": (2.0, 2.5, 3.0),
            "ndvi_min": (.08, .10, .12),
        },
    )
    surface = result["surfaces"][0]
    assert len(surface["objective_surface"]) == 9
    assert all(row["rmse"] >= 0 for row in surface["objective_surface"])
    assert surface["near_optimal_candidate_fraction"] > 0
    assert result["calibration_seeds"] == [301, 302]
    assert "not structural proof" in result["claim_boundary"]


def test_pairwise_rue_identifiability_rejects_duplicate_seeds_and_bad_pairs():
    config = SimulationConfig(n_fields=1, pixels_per_field=1, days=45)
    with pytest.raises(ValueError, match="unique"):
        analyze_rue_parameter_identifiability(config, [1, 1])
    with pytest.raises(ValueError, match="parameter_pairs"):
        analyze_rue_parameter_identifiability(
            config, [1], parameter_pairs=(("rue_g_mj", "rue_g_mj"),))
