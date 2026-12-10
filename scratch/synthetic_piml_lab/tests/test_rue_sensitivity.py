import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
from synthetic_piml_lab.rue_sensitivity import analyze_rue_parameter_sensitivity
from synthetic_piml_lab.simulator import SimulationConfig


def test_rue_sensitivity_is_reproducible_and_reports_local_parameter_curves():
    config = SimulationConfig(n_fields=1, pixels_per_field=2, days=60, seed=191)
    first = analyze_rue_parameter_sensitivity(
        config, [191, 192], relative_perturbations=(-.1, 0, .1))
    second = analyze_rue_parameter_sensitivity(
        config, [191, 192], relative_perturbations=(-.1, 0, .1))
    assert first == second
    assert set(first["sensitivity"]) == {
        "rue_g_mj", "initial_biomass_g_m2", "ndvi_min", "ndvi_max",
        "temperature_width_c", "initial_soil_water_fraction"}
    assert first["baseline_pooled_rmse"] >= 0
    for result in first["sensitivity"].values():
        assert len(result["curve"]) >= 2
        assert result["relative_rmse_span"] >= 0
        assert result["local_status"] in ("weakly_sensitive", "responsive")


def test_rue_sensitivity_rejects_duplicate_seeds_and_bad_perturbations():
    config = SimulationConfig(n_fields=1, pixels_per_field=1, days=45)
    with pytest.raises(ValueError, match="unique"):
        analyze_rue_parameter_sensitivity(config, [1, 1])
    with pytest.raises(ValueError, match="include zero"):
        analyze_rue_parameter_sensitivity(config, [1], relative_perturbations=(-.2, .2))
