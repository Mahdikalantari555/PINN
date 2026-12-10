import ast
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from synthetic_piml_lab.independent_twin import generate_independent_twin
from synthetic_piml_lab.rue_baseline import evaluate_rue_baseline
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_independent_twin_is_reproducible_and_schema_compatible():
    cfg = SimulationConfig(n_fields=2, pixels_per_field=3, days=90, seed=121,
                           cloud_probability=.1, missing_probability=.15)
    a = generate_independent_twin(cfg)
    b = generate_independent_twin(cfg)
    assert a.observations.reflectance.shape == (2, 3, 90, 3)
    assert a.observations.weather.shape == (2, 90, 4)
    assert np.array_equal(a.observations.reflectance, b.observations.reflectance)
    assert np.array_equal(a.truth.biomass_g_m2, b.truth.biomass_g_m2)
    assert np.isfinite(a.truth.biomass_g_m2).all()
    assert np.isfinite(a.observations.reflectance).all()


def test_independent_twin_does_not_import_primary_physics_primitives():
    path = Path(__file__).resolve().parents[1] / "independent_twin.py"
    tree = ast.parse(path.read_text())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any(name.endswith(".physics") for name in imported)


def test_independent_twin_water_balance_closes_and_states_are_bounded():
    cfg = SimulationConfig(n_fields=3, pixels_per_field=5, days=120, seed=122,
                           cloud_probability=0, missing_probability=0)
    twin = generate_independent_twin(cfg)
    truth = twin.evaluation_truth()
    assert np.max(np.abs(truth.water_balance_error_mm)) < 1e-5
    assert np.all((truth.soil_water_fraction >= 0) & (truth.soil_water_fraction <= 1))
    assert np.all(truth.et_mm_day >= 0)
    assert np.all(truth.runoff_mm_day >= 0)
    assert np.all(np.diff(truth.phenology_phase.astype(np.int8), axis=-1) >= 0)


def test_primary_rue_baseline_can_be_scored_on_independent_twin():
    cfg = SimulationConfig(n_fields=2, pixels_per_field=3, days=100, seed=123,
                           cloud_probability=0, missing_probability=.1)
    twin = generate_independent_twin(cfg)
    result = evaluate_rue_baseline(twin)
    assert result["n_evaluated"] == 2 * 3 * 100
    assert np.isfinite(result["metrics"]["rmse"])
    assert "synthetic-only" in result["claim_boundary"]


def test_independent_twin_is_not_a_copy_of_primary_generator():
    cfg = SimulationConfig(n_fields=2, pixels_per_field=4, days=100, seed=124,
                           cloud_probability=0, missing_probability=0)
    primary = generate_dataset(cfg)
    twin = generate_independent_twin(cfg)
    assert not np.allclose(primary.truth.biomass_g_m2, twin.truth.biomass_g_m2)
    assert not np.allclose(primary.observations.weather, twin.observations.weather)


def test_independent_twin_drought_exposure_reduces_root_zone_water():
    common = dict(n_fields=2, pixels_per_field=4, days=120, seed=125,
                  stress_start_day=25, stress_duration_days=55,
                  stress_severity=.9, cloud_probability=0,
                  missing_probability=0)
    healthy = generate_independent_twin(SimulationConfig(**common, stress_type="none"))
    drought = generate_independent_twin(SimulationConfig(**common, stress_type="water"))
    window = slice(common["stress_start_day"],
                   common["stress_start_day"] + common["stress_duration_days"])
    assert drought.truth.soil_water_fraction[..., window].mean() < healthy.truth.soil_water_fraction[..., window].mean()
    assert drought.truth.stress_mask[..., window].all()
    assert not healthy.truth.stress_mask.any()
