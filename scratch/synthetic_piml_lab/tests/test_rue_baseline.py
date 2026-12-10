import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
from synthetic_piml_lab.rue_baseline import estimate_rue_biomass, evaluate_rue_baseline
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_rue_baseline_returns_finite_nonnegative_biomass_and_growth():
    bundle = generate_dataset(SimulationConfig(n_fields=2, pixels_per_field=4,
        days=90, seed=41, missing_probability=.2))
    prediction, growth = estimate_rue_biomass(bundle.training_view())
    assert prediction.shape == growth.shape == (2, 4, 90)
    assert np.isfinite(prediction).all()
    assert np.all(growth >= 0)
    assert np.all(prediction >= 0)


def test_rue_baseline_rejects_invalid_parameters():
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=2, days=60))
    with pytest.raises(ValueError, match="non-negative"):
        estimate_rue_biomass(bundle.training_view(), rue_g_mj=-1)
    with pytest.raises(ValueError, match="ndvi_max"):
        estimate_rue_biomass(bundle.training_view(), ndvi_min=.8, ndvi_max=.1)


def test_rue_evaluator_predicts_before_accessing_hidden_biomass(monkeypatch):
    import synthetic_piml_lab.rue_baseline as module
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=3, days=60, seed=8))
    class GuardedBundle:
        config = bundle.config
        def training_view(self):
            return bundle.training_view()
        def evaluation_truth(self):
            assert prediction_finished[0]
            return bundle.evaluation_truth()
    prediction_finished = [False]
    original = module.estimate_rue_biomass
    def prediction_guard(*args, **kwargs):
        result = original(*args, **kwargs)
        prediction_finished[0] = True
        return result
    monkeypatch.setattr(module, "estimate_rue_biomass", prediction_guard)
    result = evaluate_rue_baseline(GuardedBundle())
    assert result["application"] == "04_rue_informed_growth"
    assert result["n_evaluated"] == 180
    assert result["claim_boundary"].startswith("synthetic-only")


def test_rue_baseline_detects_persistent_harvest_like_vi_drop():
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=4,
        days=120, seed=51, cloud_probability=0.0, missing_probability=0.0))
    prediction, _, diagnostics = estimate_rue_biomass(bundle.training_view(), return_diagnostics=True)
    assert np.mean(prediction[:, :, -1]) < np.mean(prediction[:, :, -5])
    assert 1 <= diagnostics["harvest_events_detected"] <= 4
    assert diagnostics["harvest_event_day_min"] >= int(.85 * 120)


def test_rue_baseline_responds_to_water_deficit_forcing():
    common = dict(n_fields=2, pixels_per_field=5, days=120, seed=61,
        stress_start_day=25, stress_duration_days=60, stress_severity=.9,
        cloud_probability=0.0, missing_probability=0.0)
    healthy = generate_dataset(SimulationConfig(**common, stress_type="none"))
    drought = generate_dataset(SimulationConfig(**common, stress_type="water"))
    healthy_prediction, _ = estimate_rue_biomass(healthy.training_view())
    drought_prediction, _ = estimate_rue_biomass(drought.training_view())
    assert np.mean(drought_prediction[:, :, -2]) < np.mean(healthy_prediction[:, :, -2])


def test_rue_seed_sweep_is_reproducible_and_reports_variance():
    from synthetic_piml_lab.rue_baseline import evaluate_rue_baseline_seeds
    config = SimulationConfig(n_fields=1, pixels_per_field=2, days=60, seed=10)
    first = evaluate_rue_baseline_seeds(config, [10, 11])
    second = evaluate_rue_baseline_seeds(config, [10, 11])
    assert first == second
    assert first["aggregate"]["rmse"]["n_seeds"] == 2
    assert first["aggregate"]["rmse"]["std"] >= 0
    assert first["claim_boundary"].startswith("synthetic-only")


def test_rue_seed_sweep_rejects_empty_or_duplicate_seeds():
    from synthetic_piml_lab.rue_baseline import evaluate_rue_baseline_seeds
    config = SimulationConfig(n_fields=1, pixels_per_field=2, days=60)
    with pytest.raises(ValueError, match="unique integers"):
        evaluate_rue_baseline_seeds(config, [])
    with pytest.raises(ValueError, match="unique integers"):
        evaluate_rue_baseline_seeds(config, [1, 1])


def test_rue_evaluator_uses_crop_specific_rue_priors():
    bundle = generate_dataset(SimulationConfig(
        n_fields=3, pixels_per_field=2, days=75, seed=88,
        crop_types=("maize", "wheat", "sugarcane"),
        cloud_probability=0.0, missing_probability=0.0))
    from dataclasses import replace
    observations = replace(bundle.training_view(), crop_domain=np.array([0, 1, 2]))
    crop_aware, _ = estimate_rue_biomass(
        observations, crop_rue_values=(2.8, 2.2, 2.4))
    uniform, _ = estimate_rue_biomass(
        observations, crop_rue_values=(2.5, 2.5, 2.5))
    assert crop_aware.shape == uniform.shape == (3, 2, 75)
    assert not np.allclose(crop_aware, uniform)
    with pytest.raises(ValueError, match="crop_domain"):
        estimate_rue_biomass(observations, crop_rue_values=(2.8, 2.2))
