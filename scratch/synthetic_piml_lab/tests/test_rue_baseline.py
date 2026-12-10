import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
from synthetic_piml_lab.rue_baseline import estimate_rue_biomass, evaluate_rue_baseline
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_rue_baseline_returns_finite_non_decreasing_biomass():
    bundle = generate_dataset(SimulationConfig(n_fields=2, pixels_per_field=4,
        days=90, seed=41, missing_probability=.2))
    prediction, growth = estimate_rue_biomass(bundle.training_view())
    assert prediction.shape == growth.shape == (2, 4, 90)
    assert np.isfinite(prediction).all()
    assert np.all(growth >= 0)
    assert np.all(np.diff(prediction, axis=-1) >= -1e-6)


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
