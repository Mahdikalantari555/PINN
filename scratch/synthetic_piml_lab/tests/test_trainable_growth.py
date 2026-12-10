import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from synthetic_piml_lab.independent_twin import generate_independent_twin
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset
from synthetic_piml_lab.trainable_growth import compare_trainable_growth_models


def test_matched_nn_and_physics_regularized_model_train_on_cpu_and_hold_out_twin():
    cfg = SimulationConfig(n_fields=2, pixels_per_field=3, days=65, seed=171,
                           crop_types=("maize",), cloud_probability=0,
                           missing_probability=.1)
    train = generate_dataset(cfg)
    validation = generate_independent_twin(SimulationConfig(
        n_fields=1, pixels_per_field=3, days=65, seed=172,
        crop_types=("maize",), cloud_probability=0, missing_probability=.1))
    result = compare_trainable_growth_models(train, validation, epochs=8, seed=9)
    assert set(result["models"]) == {"nn", "pinn"}
    for model in result["models"].values():
        assert model["n_validation"] == 195
        assert np.isfinite(model["metrics"]["rmse"])
        assert np.isfinite(model["final_losses"]["total_loss"])
    assert result["models"]["pinn"]["physics_weight"] > 0
    assert result["models"]["pinn"]["final_losses"]["physics_loss"] > 0
    assert result["models"]["nn"]["physics_weight"] == 0
    assert result["models"]["nn"]["final_losses"]["physics_loss"] == 0


def test_trainable_growth_rejects_unknown_model_kind():
    from synthetic_piml_lab.trainable_growth import train_growth_model
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=45)
    bundle = generate_dataset(cfg)
    with pytest.raises(ValueError, match="model_kind"):
        train_growth_model(bundle, bundle, model_kind="transformer", epochs=1)


def test_generalization_report_separates_same_generator_from_independent_twin():
    from synthetic_piml_lab.trainable_growth import compare_growth_generalization
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=60, seed=181,
                           crop_types=("maize",), cloud_probability=0,
                           missing_probability=.05)
    training = generate_dataset(cfg)
    same = generate_dataset(SimulationConfig(
        n_fields=1, pixels_per_field=2, days=60, seed=182,
        crop_types=("maize",), cloud_probability=0, missing_probability=.05))
    twin = generate_independent_twin(SimulationConfig(
        n_fields=1, pixels_per_field=2, days=60, seed=183,
        crop_types=("maize",), cloud_probability=0, missing_probability=.05))
    result = compare_growth_generalization(training, same, twin, epochs=3, seed=2)
    assert result["in_domain"]["models"]["nn"]["n_validation"] == 120
    assert result["cross_generator"]["models"]["pinn"]["n_validation"] == 120
