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



def test_multiseed_growth_sweep_reports_in_domain_and_twin_uncertainty():
    from synthetic_piml_lab.trainable_growth import evaluate_growth_seed_sweep
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=50,
                           crop_types=("maize",), cloud_probability=0,
                           missing_probability=.05)
    result = evaluate_growth_seed_sweep(
        cfg, train_seeds=[401, 402], validation_seeds=[501, 502], epochs=2)
    assert len(result["folds"]) == 2
    for condition in ("in_domain", "cross_generator"):
        for model in ("nn", "pinn", "pinn_misspecified"):
            rmse = result["aggregate"][condition][model]["rmse"]
            assert rmse["n_folds"] == 2
            assert np.isfinite(rmse["mean"])
            assert np.isfinite(rmse["std"])
    assert "small-sample robustness" in result["claim_boundary"]
    for condition in ("in_domain", "cross_generator"):
        assert result["paired_effects"][condition]["piml_minus_nn_rmse"]["n_pairs"] == 2
        assert result["paired_effects"][condition]["wrong_physics_minus_correct_rmse"]["n_pairs"] == 2
        assert "not a significance test" in result["paired_effects"][condition]["piml_minus_nn_rmse"]["interpretation"]
        assert set(result["folds"][0][condition]["models"]) == {"nn", "pinn", "pinn_misspecified"}


def test_multiseed_growth_sweep_rejects_overlapping_seed_groups():
    from synthetic_piml_lab.trainable_growth import evaluate_growth_seed_sweep
    cfg = SimulationConfig(n_fields=1, pixels_per_field=1, days=45)
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_growth_seed_sweep(
            cfg, train_seeds=[1, 2], validation_seeds=[2, 3], epochs=1)


def test_misspecified_physics_is_explicit_negative_control():
    from synthetic_piml_lab.trainable_growth import compare_physics_negative_control
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=50, seed=191,
                           crop_types=("maize",), cloud_probability=0,
                           missing_probability=.05)
    training = generate_dataset(cfg)
    validation = generate_independent_twin(SimulationConfig(
        n_fields=1, pixels_per_field=2, days=50, seed=192,
        crop_types=("maize",), cloud_probability=0, missing_probability=.05))
    result = compare_physics_negative_control(
        training, validation, epochs=2, seed=7, physics_weight=1.0)
    assert set(result["models"]) == {"nn", "pinn", "pinn_misspecified"}
    assert result["models"]["pinn"]["physics_is_negative_control"] is False
    assert result["models"]["pinn_misspecified"]["physics_is_negative_control"] is True
    assert result["models"]["pinn"]["final_losses"]["physics_loss"] > 0
    assert result["models"]["pinn_misspecified"]["final_losses"]["physics_loss"] > 0
    assert result["models"]["nn"]["physics_weight"] == 0
    assert "falsification" in result["claim_boundary"]
