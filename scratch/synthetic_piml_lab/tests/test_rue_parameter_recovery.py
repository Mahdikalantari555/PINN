import numpy as np

from synthetic_piml_lab.rue_parameter_recovery import evaluate_rue_parameter_recovery
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_oracle_rue_recovery_is_exact_and_proxy_path_is_separately_reported():
    cfg = SimulationConfig(
        n_fields=2, pixels_per_field=3, days=90, seed=711,
        crop_types=("maize",), cloud_probability=0,
        missing_probability=0, spatial_heterogeneity=0.1,
    )
    bundle = generate_dataset(cfg)
    result = evaluate_rue_parameter_recovery(bundle)

    assert result["oracle"]["valid_pixels"] == 6
    assert result["oracle"]["metrics"]["rmse"] < 1e-5
    assert result["observation_proxy"]["valid_pixels"] > 0
    assert np.isfinite(result["observation_proxy"]["metrics"]["rmse"])
    assert "simulator-only latent" in result["oracle"]["input_contract"]
    assert "NDVI-threshold" in result["observation_proxy"]["input_contract"]
    assert "not a model input" in result["claim_boundary"]


def test_rue_truth_arrays_are_evaluator_only_and_have_expected_shapes():
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=45, seed=712,
                           crop_types=("wheat",), cloud_probability=0)
    bundle = generate_dataset(cfg)
    obs = bundle.training_view()
    truth = bundle.evaluation_truth()
    assert not hasattr(obs, "fapar")
    assert truth.fapar.shape == (1, 2, 45)
    assert truth.apar_mj_m2_day.shape == (1, 2, 45)
    assert truth.rue_g_mj.shape == (1, 2, 45)
    assert truth.growth_g_m2_day.shape == (1, 2, 45)
    assert np.all(truth.fapar >= 0) and np.all(truth.fapar <= 1)


def test_oracle_rue_recovery_works_for_independent_twin_equations_too():
    from synthetic_piml_lab.independent_twin import generate_independent_twin
    cfg = SimulationConfig(n_fields=1, pixels_per_field=3, days=75, seed=713,
                           crop_types=("sugarcane",), cloud_probability=0,
                           missing_probability=0)
    bundle = generate_independent_twin(cfg)
    result = evaluate_rue_parameter_recovery(bundle)
    assert result["oracle"]["valid_pixels"] == 3
    assert result["oracle"]["metrics"]["rmse"] < 1e-5
    assert np.isfinite(result["observation_proxy"]["metrics"]["rmse"])
