import numpy as np
import pytest

from synthetic_piml_lab.fapar_calibration import (
    evaluate_fapar_proxy_calibration,
    fit_monotone_fapar_mapping,
    predict_monotone_fapar,
)
from synthetic_piml_lab.independent_twin import generate_independent_twin
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_monotone_fapar_calibrator_is_bounded_and_monotonic():
    x = np.linspace(-0.2, 0.9, 400)
    y = np.clip((x - 0.05) / 0.72, 0, 1)
    mapping = fit_monotone_fapar_mapping(x, y, bins=20)
    prediction = predict_monotone_fapar(np.linspace(-1, 1, 300), mapping)
    assert np.all(np.isfinite(prediction))
    assert np.all((prediction >= 0) & (prediction <= 1))
    assert np.all(np.diff(prediction) >= -1e-12)


def test_fapar_calibration_reports_primary_and_independent_twin_holdouts():
    cfg = SimulationConfig(n_fields=1, pixels_per_field=3, days=60, seed=821,
                           crop_types=("maize",), cloud_probability=0,
                           missing_probability=.05)
    training = generate_dataset(cfg)
    primary_validation = generate_dataset(SimulationConfig(
        n_fields=1, pixels_per_field=3, days=60, seed=822,
        crop_types=("maize",), cloud_probability=0, missing_probability=.05))
    twin_validation = generate_independent_twin(SimulationConfig(
        n_fields=1, pixels_per_field=3, days=60, seed=823,
        crop_types=("maize",), cloud_probability=0, missing_probability=.05))
    result = evaluate_fapar_proxy_calibration(
        training, {"primary_holdout": primary_validation, "twin_holdout": twin_validation},
        bins=8)
    assert set(result["validation"]) == {"primary_holdout", "twin_holdout"}
    for report in result["validation"].values():
        assert report["n"] == 180
        assert np.isfinite(report["fixed_linear"]["rmse"])
        assert np.isfinite(report["isotonic_calibrated"]["rmse"])
    assert "latent fAPAR is used only" in result["claim_boundary"]


def test_fapar_calibrator_rejects_insufficient_bins():
    with pytest.raises(ValueError, match="at least four bins"):
        fit_monotone_fapar_mapping(np.arange(5), np.linspace(0, 1, 5), bins=3)
