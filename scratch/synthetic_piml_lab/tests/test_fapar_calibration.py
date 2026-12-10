import numpy as np
import pytest

from synthetic_piml_lab.fapar_calibration import (
    evaluate_fapar_proxy_calibration,
    fit_monotone_fapar_mapping,
    predict_monotone_fapar,
    _msavi2_from_reflectance,
)
from synthetic_piml_lab.independent_twin import generate_independent_twin
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_msavi2_matches_qi_1994_formula_and_rejects_invalid_reflectance():
    reflectance = np.zeros((1, 1, 2, 3), dtype=np.float64)
    reflectance[..., 1] = np.array([[[0.10, 0.20]]])
    reflectance[..., 2] = np.array([[[0.40, 0.60]]])
    red, nir = reflectance[..., 1], reflectance[..., 2]
    expected = .5 * (2 * nir + 1 - np.sqrt((2 * nir + 1) ** 2 - 8 * (nir - red)))
    np.testing.assert_allclose(_msavi2_from_reflectance(reflectance), expected)
    assert np.all(np.isfinite(_msavi2_from_reflectance(reflectance)))
    bad = reflectance.copy()
    bad[0, 0, 0, 1] = 1.2
    with pytest.raises(ValueError, match="reflectance fractions"):
        _msavi2_from_reflectance(bad)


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
        assert np.isfinite(report["isotonic_savi"]["rmse"])
        assert np.isfinite(report["isotonic_msavi2"]["rmse"])
        assert set(report["by_fapar_quartile"]).issubset({"q1", "q2", "q3", "q4"})
    assert "latent fAPAR is used only" in result["claim_boundary"]


def test_fapar_calibrator_rejects_insufficient_bins():
    with pytest.raises(ValueError, match="at least four bins"):
        fit_monotone_fapar_mapping(np.arange(5), np.linspace(0, 1, 5), bins=3)


def test_fapar_calibration_sweep_reports_paired_effects_and_rejects_seed_overlap():
    from synthetic_piml_lab.fapar_calibration import evaluate_fapar_calibration_seed_sweep
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=50, seed=830,
                           crop_types=("maize",), cloud_probability=0,
                           missing_probability=.05)
    result = evaluate_fapar_calibration_seed_sweep(
        cfg, [831, 832, 833], [841, 842, 843], [851, 852, 853], bins=8)
    for condition in ("primary_holdout", "twin_holdout"):
        effect = result["paired_effects"][condition]["isotonic_ndvi_minus_fixed_rmse"]
        assert effect["n_pairs"] == 3
        assert "not a significance test" in effect["interpretation"]
        assert result["aggregate"][condition]["fixed_linear"]["rmse"]["n_folds"] == 3
        assert result["aggregate"][condition]["isotonic_savi"]["rmse"]["n_folds"] == 3
        assert result["aggregate"][condition]["isotonic_msavi2"]["rmse"]["n_folds"] == 3
        assert result["paired_effects"][condition]["isotonic_savi_minus_fixed_rmse"]["n_pairs"] == 3
        assert result["paired_effects"][condition]["isotonic_msavi2_minus_fixed_rmse"]["n_pairs"] == 3
    with pytest.raises(ValueError, match="unique and disjoint"):
        evaluate_fapar_calibration_seed_sweep(
            cfg, [831, 832], [841, 842], [851, 831], bins=8)
