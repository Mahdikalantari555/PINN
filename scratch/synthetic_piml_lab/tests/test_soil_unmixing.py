import numpy as np
import pytest

from synthetic_piml_lab.independent_twin import generate_independent_twin
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset
from synthetic_piml_lab.soil_unmixing import estimate_soil_specific_fvc


def _true_fvc(bundle, twin=False):
    cover = 1.0 - np.exp(-0.62 * bundle.evaluation_truth().lai)
    return cover ** 0.85 if twin else cover


@pytest.mark.parametrize("generator", ["primary", "twin"])
def test_soil_specific_fvc_reports_generator_specific_transfer_behavior(generator):
    cfg = SimulationConfig(
        n_fields=2, pixels_per_field=8, days=180, seed=1901,
        crop_types=("maize", "wheat", "sugarcane"),
        cloud_probability=0.0, missing_probability=0.04,
        optical_noise_std=0.001,
    )
    bundle = (generate_dataset(cfg) if generator == "primary"
              else generate_independent_twin(cfg))
    result = estimate_soil_specific_fvc(
        bundle.training_view().reflectance,
        bundle.training_view().observation_mask,
        min_observations=20,
    )
    truth = _true_fvc(bundle, twin=(generator == "twin"))
    valid = np.isfinite(result["fvc"])
    rmse = float(np.sqrt(np.mean((result["fvc"][valid] - truth[valid]) ** 2)))
    assert valid.mean() > 0.95
    assert np.all(result["fvc"][valid] >= 0.0)
    assert np.all(result["fvc"][valid] <= 1.0)
    if generator == "primary":
        assert rmse < 0.12
    else:
        # Preserve the observed independent-operator failure as a regression
        # diagnostic; do not relax the threshold or relabel this as transfer.
        assert 0.18 < rmse < 0.26


def test_oracle_clear_mask_is_an_upper_bound_not_a_model_input():
    cfg = SimulationConfig(
        n_fields=2, pixels_per_field=6, days=150, seed=1902,
        crop_types=("sugarcane",), cloud_probability=0.25,
        missing_probability=0.02, optical_noise_std=0.003,
    )
    bundle = generate_dataset(cfg)
    obs = bundle.training_view()
    truth = bundle.evaluation_truth()
    unfiltered = estimate_soil_specific_fvc(
        obs.reflectance, obs.observation_mask, min_observations=20)
    oracle_clear = obs.observation_mask & ~truth.cloud_mask
    qa_clear = obs.clear_observation_mask
    qa_filtered = estimate_soil_specific_fvc(
        obs.reflectance, qa_clear, min_observations=20)
    oracle_filtered = estimate_soil_specific_fvc(
        obs.reflectance, oracle_clear, min_observations=20)
    target = _true_fvc(bundle)
    errors = []
    for result in (unfiltered, qa_filtered, oracle_filtered):
        mask = np.isfinite(result["fvc"])
        errors.append(float(np.sqrt(np.mean((result["fvc"][mask] - target[mask]) ** 2))))
    # Imperfect model-facing QA should improve over acquisition-only masking.
    # Evaluator-only cloud truth is an oracle upper bound, never a model input.
    assert errors[1] < errors[0]
    assert errors[2] < errors[1]


def test_unidentifiable_endmembers_fail_closed():
    reflectance = np.full((1, 2, 12, 3), 0.2, dtype=np.float32)
    valid = np.ones((1, 2, 12), dtype=bool)
    result = estimate_soil_specific_fvc(reflectance, valid, min_observations=6)
    assert not result["identifiable"].any()
    assert np.isnan(result["fvc"]).all()


def test_soil_specific_fvc_rejects_bad_shapes_and_quantiles():
    with pytest.raises(ValueError, match="shape"):
        estimate_soil_specific_fvc(np.zeros((2, 3, 4)), np.ones((2, 3, 4)))
    with pytest.raises(ValueError, match="quantiles"):
        estimate_soil_specific_fvc(
            np.zeros((1, 1, 8, 3)), np.ones((1, 1, 8), dtype=bool),
            soil_quantile=0.9, vegetation_quantile=0.1,
        )



def test_cloud_qa_commission_and_omission_rates_are_explicit():
    cfg = SimulationConfig(
        n_fields=8, pixels_per_field=10, days=100, seed=1903,
        crop_types=("sugarcane",), cloud_probability=0.25,
        missing_probability=0.0, optical_noise_std=0.0,
        cloud_qa_false_negative_rate=0.10,
        cloud_qa_false_positive_rate=0.02,
    )
    bundle = generate_dataset(cfg)
    obs = bundle.training_view()
    truth = bundle.evaluation_truth()
    flagged = obs.cloud_qa_mask
    cloud = truth.cloud_mask
    omission = float(np.mean(~flagged[cloud]))
    commission = float(np.mean(flagged[~cloud]))
    assert 0.08 < omission < 0.12
    assert 0.015 < commission < 0.025
    assert np.array_equal(obs.clear_observation_mask, obs.observation_mask & ~flagged)


def test_changing_qa_error_rates_does_not_change_process_or_sensor_truth():
    common = dict(
        n_fields=2, pixels_per_field=4, days=80, seed=1904,
        crop_types=("maize",), cloud_probability=0.2,
        missing_probability=0.05, optical_noise_std=0.002,
    )
    good_qa = generate_dataset(SimulationConfig(
        **common, cloud_qa_false_negative_rate=0.0,
        cloud_qa_false_positive_rate=0.0))
    inverted_qa = generate_dataset(SimulationConfig(
        **common, cloud_qa_false_negative_rate=1.0,
        cloud_qa_false_positive_rate=1.0))
    np.testing.assert_array_equal(
        good_qa.evaluation_truth().biomass_g_m2,
        inverted_qa.evaluation_truth().biomass_g_m2,
    )
    np.testing.assert_array_equal(
        good_qa.training_view().reflectance,
        inverted_qa.training_view().reflectance,
    )
    assert not np.array_equal(
        good_qa.training_view().cloud_qa_mask,
        inverted_qa.training_view().cloud_qa_mask,
    )


def test_fvc_accepts_nan_fill_outside_valid_mask_and_negative_surface_reflectance():
    reflectance = np.zeros((1, 1, 8, 3), dtype=np.float32)
    reflectance[..., 0] = 0.08
    reflectance[..., 1] = 0.10
    reflectance[..., 2] = np.linspace(0.12, 0.55, 8)
    valid = np.ones((1, 1, 8), dtype=bool)
    # A valid, small negative corrected reflectance must not be clipped/rejected.
    reflectance[0, 0, 0, 0] = -0.015
    # A NaN representing fill is allowed only where the caller masks it.
    reflectance[0, 0, 7, :] = np.nan
    valid[0, 0, 7] = False
    result = estimate_soil_specific_fvc(
        reflectance, valid, min_observations=6)
    assert np.isfinite(result["fvc"][0, 0, :7]).all()
    assert np.isnan(result["fvc"][0, 0, 7])
    with pytest.raises(ValueError, match="valid reflectance samples must be finite"):
        bad_valid = valid.copy()
        bad_valid[0, 0, 7] = True
        estimate_soil_specific_fvc(reflectance, bad_valid, min_observations=6)


def test_fvc_endmember_support_can_fail_closed_without_bare_soil_or_dense_vegetation():
    # A low/high quantile always exists, but this trajectory never reaches
    # sufficiently distinct soil and dense-green states under these declared
    # application thresholds. The estimator must not silently call it FVC.
    red = np.full(18, 0.12, dtype=np.float32)
    nir = np.linspace(0.135, 0.17, 18, dtype=np.float32)
    reflectance = np.zeros((1, 1, 18, 3), dtype=np.float32)
    reflectance[..., 0] = 0.08
    reflectance[0, 0, :, 1] = red
    reflectance[0, 0, :, 2] = nir
    valid = np.ones((1, 1, 18), dtype=bool)

    result = estimate_soil_specific_fvc(
        reflectance, valid, min_observations=6,
        soil_ndvi_max=0.05, vegetation_ndvi_min=0.50,
    )
    assert not result["soil_support_ok"][0, 0]
    assert not result["vegetation_support_ok"][0, 0]
    assert not result["identifiable"][0, 0]
    assert np.isnan(result["fvc"]).all()


def test_fvc_endmember_support_thresholds_are_optional_and_reported():
    reflectance = np.zeros((1, 1, 12, 3), dtype=np.float32)
    reflectance[..., 0] = 0.08
    reflectance[..., 1] = 0.10
    reflectance[..., 2] = np.linspace(0.12, 0.60, 12)
    valid = np.ones((1, 1, 12), dtype=bool)

    result = estimate_soil_specific_fvc(
        reflectance, valid, min_observations=6,
        soil_ndvi_max=0.20, vegetation_ndvi_min=0.60,
    )
    assert result["endmember_support_ok"][0, 0]
    assert result["identifiable"][0, 0]
    assert result["ndvi_valid_observations"][0, 0] == 12
    assert result["ndvi_endmember_contrast"][0, 0] > 0.4


def test_fvc_ndvi_uses_signed_denominator_and_excludes_near_zero_from_endmember_fit():
    reflectance = np.zeros((1, 1, 8, 3), dtype=np.float32)
    reflectance[..., 1] = -0.20
    reflectance[..., 2] = -0.10
    valid = np.ones((1, 1, 8), dtype=bool)
    result = estimate_soil_specific_fvc(reflectance, valid, min_observations=6)
    assert result["ndvi_valid_observations"][0, 0] == 8
    assert result["soil_endmember_ndvi"][0, 0] == pytest.approx(-1.0 / 3.0)

    reflectance[..., 2] = 0.20  # red + NIR is safely nonzero
    reflectance[0, 0, :4, 2] = 0.20
    reflectance[0, 0, 4:, 2] = 0.200000001  # effectively zero denominator
    reflectance[0, 0, 4:, 1] = -0.20
    result = estimate_soil_specific_fvc(reflectance, valid, min_observations=6)
    assert result["ndvi_valid_observations"][0, 0] == 4
    assert not result["identifiable"][0, 0]
