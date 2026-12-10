import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dataclasses import fields
import numpy as np
import pytest
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset

def test_reproducible_shapes_and_truth_isolation():
    cfg = SimulationConfig(n_fields=3, pixels_per_field=5, days=90, seed=7)
    a, b = generate_dataset(cfg), generate_dataset(cfg)
    obs, truth = a.training_view(), a.evaluation_truth()
    assert obs.reflectance.shape == (3, 5, 90, 3)
    assert obs.weather.shape == (3, 90, 4)
    assert truth.biomass_g_m2.shape == (3, 5, 90)
    assert np.array_equal(obs.reflectance, b.observations.reflectance)
    assert np.array_equal(truth.biomass_g_m2, b.truth.biomass_g_m2)
    assert "stress_mask" not in {f.name for f in fields(obs)}
    assert "biomass_g_m2" not in {f.name for f in fields(obs)}

def test_noise_and_missingness_do_not_change_latent_truth():
    base = SimulationConfig(n_fields=2, pixels_per_field=4, days=90, seed=11)
    noisy = SimulationConfig(n_fields=2, pixels_per_field=4, days=90, seed=11,
        optical_noise_std=.08, cloud_probability=.8, missing_probability=.7)
    a, b = generate_dataset(base), generate_dataset(noisy)
    assert np.array_equal(a.truth.biomass_g_m2, b.truth.biomass_g_m2)
    assert np.array_equal(a.truth.lai, b.truth.lai)
    assert not np.array_equal(a.observations.reflectance, b.observations.reflectance)

def test_water_stress_suppresses_growth_under_paired_seed():
    common = dict(n_fields=2, pixels_per_field=8, days=120, seed=21,
        stress_start_day=35, stress_duration_days=45, stress_severity=.8)
    healthy = generate_dataset(SimulationConfig(**common, stress_type="none"))
    stressed = generate_dataset(SimulationConfig(**common, stress_type="water"))
    h = healthy.truth.biomass_g_m2[:, :, -2]
    s = stressed.truth.biomass_g_m2[:, :, -2]
    assert np.mean(s) < np.mean(h)
    assert np.mean(stressed.observations.weather[:, 35:80, 2]) < np.mean(healthy.observations.weather[:, 35:80, 2])
    assert stressed.truth.stress_mask.sum() == 2 * 8 * 45

def test_ground_truth_accessor_returns_independent_subset():
    bundle = generate_dataset(SimulationConfig(n_fields=3, pixels_per_field=4, days=90))
    obs = bundle.training_view(np.array([0, 2]))
    truth = bundle.evaluation_truth(np.array([0, 2]))
    assert obs.reflectance.shape[0] == truth.biomass_g_m2.shape[0] == 2
    assert not np.shares_memory(truth.biomass_g_m2, bundle.truth.biomass_g_m2)

def test_invalid_config_fails_early():
    with pytest.raises(ValueError, match="days"):
        SimulationConfig(days=10).validate()
    with pytest.raises(ValueError, match="stress_severity"):
        SimulationConfig(stress_severity=1.5).validate()

def test_zero_severity_is_not_labeled_as_active_stress():
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=2,
        days=60, stress_type="heat", stress_start_day=10,
        stress_duration_days=20, stress_severity=0.0))
    assert not bundle.truth.stress_mask.any()

def test_heat_stress_suppresses_growth_and_latent_states_stay_bounded():
    common = dict(n_fields=2, pixels_per_field=6, days=120, seed=31,
        stress_start_day=40, stress_duration_days=30, stress_severity=.75)
    healthy = generate_dataset(SimulationConfig(**common, stress_type="none"))
    stressed = generate_dataset(SimulationConfig(**common, stress_type="heat"))
    assert np.mean(stressed.truth.biomass_g_m2[:, :, -2]) < np.mean(healthy.truth.biomass_g_m2[:, :, -2])
    assert np.mean(stressed.observations.weather[:, 40:70, 1]) > np.mean(healthy.observations.weather[:, 40:70, 1])
    assert np.mean(stressed.observations.weather[:, 40:70, 3]) > np.mean(healthy.observations.weather[:, 40:70, 3])
    assert np.all((stressed.truth.soil_water_fraction >= .04) &
                  (stressed.truth.soil_water_fraction <= .46))
    assert np.isfinite(stressed.truth.ndvi).all()

def test_cloud_contamination_is_observed_but_missing_acquisitions_are_masked():
    cloudy = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=3,
        days=60, cloud_probability=1.0, missing_probability=0.0, seed=4))
    assert cloudy.truth.cloud_mask.all()
    assert not cloudy.truth.missing_mask.any()
    assert cloudy.observations.observation_mask.all()
    missing = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=3,
        days=60, cloud_probability=0.0, missing_probability=1.0, seed=4))
    assert not missing.truth.cloud_mask.any()
    assert missing.truth.missing_mask.all()
    assert not missing.observations.observation_mask.any()


def test_default_healthy_config_allows_short_simulation():
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=2, days=45))
    assert bundle.observations.reflectance.shape == (1, 2, 45, 3)
    assert not bundle.truth.stress_mask.any()


def test_active_stress_must_overlap_simulation_window():
    with pytest.raises(ValueError, match="active stress window"):
        SimulationConfig(days=45, stress_type="water", stress_start_day=55).validate()


def test_config_rejects_non_finite_noise_and_heterogeneity():
    with pytest.raises(ValueError, match="optical_noise_std"):
        SimulationConfig(optical_noise_std=float("nan")).validate()
    with pytest.raises(ValueError, match="spatial_heterogeneity"):
        SimulationConfig(spatial_heterogeneity=float("inf")).validate()


def test_stress_exposure_and_effective_impact_are_distinct():
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=3,
        days=60, stress_type="nutrient", stress_start_day=10,
        stress_duration_days=12, stress_severity=.5))
    truth = bundle.truth
    assert truth.stress_mask[:, :, 10:22].all()
    assert truth.stress_effective_mask[:, :, 10:22].all()
    assert np.allclose(truth.stress_impact_factor[:, :, 10:22], .5)
    assert np.allclose(truth.stress_impact_factor[:, :, :10], 1.0)
    assert np.array_equal(truth.stress_effective_mask, truth.stress_mask & (truth.stress_impact_factor < .9))


def test_nutrient_stress_has_an_observable_canopy_and_ndvi_pathway():
    common = dict(n_fields=2, pixels_per_field=5, days=100, seed=71,
        stress_start_day=20, stress_duration_days=45, stress_severity=.8,
        cloud_probability=0.0, missing_probability=0.0)
    healthy = generate_dataset(SimulationConfig(**common, stress_type="none"))
    nutrient = generate_dataset(SimulationConfig(**common, stress_type="nutrient"))
    window = (slice(None), slice(None), slice(25, 60))
    assert np.mean(nutrient.truth.biomass_g_m2[window]) < np.mean(healthy.truth.biomass_g_m2[window])
    assert np.mean(nutrient.truth.lai[window]) < np.mean(healthy.truth.lai[window])
    assert np.mean(nutrient.truth.ndvi[window]) < np.mean(healthy.truth.ndvi[window])
