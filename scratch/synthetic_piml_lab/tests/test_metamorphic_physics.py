"""Metamorphic tests for physical behavior in the synthetic reference model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from synthetic_piml_lab.physics import root_zone_bucket_step, rue_growth_increment
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_rue_response_is_monotone_in_radiation_and_zero_at_zero_radiation():
    radiation = np.linspace(0.0, 30.0, 61)
    growth = rue_growth_increment(2.4, radiation, 0.65, 1.0, 1.0)
    assert np.all(np.diff(growth) >= -1e-12)
    assert growth[0] == 0.0


def test_root_zone_water_balance_closes_under_random_valid_forcing():
    rng = np.random.default_rng(20261210)
    capacity = rng.uniform(0.25, 0.48, 128)
    theta = rng.uniform(0.05, 1.0, 128) * (capacity - 0.04) + 0.04
    rain = rng.uniform(0.0, 45.0, 128)
    demand = rng.uniform(0.0, 12.0, 128)
    next_theta, actual_et, runoff, residual = root_zone_bucket_step(
        theta, rain, demand, capacity, root_depth_mm=900.0, theta_min=0.04)
    assert np.all(next_theta >= 0.04)
    assert np.all(next_theta <= capacity)
    assert np.all(actual_et <= demand + 1e-12)
    assert np.all(runoff >= 0.0)
    assert np.max(np.abs(residual)) < 1e-9


def test_thermal_time_phenology_phase_does_not_reverse_without_management_reset():
    bundle = generate_dataset(SimulationConfig(
        n_fields=3, pixels_per_field=4, days=150, seed=92,
        cloud_probability=0.0, missing_probability=0.0))
    phase = bundle.evaluation_truth().phenology_phase
    assert np.all(np.diff(phase.astype(np.int8), axis=-1) >= 0)


def test_drought_forcing_reduces_soil_water_during_exposure_window():
    common = dict(n_fields=2, pixels_per_field=6, days=140, seed=93,
                  stress_start_day=35, stress_duration_days=65,
                  stress_severity=0.9, cloud_probability=0.0,
                  missing_probability=0.0)
    healthy = generate_dataset(SimulationConfig(**common, stress_type="none"))
    drought = generate_dataset(SimulationConfig(**common, stress_type="water"))
    window = slice(common["stress_start_day"],
                   common["stress_start_day"] + common["stress_duration_days"])
    healthy_water = healthy.evaluation_truth().soil_water_fraction[..., window]
    drought_water = drought.evaluation_truth().soil_water_fraction[..., window]
    assert float(drought_water.mean()) < float(healthy_water.mean())


def test_no_stress_scenario_is_invariant_to_unused_stress_severity():
    base = dict(n_fields=2, pixels_per_field=4, days=100, seed=111,
                stress_type="none", cloud_probability=0.0,
                missing_probability=0.0)
    low = generate_dataset(SimulationConfig(**base, stress_severity=0.0))
    high = generate_dataset(SimulationConfig(**base, stress_severity=1.0))
    assert np.array_equal(low.truth.biomass_g_m2, high.truth.biomass_g_m2)
    assert np.array_equal(low.truth.lai, high.truth.lai)
    assert np.array_equal(low.truth.soil_water_fraction, high.truth.soil_water_fraction)


def test_heat_stress_reduces_biomass_relative_to_same_seed_control():
    common = dict(n_fields=3, pixels_per_field=5, days=140, seed=112,
                  stress_start_day=35, stress_duration_days=70,
                  stress_severity=0.9, cloud_probability=0.0,
                  missing_probability=0.0)
    healthy = generate_dataset(SimulationConfig(**common, stress_type="none"))
    heat = generate_dataset(SimulationConfig(**common, stress_type="heat"))
    window = slice(35, 105)
    assert float(heat.truth.biomass_g_m2[..., window].mean()) < float(
        healthy.truth.biomass_g_m2[..., window].mean())


def test_nutrient_stress_reduces_canopy_and_ndvi_relative_to_control():
    common = dict(n_fields=2, pixels_per_field=6, days=130, seed=113,
                  stress_start_day=30, stress_duration_days=70,
                  stress_severity=0.9, cloud_probability=0.0,
                  missing_probability=0.0)
    healthy = generate_dataset(SimulationConfig(**common, stress_type="none"))
    nutrient = generate_dataset(SimulationConfig(**common, stress_type="nutrient"))
    window = slice(30, 100)
    assert float(nutrient.truth.lai[..., window].mean()) < float(
        healthy.truth.lai[..., window].mean())
    assert float(nutrient.truth.ndvi[..., window].mean()) < float(
        healthy.truth.ndvi[..., window].mean())
