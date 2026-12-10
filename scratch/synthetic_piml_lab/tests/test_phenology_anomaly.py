import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from synthetic_piml_lab.phenology_anomaly import detect_phenology_anomalies
from synthetic_piml_lab.simulator import ObservationDataset, SimulationConfig, generate_dataset


def test_detector_does_not_flag_trough_or_normal_decline():
    bundle = generate_dataset(SimulationConfig(
        n_fields=2, pixels_per_field=8, days=180, seed=151,
        crop_types=("maize",), cloud_probability=0, missing_probability=.05))
    result = detect_phenology_anomalies(bundle.training_view(), min_peers=3)
    phase = result["phase"]
    anomaly = result["anomaly_mask"]
    assert not anomaly[phase == result["phase_codes"]["trough"]].any()
    assert not anomaly[phase == result["phase_codes"]["decline"]].any()
    assert np.isfinite(result["score"]).all()


def test_detector_flags_suppressed_greenup_for_one_pixel_against_field_peers():
    bundle = generate_dataset(SimulationConfig(
        n_fields=1, pixels_per_field=10, days=180, seed=152,
        crop_types=("maize",), cloud_probability=0, missing_probability=0))
    original = bundle.training_view()
    baseline = detect_phenology_anomalies(original, min_peers=3)
    greenup = np.flatnonzero(baseline["phase"][0, 0] == baseline["phase_codes"]["greenup"])
    assert greenup.size >= 3

    reflectance = original.reflectance.copy()
    red = reflectance[0, 0, greenup, 1]
    reflectance[0, 0, greenup, 2] = red * 1.05
    modified = ObservationDataset(
        reflectance, original.weather, original.observation_mask,
        original.day_index, original.crop_domain)
    result = detect_phenology_anomalies(modified, min_peers=3, threshold=2.5)
    assert result["anomaly_mask"][0, 0, greenup].any()


def test_detector_is_deterministic_and_validates_threshold():
    import pytest
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=5,
                                                days=90, seed=153))
    a = detect_phenology_anomalies(bundle.training_view())
    b = detect_phenology_anomalies(bundle.training_view())
    assert np.array_equal(a["anomaly_mask"], b["anomaly_mask"])
    assert np.array_equal(a["score"], b["score"])
    with pytest.raises(ValueError, match="threshold"):
        detect_phenology_anomalies(bundle.training_view(), threshold=0)
