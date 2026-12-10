import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from synthetic_piml_lab.ndvi_gap_benchmark import evaluate_ndvi_gap_strata
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_gap_benchmark_reports_each_gap_and_edge_position():
    bundle = generate_dataset(SimulationConfig(
        n_fields=2, pixels_per_field=3, days=80, seed=130,
        cloud_probability=0, missing_probability=.05))
    result = evaluate_ndvi_gap_strata(bundle, gap_lengths=(1, 4, 12), seed=8)
    assert result["gap_lengths_days"] == [1, 4, 12]
    assert len(result["results"]) == 9
    for row in result["results"]:
        assert row["n_targets"] == 2 * 3 * row["gap_days"]
        for method in row["methods"].values():
            assert 0 <= method["coverage"] <= 1
            if method["n_predicted"]:
                assert np.isfinite(method["metrics"]["rmse"])


def test_gap_benchmark_is_reproducible_and_rejects_invalid_gaps():
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=2,
                                                days=60, seed=131))
    first = evaluate_ndvi_gap_strata(bundle, (2, 5), seed=19)
    second = evaluate_ndvi_gap_strata(bundle, (2, 5), seed=19)
    assert first == second
    import pytest
    with pytest.raises(ValueError, match="unique"):
        evaluate_ndvi_gap_strata(bundle, (2, 2))
    with pytest.raises(ValueError, match="gap_lengths"):
        evaluate_ndvi_gap_strata(bundle, (60,))


def test_gap_benchmark_predicts_before_accessing_truth(monkeypatch):
    import synthetic_piml_lab.ndvi_gap_benchmark as module
    bundle = generate_dataset(SimulationConfig(n_fields=1, pixels_per_field=2,
                                                days=60, seed=132))
    flags = [0]
    linear = module.linear_interpolation_ndvi
    persistence = module.persistence_ndvi
    def linear_guard(*args, **kwargs):
        out = linear(*args, **kwargs)
        flags[0] += 1
        return out
    def persistence_guard(*args, **kwargs):
        out = persistence(*args, **kwargs)
        flags[0] += 1
        return out
    class Guarded:
        def training_view(self):
            return bundle.training_view()
        def evaluation_truth(self):
            assert flags[0] >= 2
            return bundle.evaluation_truth()
    monkeypatch.setattr(module, "linear_interpolation_ndvi", linear_guard)
    monkeypatch.setattr(module, "persistence_ndvi", persistence_guard)
    result = module.evaluate_ndvi_gap_strata(Guarded(), (3,), seed=4)
    assert len(result["results"]) == 3
