import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from synthetic_piml_lab.experiments import evaluate_ndvi_reconstruction
from synthetic_piml_lab.simulator import SimulationConfig, generate_dataset


def test_ndvi_reconstruction_experiment_scores_only_missing_dates():
    bundle = generate_dataset(SimulationConfig(n_fields=2, pixels_per_field=6,
        days=90, seed=18, cloud_probability=.2, missing_probability=.15))
    result = evaluate_ndvi_reconstruction(bundle)
    assert result["application"] == "10_ndvi_reconstruction"
    assert result["missing_target_count"] == int(bundle.truth.missing_mask.sum())
    for method in result["methods"].values():
        assert method["n_evaluated"] > 0
        assert method["metrics"]["n"] == method["n_evaluated"]
    assert result["claim_boundary"].startswith("synthetic-only")
