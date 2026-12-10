import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
torch = pytest.importorskip("torch")

from synthetic_piml_lab.simulator import SimulationConfig
from synthetic_piml_lab.transfer_experiments import evaluate_crop_and_generator_transfer


def test_cross_crop_transfer_reports_same_crop_and_target_crop_holdouts():
    cfg = SimulationConfig(n_fields=1, pixels_per_field=2, days=60,
                           crop_types=("maize",), cloud_probability=0,
                           missing_probability=.05)
    result = evaluate_crop_and_generator_transfer(
        cfg, source_crop="maize", target_crop="wheat",
        validation_seed=221, epochs=5, seed=4)
    assert result["source_crop"] == "maize"
    assert result["target_crop"] == "wheat"
    assert result["training_generator"] == "primary_simulator"
    assert result["validation_generator"] == "independent_twin"
    assert result["cross_crop_twin"]["models"]["nn"]["n_validation"] == 120
    assert result["cross_crop_twin"]["models"]["pinn"]["n_validation"] == 120


def test_cross_crop_transfer_rejects_same_or_unknown_crop():
    cfg = SimulationConfig(n_fields=1, pixels_per_field=1, days=45)
    with pytest.raises(ValueError, match="must differ"):
        evaluate_crop_and_generator_transfer(
            cfg, source_crop="maize", target_crop="maize",
            validation_seed=1, epochs=1)
    with pytest.raises(ValueError, match="supported"):
        evaluate_crop_and_generator_transfer(
            cfg, source_crop="unknown", target_crop="wheat",
            validation_seed=1, epochs=1)
