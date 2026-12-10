"""Controlled crop/environment transfer probes for trainable growth models."""
from __future__ import annotations

from dataclasses import replace
from .independent_twin import generate_independent_twin
from .simulator import CROP_PARAMETERS, SimulationConfig, generate_dataset
from .trainable_growth import compare_trainable_growth_models


def evaluate_crop_and_generator_transfer(config: SimulationConfig, *,
                                         source_crop: str,
                                         target_crop: str,
                                         validation_seed: int,
                                         epochs: int = 50,
                                         seed: int = 42) -> dict:
    """Train on one crop/primary generator; test same-crop and target-crop twins."""
    if source_crop not in CROP_PARAMETERS or target_crop not in CROP_PARAMETERS:
        raise ValueError("source_crop and target_crop must be supported crop names")
    if source_crop == target_crop:
        raise ValueError("target_crop must differ from source_crop for a transfer test")
    source_config = replace(config, crop_types=(source_crop,), seed=config.seed)
    same_crop_config = replace(config, crop_types=(source_crop,), seed=validation_seed)
    target_crop_config = replace(config, crop_types=(target_crop,), seed=validation_seed + 1)

    training = generate_dataset(source_config)
    same_crop_twin = generate_independent_twin(same_crop_config)
    target_crop_twin = generate_independent_twin(target_crop_config)
    same_crop = compare_trainable_growth_models(
        training, same_crop_twin, epochs=epochs, seed=seed)
    cross_crop = compare_trainable_growth_models(
        training, target_crop_twin, epochs=epochs, seed=seed)
    return {
        "application": "07_physics_informed_transfer",
        "source_crop": source_crop,
        "target_crop": target_crop,
        "training_generator": "primary_simulator",
        "validation_generator": "independent_twin",
        "same_crop_twin": same_crop,
        "cross_crop_twin": cross_crop,
        "interpretation": "separates generator shift from crop shift only partially; both validation sets use the independent twin",
        "claim_boundary": "synthetic-only; cross-generator/cross-crop stress test, not real transfer validation",
    }
