"""Controlled contiguous-gap evaluation for NDVI trajectory reconstruction."""
from __future__ import annotations

import numpy as np
from .metrics import regression_metrics
from .reconstruction import linear_interpolation_ndvi, persistence_ndvi
from .simulator import ObservationDataset


def evaluate_ndvi_gap_strata(bundle, gap_lengths=(1, 3, 5, 10, 20),
                             *, seed: int = 1701) -> dict:
    """Score reconstruction inside artificial gaps, stratified by gap and position.

    Artificially hidden dates are excluded from model-facing acquisition masks.
    Latent NDVI is accessed only after both methods have generated predictions.
    Interior gaps receive a random per-pixel start; edge gaps test extrapolation.
    """
    observations = bundle.training_view()
    n_days = observations.reflectance.shape[2]
    lengths = tuple(int(x) for x in gap_lengths)
    if not lengths or any(x < 1 or x >= n_days for x in lengths):
        raise ValueError("gap_lengths must be non-empty integers in [1, n_days)")
    if len(set(lengths)) != len(lengths):
        raise ValueError("gap_lengths must be unique")
    rng = np.random.default_rng(seed)
    results = []

    for gap in lengths:
        if gap + 2 > n_days:
            raise ValueError(f"gap length {gap} leaves no interior placement")
        placements = ("interior", "left_edge", "right_edge")
        for placement in placements:
            mask = observations.observation_mask.copy()
            hidden = np.zeros(mask.shape, dtype=bool)
            for fi in range(mask.shape[0]):
                for pi in range(mask.shape[1]):
                    if placement == "interior":
                        start = int(rng.integers(1, n_days - gap))
                    elif placement == "left_edge":
                        start = 0
                    else:
                        start = n_days - gap
                    hidden[fi, pi, start:start + gap] = True
            mask[hidden] = False
            masked_observations = ObservationDataset(
                reflectance=observations.reflectance,
                weather=observations.weather,
                observation_mask=mask,
                day_index=observations.day_index,
                crop_domain=observations.crop_domain,
            )
            predictions = {
                "linear_interpolation": linear_interpolation_ndvi(
                    masked_observations.reflectance, masked_observations.observation_mask),
                "persistence": persistence_ndvi(
                    masked_observations.reflectance, masked_observations.observation_mask),
            }
            # Evaluator-only target is accessed after both predictions exist.\n            target = bundle.evaluation_truth().ndvi
            method_results = {}
            target_count = int(hidden.sum())
            for name, prediction in predictions.items():
                valid = hidden & np.isfinite(target) & np.isfinite(prediction)
                n_valid = int(valid.sum())
                method_results[name] = {
                    "n_predicted": n_valid,
                    "coverage": float(n_valid / target_count) if target_count else 0.0,
                    "metrics": regression_metrics(target[valid], prediction[valid]) if n_valid else None,
                }
            results.append({
                "gap_days": gap,
                "placement": placement,
                "n_targets": target_count,
                "methods": method_results,
            })

    return {
        "application": "10_ndvi_reconstruction",
        "protocol": "artificial_contiguous_gap_stratified_reconstruction",
        "gap_lengths_days": list(lengths),
        "placements": ["interior", "left_edge", "right_edge"],
        "results": results,
        "claim_boundary": "synthetic-only; controlled missing-date benchmark, not real-world reconstruction validation",
    }
