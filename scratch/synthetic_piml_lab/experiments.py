"""First headless experiment adapter: synthetic NDVI gap reconstruction."""
from __future__ import annotations
import numpy as np
from .metrics import regression_metrics
from .reconstruction import linear_interpolation_ndvi, persistence_ndvi


def evaluate_ndvi_reconstruction(bundle) -> dict:
    """Compare simple interpolation baselines on held-out missing acquisitions.

    Only the model-facing observation view is passed to the predictors.
    Ground truth is accessed afterward and only to score predictions.
    """
    observations = bundle.training_view()
    truth = bundle.evaluation_truth()
    linear = linear_interpolation_ndvi(observations.reflectance, observations.observation_mask)
    persistence = persistence_ndvi(observations.reflectance, observations.observation_mask)
    target = truth.ndvi
    evaluation_mask = truth.missing_mask
    methods = {}
    for name, prediction in (("linear_interpolation", linear), ("persistence", persistence)):
        valid = evaluation_mask & np.isfinite(target) & __import__("numpy").isfinite(prediction)
        n = int(valid.sum())
        methods[name] = {
            "n_evaluated": n,
            "metrics": regression_metrics(target[valid], prediction[valid]) if n else None,
        }
    return {
        "application": "10_ndvi_reconstruction",
        "evaluation_target": "synthetic latent NDVI at missing acquisition dates",
        "missing_target_count": int(evaluation_mask.sum()),
        "methods": methods,
        "claim_boundary": "synthetic-only; no real-world reconstruction claim",
    }
