"""Cross-generator evaluation: calibrate on primary, test on independent twin."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from .independent_twin import generate_independent_twin
from .rue_baseline import evaluate_rue_baseline
from .rue_calibration import calibrate_rue_baseline
from .simulator import SimulationConfig


def evaluate_rue_cross_generator(config: SimulationConfig,
                                 calibration_seeds,
                                 twin_validation_seeds,
                                 *, parameter_grid=None) -> dict:
    """Calibrate only on primary-generator seeds; freeze and score on twin seeds."""
    train = tuple(int(s) for s in calibration_seeds)
    test = tuple(int(s) for s in twin_validation_seeds)
    if not train or not test or len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError("both seed groups must be non-empty and internally unique")
    if set(train) & set(test):
        raise ValueError("calibration and twin validation seeds must be disjoint")

    calibration = calibrate_rue_baseline(
        config, train, tuple(s + 1000003 for s in train),
        parameter_grid=parameter_grid,
    )
    frozen = calibration["selected_parameters"]
    per_seed = []
    for seed in test:
        twin = generate_independent_twin(replace(config, seed=seed))
        scored = evaluate_rue_baseline(twin, **frozen)
        per_seed.append({"seed": seed, "metrics": scored["metrics"],
                         "n_evaluated": scored["n_evaluated"]})
    rmse = np.asarray([row["metrics"]["rmse"] for row in per_seed], dtype=float)
    return {
        "application": "04_rue_informed_growth",
        "protocol": "primary_generator_calibration_independent_twin_holdout",
        "calibration_generator": "primary_simulator",
        "validation_generator": "independent_twin",
        "calibration_seeds": list(train),
        "twin_validation_seeds": list(test),
        "selected_parameters": frozen,
        "primary_calibration_rmse": calibration["calibration_rmse"],
        "twin_validation": per_seed,
        "twin_rmse_mean": float(rmse.mean()),
        "twin_rmse_std": float(rmse.std(ddof=1)) if len(rmse) > 1 else 0.0,
        "interpretation": "cross-generator robustness diagnostic; not real-world validation",
        "claim_boundary": "synthetic-only; independent idealized generator, not field-validated",
    }
