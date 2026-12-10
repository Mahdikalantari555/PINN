"""Train-seed-only calibration for the analytical RUE baseline.

Calibration uses synthetic latent biomass from explicitly designated calibration
seeds. Validation seeds are evaluated only after parameters are frozen. This is
a supervised synthetic calibration protocol, not a claim of field calibration.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
import numpy as np

from .metrics import regression_metrics
from .rue_baseline import estimate_rue_biomass
from .simulator import CROP_PARAMETERS, SimulationConfig, generate_dataset


DEFAULT_GRID = {
    "rue_g_mj": (1.2, 1.8, 2.4, 3.0, 3.6),
    "ndvi_min": (0.05, 0.10, 0.15),
    "ndvi_max": (0.65, 0.75, 0.85),
    "temperature_width_c": (8.0, 11.0, 14.0),
    "initial_soil_water_fraction": (0.22, 0.29, 0.34),
}


def calibrate_rue_baseline(
    config: SimulationConfig,
    calibration_seeds,
    validation_seeds,
    *,
    parameter_grid: dict | None = None,
) -> dict:
    """Select RUE parameters on calibration seeds and report frozen holdout.

    Every calibration seed is generated independently. Validation seeds must
    be disjoint and are not accessed until the best parameter set is fixed.
    The objective is pooled biomass RMSE over calibration seeds.
    """
    train_seeds = tuple(int(s) for s in calibration_seeds)
    test_seeds = tuple(int(s) for s in validation_seeds)
    if not train_seeds or not test_seeds:
        raise ValueError("calibration_seeds and validation_seeds must be non-empty")
    if len(set(train_seeds)) != len(train_seeds) or len(set(test_seeds)) != len(test_seeds):
        raise ValueError("seed lists must contain unique integers")
    if set(train_seeds) & set(test_seeds):
        raise ValueError("calibration and validation seeds must be disjoint")

    grid = DEFAULT_GRID if parameter_grid is None else parameter_grid
    keys = tuple(grid)
    if not keys or any(not grid[k] for k in keys):
        raise ValueError("parameter_grid must contain non-empty candidate sequences")
    allowed = {"rue_g_mj", "ndvi_min", "ndvi_max",
               "temperature_width_c", "initial_soil_water_fraction"}
    if set(keys) - allowed:
        raise ValueError(f"unsupported calibration parameters: {sorted(set(keys)-allowed)}")

    train_bundles = [generate_dataset(replace(config, seed=s)) for s in train_seeds]
    best = None
    records = []
    for values in product(*(grid[k] for k in keys)):
        params = dict(zip(keys, map(float, values)))
        if params.get("ndvi_max", 0.8) <= params.get("ndvi_min", 0.1):
            continue
        squared_error = 0.0
        count = 0
        for bundle in train_bundles:
            prediction, _ = estimate_rue_biomass(
                bundle.training_view(),
                crop_rue_values=[CROP_PARAMETERS[name]["rue"] for name in bundle.config.crop_types],
                **params)
            truth = bundle.evaluation_truth().biomass_g_m2
            valid = np.isfinite(prediction) & np.isfinite(truth)
            squared_error += float(np.square(prediction[valid] - truth[valid]).sum())
            count += int(valid.sum())
        rmse = float(np.sqrt(squared_error / count)) if count else float("inf")
        records.append({"parameters": params, "calibration_rmse": rmse})
        if best is None or rmse < best["calibration_rmse"]:
            best = records[-1]

    if best is None:
        raise ValueError("parameter grid contains no physically valid candidates")

    # Validation data are generated only after selection; no holdout metric
    # participates in candidate ranking or tie-breaking.
    validation = []
    default_validation = []
    for seed in test_seeds:
        bundle = generate_dataset(replace(config, seed=seed))
        observations = bundle.training_view()
        prediction, _ = estimate_rue_biomass(
            observations,
            crop_rue_values=[CROP_PARAMETERS[name]["rue"] for name in bundle.config.crop_types],
            **best["parameters"])
        default_prediction, _ = estimate_rue_biomass(
            observations,
            crop_rue_values=[CROP_PARAMETERS[name]["rue"] for name in bundle.config.crop_types])
        truth = bundle.evaluation_truth().biomass_g_m2
        validation.append({"seed": seed,
                           "metrics": regression_metrics(truth.ravel(), prediction.ravel())})
        default_validation.append({"seed": seed,
                                   "metrics": regression_metrics(truth.ravel(), default_prediction.ravel())})
    validation_rmse = np.asarray([x["metrics"]["rmse"] for x in validation], dtype=float)
    default_rmse = np.asarray([x["metrics"]["rmse"] for x in default_validation], dtype=float)
    return {
        "application": "04_rue_informed_growth",
        "protocol": "synthetic_supervised_train_seed_calibration_frozen_seed_holdout",
        "calibration_seeds": list(train_seeds),
        "validation_seeds": list(test_seeds),
        "selected_parameters": best["parameters"],
        "calibration_rmse": best["calibration_rmse"],
        "validation": validation,
        "default_validation": default_validation,
        "default_validation_rmse_mean": float(default_rmse.mean()),
        "calibrated_minus_default_rmse": float(validation_rmse.mean() - default_rmse.mean()),
        "validation_rmse_mean": float(validation_rmse.mean()),
        "validation_rmse_std": float(validation_rmse.std(ddof=1)) if len(validation_rmse) > 1 else 0.0,
        "candidate_count": len(records),
        "claim_boundary": "synthetic-only; calibrated to this generator, not crop- or field-validated",
    }
