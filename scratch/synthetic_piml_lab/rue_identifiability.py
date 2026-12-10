"""Pairwise profile-objective probes for RUE parameter identifiability.

This is a calibration-seed-only diagnostic. It reports objective ridges and
near-optimal parameter ranges; it is not a formal structural-identifiability
proof and must never consume final validation/test seeds.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
import numpy as np

from .rue_baseline import crop_prior_arrays, estimate_rue_biomass
from .simulator import SimulationConfig, generate_dataset


DEFAULT_PAIR_GRIDS = {
    "rue_g_mj": (1.8, 2.2, 2.5, 2.8, 3.2),
    "initial_biomass_g_m2": (20.0, 25.0, 30.0, 35.0, 40.0),
    "initial_soil_water_fraction": (.20, .24, .29, .32, .34),
    "ndvi_min": (.05, .075, .10, .125, .15),
    "temperature_width_c": (8.0, 9.5, 11.0, 12.5, 14.0),
}


def analyze_rue_parameter_identifiability(
    config: SimulationConfig,
    calibration_seeds,
    *,
    parameter_pairs=(("rue_g_mj", "initial_soil_water_fraction"),
                     ("rue_g_mj", "initial_biomass_g_m2"),
                     ("rue_g_mj", "ndvi_min")),
    parameter_grids: dict | None = None,
    near_optimal_tolerance: float = .01,
) -> dict:
    """Evaluate pairwise RMSE surfaces on fixed calibration seeds only."""
    seeds = tuple(int(s) for s in calibration_seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("calibration_seeds must be non-empty and unique")
    if not np.isfinite(near_optimal_tolerance) or near_optimal_tolerance < 0:
        raise ValueError("near_optimal_tolerance must be finite and non-negative")
    grids = DEFAULT_PAIR_GRIDS if parameter_grids is None else parameter_grids
    allowed = set(DEFAULT_PAIR_GRIDS)
    if set(grids) - allowed or any(not tuple(v) for v in grids.values()):
        raise ValueError("parameter_grids contains unsupported or empty parameter candidates")
    pairs = tuple(tuple(pair) for pair in parameter_pairs)
    if not pairs or any(len(pair) != 2 or pair[0] == pair[1]
                        or any(name not in grids for name in pair) for pair in pairs):
        raise ValueError("parameter_pairs must contain distinct supported parameter names")

    bundles = [generate_dataset(replace(config, seed=seed)) for seed in seeds]

    def pooled_rmse(params):
        total = 0.0
        count = 0
        for bundle in bundles:
            prediction, _ = estimate_rue_biomass(
                bundle.training_view(),
                **crop_prior_arrays(bundle.config.crop_types),
                **params)
            truth = bundle.evaluation_truth().biomass_g_m2
            valid = np.isfinite(prediction) & np.isfinite(truth)
            total += float(np.square(prediction[valid] - truth[valid]).sum())
            count += int(valid.sum())
        return float(np.sqrt(total / count)) if count else float("inf")

    surfaces = []
    for first, second in pairs:
        rows = []
        for x, y in product(grids[first], grids[second]):
            params = {first: float(x), second: float(y)}
            if params.get("ndvi_min", .1) >= params.get("ndvi_max", .8):
                continue
            rows.append({"x": float(x), "y": float(y),
                         "rmse": pooled_rmse(params)})
        best_rmse = min(row["rmse"] for row in rows)
        near = [row for row in rows
                if row["rmse"] <= best_rmse * (1.0 + near_optimal_tolerance)]
        near_x = [row["x"] for row in near]
        near_y = [row["y"] for row in near]
        surfaces.append({
            "parameters": [first, second],
            "x_values": [float(x) for x in grids[first]],
            "y_values": [float(y) for y in grids[second]],
            "objective_surface": rows,
            "best_rmse": best_rmse,
            "best_parameters": min(rows, key=lambda row: row["rmse"]),
            "near_optimal_tolerance": float(near_optimal_tolerance),
            "near_optimal_parameter_ranges": {
                first: [min(near_x), max(near_x)],
                second: [min(near_y), max(near_y)],
            },
            "near_optimal_candidate_fraction": float(len(near) / len(rows)),
            "interpretation": (
                "broad near-optimal range suggests weak practical identifiability "
                "within this grid" if len(near) > 1 else
                "single near-optimal grid point; expand/repeat grid before claiming identifiability"
            ),
        })
    return {
        "application": "04_rue_informed_growth",
        "protocol": "pairwise_profile_objective_on_calibration_seeds_only",
        "calibration_seeds": list(seeds),
        "surfaces": surfaces,
        "claim_boundary": "synthetic-only; finite-grid practical-identifiability diagnostic, not structural proof",
    }
