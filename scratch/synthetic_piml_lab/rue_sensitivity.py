"""Local one-at-a-time sensitivity audit for analytical RUE parameters."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from .rue_baseline import estimate_rue_biomass
from .simulator import CROP_PARAMETERS, SimulationConfig, generate_dataset


DEFAULT_PARAMETERS = {
    "rue_g_mj": 2.5,
    "ndvi_min": .10,
    "ndvi_max": .80,
    "temperature_width_c": 11.0,
    "initial_soil_water_fraction": .29,
}


def analyze_rue_parameter_sensitivity(config: SimulationConfig, seeds,
                                      baseline_parameters: dict | None = None,
                                      *, relative_perturbations=(-.2, 0.0, .2)) -> dict:
    """Perturb one parameter at a time on fixed seeds; report local flatness.

    This is a local sensitivity screen, not a formal identifiability proof.
    Seeds are reused across candidates to reduce Monte Carlo comparison noise.
    """
    seed_list = tuple(int(s) for s in seeds)
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be a non-empty sequence of unique integers")
    perturbations = tuple(float(x) for x in relative_perturbations)
    if not perturbations or 0.0 not in perturbations or any(x <= -1 for x in perturbations):
        raise ValueError("relative_perturbations must include zero and be greater than -1")

    params = dict(DEFAULT_PARAMETERS)
    if baseline_parameters:
        unknown = set(baseline_parameters) - set(params)
        if unknown:
            raise ValueError(f"unsupported parameters: {sorted(unknown)}")
        params.update({k: float(v) for k, v in baseline_parameters.items()})
    bundles = [generate_dataset(replace(config, seed=s)) for s in seed_list]

    def pooled_rmse(candidate):
        error_sum = 0.0
        count = 0
        for bundle in bundles:
            prediction, _ = estimate_rue_biomass(
                bundle.training_view(),
                crop_rue_values=[CROP_PARAMETERS[name]["rue"] for name in bundle.config.crop_types],
                **candidate)
            truth = bundle.evaluation_truth().biomass_g_m2
            valid = np.isfinite(prediction) & np.isfinite(truth)
            error_sum += float(np.square(prediction[valid] - truth[valid]).sum())
            count += int(valid.sum())
        return float(np.sqrt(error_sum / count)) if count else float("inf")

    baseline_rmse = pooled_rmse(params)
    sensitivity = {}
    for name, base in params.items():
        curve = []
        for delta in perturbations:
            value = base * (1.0 + delta)
            if name == "initial_soil_water_fraction":
                value = min(value, .34)
            candidate = dict(params)
            candidate[name] = value
            if candidate["ndvi_max"] <= candidate["ndvi_min"]:
                continue
            curve.append({"relative_change": delta, "value": value,
                          "pooled_rmse": pooled_rmse(candidate)})
        values = np.asarray([row["pooled_rmse"] for row in curve], dtype=float)
        index = float((values.max() - values.min()) / max(baseline_rmse, 1e-8))
        sensitivity[name] = {
            "curve": curve,
            "relative_rmse_span": index,
            "local_status": "weakly_sensitive" if index < .02 else "responsive",
        }
    return {
        "application": "04_rue_informed_growth",
        "protocol": "one_at_a_time_local_parameter_sensitivity",
        "seeds": list(seed_list),
        "baseline_parameters": params,
        "baseline_pooled_rmse": baseline_rmse,
        "sensitivity": sensitivity,
        "interpretation": "weak local sensitivity indicates a flat objective in this neighborhood; it does not prove global non-identifiability",
        "claim_boundary": "synthetic-only; local parameter sensitivity on the primary generator",
    }
