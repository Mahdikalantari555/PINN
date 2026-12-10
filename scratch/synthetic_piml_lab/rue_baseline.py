"""Transparent analytical RUE baseline for synthetic biomass estimation.

The fAPAR-from-NDVI mapping is an empirical proxy, not a universal law.
This baseline intentionally omits explicit senescence, harvest and stress
responses; its purpose is a transparent comparator, not a complete crop model.
"""
from __future__ import annotations
import numpy as np
from .metrics import regression_metrics
from .physics import rue_growth_increment
from .reconstruction import linear_interpolation_ndvi


def estimate_rue_biomass(observations, *, rue_g_mj: float = 2.5,
                         initial_biomass_g_m2: float = 30.0,
                         ndvi_min: float = 0.10, ndvi_max: float = 0.80,
                         par_fraction: float = 0.48) -> tuple[np.ndarray, np.ndarray]:
    """Estimate biomass from optical observations and radiation only.

    Inputs are the model-facing ObservationDataset. Output arrays have shape
    [field, pixel, day]. Missing NDVI is linearly interpolated in time, so this
    is an offline reconstruction baseline, not a causal forecast.
    """
    for name, value in (("rue_g_mj", rue_g_mj),
                        ("initial_biomass_g_m2", initial_biomass_g_m2),
                        ("ndvi_min", ndvi_min), ("ndvi_max", ndvi_max),
                        ("par_fraction", par_fraction)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if rue_g_mj < 0 or initial_biomass_g_m2 < 0:
        raise ValueError("RUE and initial biomass must be non-negative")
    if ndvi_max <= ndvi_min:
        raise ValueError("ndvi_max must be greater than ndvi_min")
    if not 0 <= par_fraction <= 1:
        raise ValueError("par_fraction must be in [0, 1]")

    ndvi = linear_interpolation_ndvi(observations.reflectance,
                                    observations.observation_mask)
    fapar_proxy = np.clip((ndvi - ndvi_min) / (ndvi_max - ndvi_min), 0.0, 1.0)
    # A pixel with no valid optical acquisitions receives zero inferred fAPAR.
    fapar_proxy = np.nan_to_num(fapar_proxy, nan=0.0, posinf=0.0, neginf=0.0)
    global_radiation = np.asarray(observations.weather[..., 0], dtype=np.float64)
    growth = rue_growth_increment(
        rue_g_mj, global_radiation[:, None, :], fapar_proxy,
        temperature_factor=1.0, water_factor=1.0,
        nutrient_factor=1.0, par_fraction=par_fraction,
    )
    biomass = initial_biomass_g_m2 + np.cumsum(growth, axis=-1)
    return biomass.astype(np.float32), growth.astype(np.float32)


def evaluate_rue_baseline(bundle, **parameters) -> dict:
    """Predict first; access evaluator-only biomass truth only for scoring."""
    observations = bundle.training_view()
    prediction, growth = estimate_rue_biomass(observations, **parameters)
    truth = bundle.evaluation_truth()
    valid = np.isfinite(prediction) & np.isfinite(truth.biomass_g_m2)
    return {
        "application": "04_rue_informed_growth",
        "method": "fixed_rue_empirical_ndvi_fapar",
        "evaluation_target": "synthetic latent biomass (g dry matter m-2)",
        "n_evaluated": int(valid.sum()),
        "metrics": regression_metrics(truth.biomass_g_m2[valid], prediction[valid]),
        "mean_daily_growth_g_m2": float(np.mean(growth)),
        "parameters": {
            "rue_g_mj": float(parameters.get("rue_g_mj", 2.5)),
            "initial_biomass_g_m2": float(parameters.get("initial_biomass_g_m2", 30.0)),
            "ndvi_min": float(parameters.get("ndvi_min", 0.10)),
            "ndvi_max": float(parameters.get("ndvi_max", 0.80)),
            "par_fraction": float(parameters.get("par_fraction", 0.48)),
        },
        "known_omissions": ["senescence", "harvest", "explicit stress response", "crop-specific RUE"],
        "claim_boundary": "synthetic-only; analytical baseline, not validated crop growth model",
    }
