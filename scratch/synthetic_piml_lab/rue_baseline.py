"""Transparent analytical RUE baseline for synthetic biomass estimation.

The fAPAR-from-NDVI mapping is an empirical proxy, not a universal law.
This baseline uses synthetic crop-specific RUE priors, simple temperature and
bucket-water limitation factors, VI-derived senescence and a thermal-time-gated
persistent VI-drop harvest heuristic. Within-crop RUE variation, nutrient
response and empirical VI-to-fAPAR calibration remain omitted; it is not a
calibrated crop model.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from .metrics import regression_metrics
from .physics import root_zone_bucket_step, rue_growth_increment
from .reconstruction import linear_interpolation_ndvi
from .simulator import CROP_PARAMETERS, generate_dataset


def estimate_rue_biomass(observations, *, rue_g_mj: float = 2.5,
                         initial_biomass_g_m2: float = 30.0,
                         ndvi_min: float = 0.10, ndvi_max: float = 0.80,
                         par_fraction: float = 0.48,
                         initial_soil_water_fraction: float = 0.29,
                         soil_water_capacity: float = 0.34,
                         root_depth_mm: float = 1000.0,
                         temperature_optimum_c: float = 29.0,
                         temperature_width_c: float = 11.0,
                         crop_rue_values=None,
                         crop_maturity_tt_values=None,
                         crop_tbase_values=None,
                         return_diagnostics: bool = False):
    """Estimate biomass from optical observations and meteorological forcing.

    Inputs are the model-facing ObservationDataset. When crop_rue_values is
    supplied, rue_g_mj is a global multiplier centered at 2.5 g/MJ applied to
    crop-specific synthetic RUE priors. Output arrays have shape
    [field, pixel, day]. Missing NDVI is linearly interpolated in time, so this
    is an offline reconstruction baseline, not a causal forecast.
    """
    for name, value in (("rue_g_mj", rue_g_mj),
                        ("initial_biomass_g_m2", initial_biomass_g_m2),
                        ("ndvi_min", ndvi_min), ("ndvi_max", ndvi_max),
                        ("par_fraction", par_fraction),
                        ("initial_soil_water_fraction", initial_soil_water_fraction),
                        ("soil_water_capacity", soil_water_capacity),
                        ("root_depth_mm", root_depth_mm),
                        ("temperature_optimum_c", temperature_optimum_c),
                        ("temperature_width_c", temperature_width_c)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if rue_g_mj < 0 or initial_biomass_g_m2 < 0:
        raise ValueError("RUE and initial biomass must be non-negative")
    if ndvi_max <= ndvi_min:
        raise ValueError("ndvi_max must be greater than ndvi_min")
    if not 0 <= par_fraction <= 1:
        raise ValueError("par_fraction must be in [0, 1]")
    if root_depth_mm <= 0 or temperature_width_c <= 0:
        raise ValueError("root_depth_mm and temperature_width_c must be positive")
    if not 0.04 <= initial_soil_water_fraction <= soil_water_capacity <= 1.0:
        raise ValueError("soil water must satisfy theta_min <= initial <= capacity <= 1")

    ndvi = linear_interpolation_ndvi(observations.reflectance,
                                    observations.observation_mask)
    fapar_proxy = np.clip((ndvi - ndvi_min) / (ndvi_max - ndvi_min), 0.0, 1.0)
    # A pixel with no valid optical acquisitions receives zero inferred fAPAR.
    fapar_proxy = np.nan_to_num(fapar_proxy, nan=0.0, posinf=0.0, neginf=0.0)
    global_radiation = np.asarray(observations.weather[..., 0], dtype=np.float64)
    mean_temperature = np.asarray(observations.weather[..., 1], dtype=np.float64)
    precipitation = np.asarray(observations.weather[..., 2], dtype=np.float64)
    et0 = np.asarray(observations.weather[..., 3], dtype=np.float64)
    canopy_coefficient = np.clip(.35 + .85 * fapar_proxy, .2, 1.3)
    et_demand = et0[:, None, :] * canopy_coefficient
    soil_water = np.full(fapar_proxy.shape[:2], initial_soil_water_fraction, dtype=np.float64)
    water_factor = np.zeros_like(fapar_proxy)
    for day in range(fapar_proxy.shape[-1]):
        soil_water, _, _, _ = root_zone_bucket_step(
            soil_water, precipitation[:, None, day], et_demand[:, :, day],
            soil_water_capacity, root_depth_mm=root_depth_mm, theta_min=.04,
        )
        water_factor[:, :, day] = np.clip((soil_water - .08) / .22, 0.0, 1.0)
    temperature_factor = np.exp(
        -((mean_temperature[:, None, :] - temperature_optimum_c) / temperature_width_c) ** 2
    )
    if crop_rue_values is None:
        effective_rue = rue_g_mj
    else:
        crop_values = np.asarray(crop_rue_values, dtype=np.float64)
        if crop_values.ndim != 1 or not np.isfinite(crop_values).all() or np.any(crop_values <= 0):
            raise ValueError("crop_rue_values must be a finite positive 1-D sequence")
        domains = np.asarray(observations.crop_domain, dtype=np.int64)
        if np.any(domains < 0) or np.any(domains >= len(crop_values)):
            raise ValueError("crop_domain indices do not match crop_rue_values")
        # rue_g_mj remains a global calibration multiplier around 2.5 g/MJ.
        effective_rue = crop_values[domains, None, None] * (rue_g_mj / 2.5)
    growth = rue_growth_increment(
        effective_rue, global_radiation[:, None, :], fapar_proxy,
        temperature_factor=temperature_factor, water_factor=water_factor,
        nutrient_factor=1.0, par_fraction=par_fraction,
    )
    # Median smoothing suppresses isolated cloud/noise excursions before
    # interpreting a vegetation-index decline as senescence or harvest.
    padded_fapar = np.pad(fapar_proxy, ((0, 0), (0, 0), (2, 2)), mode="edge")
    fapar_smooth = np.median(
        np.lib.stride_tricks.sliding_window_view(padded_fapar, 5, axis=-1), axis=-1
    )
    fapar_change = np.diff(fapar_smooth, axis=-1, prepend=fapar_smooth[..., :1])
    lagged_fapar = np.concatenate(
        (np.repeat(fapar_smooth[..., :1], 5, axis=-1), fapar_smooth[..., :-5]), axis=-1
    )
    sustained_decline = fapar_smooth < (lagged_fapar - 0.015)
    senescence_rate = np.where(sustained_decline, 0.0075, 0.0015)
    harvest_candidates = np.zeros_like(fapar_proxy, dtype=bool)
    # Gate management-event detection by estimated thermal-time maturity when
    # crop priors are available; this avoids calling ordinary early senescence
    # a harvest. This remains a synthetic crop-prior assumption.
    harvest_eligible = np.ones_like(fapar_proxy, dtype=bool)
    if crop_maturity_tt_values is not None and crop_tbase_values is not None:
        maturity_values = np.asarray(crop_maturity_tt_values, dtype=np.float64)
        tbase_values = np.asarray(crop_tbase_values, dtype=np.float64)
        domains = np.asarray(observations.crop_domain, dtype=np.int64)
        if (maturity_values.ndim != 1 or tbase_values.ndim != 1
                or len(maturity_values) != len(tbase_values)
                or np.any(maturity_values <= 0)
                or not np.isfinite(maturity_values).all()
                or not np.isfinite(tbase_values).all()
                or np.any(domains < 0) or np.any(domains >= len(maturity_values))):
            raise ValueError("crop maturity and base-temperature priors must be finite and match crop domains")
        field_maturity = maturity_values[domains][:, None]
        field_tbase = tbase_values[domains][:, None]
        thermal_progress = np.cumsum(
            np.maximum(mean_temperature - field_tbase, 0.0), axis=-1
        ) / field_maturity
        harvest_eligible = np.broadcast_to(
            thermal_progress[:, None, :] >= .90, fapar_proxy.shape)
    # Detect a persistent level shift, not a single-day negative spike.
    for day in range(5, fapar_proxy.shape[-1] - 2):
        pre_level = np.median(fapar_smooth[..., day-5:day], axis=-1)
        post_level = np.median(fapar_smooth[..., day:day+3], axis=-1)
        harvest_candidates[..., day] = ((pre_level - post_level) > 0.15) & harvest_eligible[..., day]
    # At most one harvest per pixel: keep only the first persistent drop.
    first_event = np.argmax(harvest_candidates, axis=-1)
    has_event = np.any(harvest_candidates, axis=-1)
    harvest_event = np.zeros_like(harvest_candidates)
    np.put_along_axis(harvest_event, first_event[..., None], has_event[..., None], axis=-1)
    biomass = np.zeros_like(growth, dtype=np.float64)
    current_biomass = np.full(fapar_proxy.shape[:2], initial_biomass_g_m2, dtype=np.float64)
    for day in range(fapar_proxy.shape[-1]):
        senescence = np.maximum(current_biomass - 30.0, 0.0) * senescence_rate[..., day]
        current_biomass = np.maximum(0.0, current_biomass + growth[..., day] - senescence)
        current_biomass = np.where(harvest_event[..., day], current_biomass * 0.18, current_biomass)
        biomass[..., day] = current_biomass
    result = (biomass.astype(np.float32), growth.astype(np.float32))
    if return_diagnostics:
        diagnostics = {
            "harvest_events_detected": int(harvest_event.sum()),
            "harvest_event_day_min": int(first_event[has_event].min()) if np.any(has_event) else None,
            "harvest_event_day_median": float(np.median(first_event[has_event])) if np.any(has_event) else None,
            "harvest_event_day_max": int(first_event[has_event].max()) if np.any(has_event) else None,
            "senescence_pixel_days": int(np.sum(fapar_change < -0.002)),
            "mean_water_factor": float(np.mean(water_factor)),
            "mean_temperature_factor": float(np.mean(temperature_factor)),
        }
        return result + (diagnostics,)
    return result


def crop_prior_arrays(crop_types) -> dict:
    """Return ordered crop RUE, maturity and base-temperature prior arrays."""
    rows = [CROP_PARAMETERS[name] for name in crop_types]
    return {
        "crop_rue_values": [row["rue"] for row in rows],
        "crop_maturity_tt_values": [row["maturity_tt"] for row in rows],
        "crop_tbase_values": [row["tbase"] for row in rows],
    }


def evaluate_rue_baseline(bundle, **parameters) -> dict:
    """Predict first; access evaluator-only biomass truth only for scoring."""
    observations = bundle.training_view()
    effective_parameters = dict(parameters)
    crop_priors = crop_prior_arrays(bundle.config.crop_types)
    for name, value in crop_priors.items():
        effective_parameters.setdefault(name, value)
    prediction, growth, diagnostics = estimate_rue_biomass(
        observations, return_diagnostics=True, **effective_parameters)
    truth = bundle.evaluation_truth()
    valid = np.isfinite(prediction) & np.isfinite(truth.biomass_g_m2)
    return {
        "application": "04_rue_informed_growth",
        "method": "fixed_rue_empirical_ndvi_fapar",
        "evaluation_target": "synthetic latent biomass (g dry matter m-2)",
        "n_evaluated": int(valid.sum()),
        "metrics": regression_metrics(truth.biomass_g_m2[valid], prediction[valid]),
        "mean_daily_growth_g_m2": float(np.mean(growth)),
        "process_diagnostics": diagnostics,
        "parameters": {
            "rue_g_mj": float(parameters.get("rue_g_mj", 2.5)),
            "rue_interpretation": "crop-specific synthetic RUE prior multiplied by rue_g_mj / 2.5",
            "initial_biomass_g_m2": float(parameters.get("initial_biomass_g_m2", 30.0)),
            "ndvi_min": float(parameters.get("ndvi_min", 0.10)),
            "ndvi_max": float(parameters.get("ndvi_max", 0.80)),
            "par_fraction": float(parameters.get("par_fraction", 0.48)),
            "initial_soil_water_fraction": float(parameters.get("initial_soil_water_fraction", 0.29)),
            "soil_water_capacity": float(parameters.get("soil_water_capacity", 0.34)),
            "root_depth_mm": float(parameters.get("root_depth_mm", 1000.0)),
            "temperature_optimum_c": float(parameters.get("temperature_optimum_c", 29.0)),
            "temperature_width_c": float(parameters.get("temperature_width_c", 11.0)),
        },
        "known_omissions": ["nutrient stress response", "within-crop RUE variability", "empirical VI-to-fAPAR calibration"],
        "claim_boundary": "synthetic-only; analytical baseline, not validated crop growth model",
    }


def evaluate_rue_baseline_seeds(config, seeds, **parameters) -> dict:
    """Evaluate fixed RUE parameters across independent simulator seeds.

    This reports robustness only; it does not tune parameters. Use separate
    training seeds for calibration and reserve unseen seeds for final testing.
    """
    seed_list = [int(seed) for seed in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be a non-empty sequence of unique integers")
    per_seed = []
    for seed in seed_list:
        bundle = generate_dataset(replace(config, seed=seed))
        result = evaluate_rue_baseline(bundle, **parameters)
        per_seed.append({"seed": seed, "metrics": result["metrics"],
                         "process_diagnostics": result["process_diagnostics"]})
    metric_names = ("rmse", "mae", "bias", "r2")
    aggregate = {}
    for name in metric_names:
        values = np.asarray([row["metrics"][name] for row in per_seed
                             if row["metrics"][name] is not None], dtype=float)
        aggregate[name] = {
            "mean": float(np.mean(values)) if values.size else None,
            "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0 if values.size else None,
            "n_seeds": int(values.size),
        }
    return {
        "application": "04_rue_informed_growth",
        "seed_results": per_seed,
        "aggregate": aggregate,
        "claim_boundary": "synthetic-only; multi-seed robustness diagnostic, not real-world validation",
    }
