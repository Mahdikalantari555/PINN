"""Independently formulated synthetic twin for inverse-crime diagnostics.

This generator intentionally does NOT call the primary simulator's physical
primitives or process equations. It uses a depletion-based soil bucket,
thermal-time canopy cover, and a distinct nonlinear spectral mixing operator.
It shares only the public data/config schemas. It is still an idealized
synthetic model, not an agronomic reference implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .simulator import (
    SimulationConfig, SyntheticBundle, ObservationDataset, GroundTruth,
    CROP_PARAMETERS,
)


@dataclass(frozen=True)
class TwinParameters:
    root_depth_mm: float = 850.0
    depletion_fraction: float = 0.48
    radiation_use_efficiency: float = 2.15
    canopy_extinction: float = 0.62
    harvest_fraction: float = 0.22


def _indices(reflectance):
    blue, red, nir = np.moveaxis(reflectance, -1, 0)
    ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
    savi = 1.5 * (nir - red) / np.maximum(nir + red + .5, 1e-6)
    evi = 2.5 * (nir - red) / np.maximum(nir + 6 * red - 7.5 * blue + 1, 1e-6)
    return tuple(np.clip(x, -1, 1).astype(np.float32) for x in (ndvi, savi, evi))


def generate_independent_twin(config: SimulationConfig | None = None,
                              parameters: TwinParameters = TwinParameters()) -> SyntheticBundle:
    """Generate an independent process/observation realization with same schema."""
    cfg = (config or SimulationConfig()).validate()
    if not (0 < parameters.root_depth_mm <= 2500
            and 0 < parameters.depletion_fraction < 1
            and parameters.radiation_use_efficiency > 0
            and parameters.canopy_extinction > 0
            and 0 < parameters.harvest_fraction < 1):
        raise ValueError("invalid independent twin parameters")

    streams = np.random.SeedSequence(cfg.seed + 7919).spawn(6)
    weather_rng, process_rng, sensor_rng, cloud_rng, gap_rng, qa_rng = [
        np.random.default_rng(s) for s in streams
    ]
    nf, npix, nd = cfg.n_fields, cfg.pixels_per_field, cfg.days
    day = np.arange(nd, dtype=np.int32)
    crops = np.asarray(cfg.crop_types)[process_rng.integers(0, len(cfg.crop_types), nf)]
    crop_domain = np.asarray([cfg.crop_types.index(c) for c in crops], dtype=np.int16)

    # Distinct weather construction: seasonal cosine plus AR(1) anomalies.
    seasonal = np.cos(2 * np.pi * day[None, :] / max(nd, 1)
                      + process_rng.uniform(-.6, .6, (nf, 1)))
    innovations = weather_rng.normal(0, 1, (nf, nd))
    anomaly = np.zeros((nf, nd), dtype=float)
    for t in range(1, nd):
        anomaly[:, t] = .72 * anomaly[:, t-1] + innovations[:, t]
    rs = np.clip(16.5 + 4.2 * seasonal + .65 * anomaly, 2.0, 29.0)
    temp = 22.0 + 6.0 * seasonal + .8 * anomaly
    rain = weather_rng.gamma(0.85, 2.3, (nf, nd))
    et0 = np.clip(3.0 + .9 * np.maximum(seasonal, 0) + .16 * np.maximum(temp - 20, 0), .3, 8.5)

    stress_end = min(nd, cfg.stress_start_day + cfg.stress_duration_days)
    exposed = (day >= cfg.stress_start_day) & (day < stress_end)
    if cfg.stress_type == "water":
        rain[:, exposed] *= 1 - .92 * cfg.stress_severity
    elif cfg.stress_type == "heat":
        temp[:, exposed] += 8.5 * cfg.stress_severity
        et0[:, exposed] = np.minimum(10.0, et0[:, exposed] + 1.0 * cfg.stress_severity)

    weather = np.stack((rs, temp, rain, et0), axis=-1).astype(np.float32)
    shape = (nf, npix, nd)
    biomass = np.zeros(shape, np.float32)
    lai = np.zeros(shape, np.float32)
    soil_water = np.zeros(shape, np.float32)
    et = np.zeros(shape, np.float32)
    runoff = np.zeros(shape, np.float32)
    water_error = np.zeros(shape, np.float32)
    stress_mask = np.zeros(shape, bool)
    effective = np.zeros(shape, bool)
    impact = np.ones(shape, np.float32)
    stress_type = np.zeros(shape, np.int8)
    severity = np.zeros(shape, np.float32)
    phase = np.zeros(shape, np.int8)
    harvest_mask = np.zeros(shape, bool)
    fapar_truth = np.zeros(shape, np.float32)
    apar_truth = np.zeros(shape, np.float32)
    growth_truth = np.zeros(shape, np.float32)
    senescence_truth = np.zeros(shape, np.float32)
    temperature_factor_truth = np.zeros(shape, np.float32)
    water_factor_truth = np.zeros(shape, np.float32)
    nutrient_factor_truth = np.zeros(shape, np.float32)

    capacity = process_rng.uniform(115, 205, (nf, npix))
    depletion = process_rng.uniform(.12, .32, (nf, npix)) * capacity
    root_depth = parameters.root_depth_mm
    total_available = capacity.copy()
    tbase = np.asarray([CROP_PARAMETERS[str(c)]["tbase"] for c in crops])[:, None]
    maturity = np.asarray([CROP_PARAMETERS[str(c)]["maturity_tt"] for c in crops])[:, None]
    thermal = np.cumsum(np.maximum(temp - tbase, 0), axis=1)
    max_cover = process_rng.uniform(.78, .96, (nf, npix))
    biomass_state = process_rng.uniform(18, 38, (nf, npix))
    cover_state = np.full((nf, npix), .025)
    stress_codes = {"none": 0, "water": 1, "heat": 2, "nutrient": 3}

    for t in range(nd):
        progress = np.clip(thermal[:, t, None] / maturity, 0, 1.3)
        # Piecewise canopy trajectory (different from primary sigmoid LAI).
        expansion = np.clip(progress / .34, 0, 1)
        plateau = np.clip((1.08 - progress) / .20, 0, 1)
        target_cover = max_cover * expansion * plateau
        # Bucket state is depletion (mm), not volumetric water content.
        infiltration = np.minimum(rain[:, t, None], 0.82 * rain[:, t, None] + 12.0)
        runoff_t = np.maximum(rain[:, t, None] - infiltration, 0)
        demand = et0[:, t, None] * (0.25 + 0.95 * cover_state)
        readily_available = np.maximum((1 - parameters.depletion_fraction) * total_available, 1e-6)
        water_stress = np.clip(1 - depletion / readily_available, 0, 1)
        actual_et = np.minimum(demand, np.maximum(total_available - depletion, 0) + infiltration)
        depletion_raw = depletion + actual_et - infiltration
        deep_drainage = np.maximum(-depletion_raw, 0)
        overflow = np.maximum(depletion_raw - total_available, 0)
        depletion_new = np.clip(depletion_raw, 0, total_available)
        # Explicit closure in depletion-space, including both drainage limits.
        closure = ((depletion_new - depletion) - (actual_et - infiltration + deep_drainage - overflow))
        depletion = depletion_new
        water_fraction = np.clip(1 - depletion / np.maximum(total_available, 1e-6), 0, 1)
        temp_factor = np.clip(1 - ((temp[:, t, None] - 27.0) / 17.0) ** 2, 0, 1)
        nutrient_factor = np.ones((nf, npix))
        if cfg.stress_type == "nutrient" and exposed[t]:
            nutrient_factor *= 1 - .85 * cfg.stress_severity
        # APAR-based accumulation with independent canopy-cover formulation.
        intercepted = 1 - np.exp(-parameters.canopy_extinction * (cover_state * 5.0))
        apar = .50 * rs[:, t, None] * intercepted
        growth = parameters.radiation_use_efficiency * apar * water_stress * temp_factor * nutrient_factor
        maintenance = .0018 * np.maximum(biomass_state - 22, 0)
        fapar_truth[:, :, t] = intercepted
        apar_truth[:, :, t] = apar
        growth_truth[:, :, t] = growth
        senescence_truth[:, :, t] = maintenance
        temperature_factor_truth[:, :, t] = temp_factor
        water_factor_truth[:, :, t] = water_stress
        nutrient_factor_truth[:, :, t] = nutrient_factor
        biomass_state = np.maximum(0, biomass_state + growth - maintenance)
        cover_state = np.maximum(0, target_cover * (.72 + .28 * water_stress)
                                 * (.78 + .22 * nutrient_factor) * (.85 + .15 * temp_factor))
        harvest = t == int(.96 * nd)
        if harvest:
            biomass_state *= parameters.harvest_fraction
            cover_state *= .06
            harvest_mask[:, :, t] = True
        biomass[:, :, t] = biomass_state
        lai[:, :, t] = -np.log(np.maximum(1 - np.clip(cover_state, 0, .98), .02)) / .62
        soil_water[:, :, t] = water_fraction
        et[:, :, t] = actual_et
        runoff[:, :, t] = runoff_t + deep_drainage + overflow
        water_error[:, :, t] = closure
        is_exposed = bool(exposed[t] and cfg.stress_type != "none" and cfg.stress_severity > 0)
        stress_mask[:, :, t] = is_exposed
        if cfg.stress_type == "water":
            impact_factor = water_stress
        elif cfg.stress_type == "heat":
            impact_factor = temp_factor
        elif cfg.stress_type == "nutrient":
            impact_factor = nutrient_factor
        else:
            impact_factor = np.ones((nf, npix))
        impact[:, :, t] = impact_factor
        effective[:, :, t] = is_exposed & (impact_factor < .9)
        severity[:, :, t] = cfg.stress_severity if is_exposed else 0
        stress_type[:, :, t] = stress_codes[cfg.stress_type] if is_exposed else 0
        progress_pixels = np.broadcast_to(progress, (nf, npix))
        phase[:, :, t] = np.where(progress_pixels < .15, 0,
                                  np.where(progress_pixels < .72, 1,
                                           np.where(progress_pixels < .96, 2, 3)))

    # Independent spectral operator: saturating cover and band-specific soil/leaf mix.
    cover = np.clip(np.stack([np.clip(-np.expm1(-.62 * lai[:, :, t]), 0, 1)
                              for t in range(nd)], axis=-1), 0, 1)
    soil = process_rng.uniform(.07, .16, (nf, npix, 1, 3))
    leaf = np.asarray([.045, .055, .44]).reshape(1, 1, 1, 3)
    nonlinear_cover = cover ** .85
    reflectance_true = soil * (1 - nonlinear_cover[..., None]) + leaf * nonlinear_cover[..., None]
    # Sensor noise is heteroscedastic; clouds are bright additive veiling.
    noise = sensor_rng.normal(0, cfg.optical_noise_std, reflectance_true.shape)
    noise *= (0.7 + 1.5 * reflectance_true)
    observed = reflectance_true + noise
    cloud = cloud_rng.random(shape) < cfg.cloud_probability
    observed[cloud] = .65 * observed[cloud] + .32
    qa_missed = qa_rng.random(shape) < cfg.cloud_qa_false_negative_rate
    qa_false_alarm = qa_rng.random(shape) < cfg.cloud_qa_false_positive_rate
    cloud_qa_mask = (cloud & ~qa_missed) | (~cloud & qa_false_alarm)
    missing = gap_rng.random(shape) < cfg.missing_probability
    observed = np.clip(observed, 0, 1).astype(np.float32)
    ndvi, savi, evi = _indices(reflectance_true.astype(np.float32))

    truth = GroundTruth(
        biomass, lai, soil_water, et, ndvi, savi, evi, stress_mask, effective,
        impact, stress_type, phase, harvest_mask, severity, runoff,
        water_error, cloud, missing, fapar_truth, apar_truth,
        np.full(shape, parameters.radiation_use_efficiency, dtype=np.float32),
        growth_truth, senescence_truth, temperature_factor_truth,
        water_factor_truth, nutrient_factor_truth,
    )
    obs = ObservationDataset(observed, weather, ~missing, day, crop_domain, cloud_qa_mask)
    return SyntheticBundle(obs, truth, cfg)
