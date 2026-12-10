"""Small deterministic synthetic crop/EO simulator.

Idealized research simulator, not a sensor-calibrated or agronomic crop model.
Latent truth and noisy observations are returned as separate objects.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np
from .physics import fapar_from_lai, root_zone_bucket_step, rue_growth_increment

StressType = Literal["none", "water", "heat", "nutrient"]
CROP_PARAMETERS = {
    "maize": {"maturity_tt": 1550.0, "max_lai": 5.5, "rue": 2.8, "tbase": 8.0},
    "wheat": {"maturity_tt": 1450.0, "max_lai": 4.2, "rue": 2.2, "tbase": 0.0},
    "sugarcane": {"maturity_tt": 2600.0, "max_lai": 6.5, "rue": 2.4, "tbase": 12.0},
}

@dataclass(frozen=True)
class SimulationConfig:
    n_fields: int = 4
    pixels_per_field: int = 16
    days: int = 180
    seed: int = 42
    crop_types: tuple[str, ...] = ("maize", "wheat", "sugarcane")
    stress_type: StressType = "none"
    stress_start_day: int = 55
    stress_duration_days: int = 35
    stress_severity: float = 0.65
    cloud_probability: float = 0.12
    missing_probability: float = 0.08
    optical_noise_std: float = 0.012
    cloud_qa_false_negative_rate: float = 0.10
    cloud_qa_false_positive_rate: float = 0.02
    spatial_heterogeneity: float = 0.12

    def validate(self) -> "SimulationConfig":
        if self.n_fields < 1 or self.pixels_per_field < 1 or self.days < 30:
            raise ValueError("n_fields/pixels must be positive and days >= 30")
        if not self.crop_types or any(c not in CROP_PARAMETERS for c in self.crop_types):
            raise ValueError(f"crop_types must be selected from {tuple(CROP_PARAMETERS)}")
        if self.stress_type not in ("none", "water", "heat", "nutrient"):
            raise ValueError("unsupported stress_type")
        if self.stress_start_day < 0 or self.stress_duration_days < 0:
            raise ValueError("stress window must be non-negative")
        if self.stress_type != "none" and self.stress_duration_days > 0 and self.stress_start_day >= self.days:
            raise ValueError("an active stress window must start before simulation end")
        if not 0 <= self.stress_severity <= 1:
            raise ValueError("stress_severity must be in [0, 1]")
        for name in ("cloud_probability", "missing_probability", "cloud_qa_false_negative_rate", "cloud_qa_false_positive_rate"): 
            if not np.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("optical_noise_std", "spatial_heterogeneity"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        return self

@dataclass(frozen=True)
class ObservationDataset:
    """Model-facing data; deliberately contains no latent target/label arrays."""
    reflectance: np.ndarray
    weather: np.ndarray
    observation_mask: np.ndarray  # acquisition present; may be cloud-contaminated
    day_index: np.ndarray
    crop_domain: np.ndarray
    cloud_qa_mask: np.ndarray | None = None  # model-facing estimated cloud flag; not cloud truth

    @property
    def clear_observation_mask(self) -> np.ndarray | None:
        """Acquisition-present observations not flagged cloudy by the supplied QA."""
        if self.cloud_qa_mask is None:
            return None
        return self.observation_mask & ~self.cloud_qa_mask

@dataclass(frozen=True)
class GroundTruth:
    """Evaluation-only latent state, separated from model-facing observations."""
    biomass_g_m2: np.ndarray
    lai: np.ndarray
    soil_water_fraction: np.ndarray
    et_mm_day: np.ndarray
    ndvi: np.ndarray
    savi: np.ndarray
    evi: np.ndarray
    stress_mask: np.ndarray  # configured exposure window, not diagnosed plant stress
    stress_effective_mask: np.ndarray  # exposure with configured limitation factor below threshold
    stress_impact_factor: np.ndarray  # configured process limitation factor; synthetic oracle only
    stress_type: np.ndarray  # imposed scenario type, not a remotely inferred class
    phenology_phase: np.ndarray
    harvest_mask: np.ndarray
    stress_severity: np.ndarray  # configured treatment severity, not measured physiological impact
    runoff_mm_day: np.ndarray
    water_balance_error_mm: np.ndarray
    cloud_mask: np.ndarray
    missing_mask: np.ndarray
    fapar: np.ndarray  # latent simulator fAPAR, evaluator-only
    apar_mj_m2_day: np.ndarray  # latent absorbed PAR, evaluator-only
    rue_g_mj: np.ndarray  # latent pixel-level RUE, g DM / MJ APAR
    growth_g_m2_day: np.ndarray  # daily RUE-driven increment before senescence
    senescence_g_m2_day: np.ndarray
    temperature_factor: np.ndarray
    water_factor: np.ndarray
    nutrient_factor: np.ndarray

@dataclass(frozen=True)
class SyntheticBundle:
    observations: ObservationDataset
    truth: GroundTruth
    config: SimulationConfig

    def training_view(self, field_indices: np.ndarray | None = None) -> ObservationDataset:
        """Return a truth-free model input view."""
        obs = self.observations
        if field_indices is None:
            return obs
        ix = np.asarray(field_indices, dtype=int)
        return ObservationDataset(
            reflectance=obs.reflectance[ix].copy(), weather=obs.weather[ix].copy(),
            observation_mask=obs.observation_mask[ix].copy(), day_index=obs.day_index.copy(),
            crop_domain=obs.crop_domain[ix].copy(),
            cloud_qa_mask=obs.cloud_qa_mask[ix].copy() if obs.cloud_qa_mask is not None else None,
        )

    def evaluation_truth(self, field_indices: np.ndarray | None = None) -> GroundTruth:
        """Explicit evaluator-only truth accessor; never pass its result to training."""
        if field_indices is None:
            return self.truth
        ix = np.asarray(field_indices, dtype=int)
        return GroundTruth(**{name: getattr(self.truth, name)[ix].copy()
                              for name in self.truth.__dataclass_fields__})

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

def _vegetation_indices(reflectance: np.ndarray):
    blue, red, nir = np.moveaxis(reflectance, -1, 0)
    ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
    savi = 1.5 * (nir - red) / np.maximum(nir + red + 0.5, 1e-6)
    evi = 2.5 * (nir - red) / np.maximum(nir + 6.0 * red - 7.5 * blue + 1.0, 1e-6)
    return tuple(np.clip(v, -1.0, 1.0) for v in (ndvi, savi, evi))

def generate_dataset(config: SimulationConfig | None = None) -> SyntheticBundle:
    """Generate reproducible synthetic crop states and corrupted optical observations.

    Process, sensor, cloud and missingness use independent RNG streams so
    changing sensor corruption cannot change the latent physical trajectory.
    """
    cfg = (config or SimulationConfig()).validate()
    process_rng, sensor_rng, cloud_rng, missing_rng, qa_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(5)
    ]
    f, p, d = cfg.n_fields, cfg.pixels_per_field, cfg.days
    day = np.arange(d, dtype=np.int32)
    stress_end = min(d, cfg.stress_start_day + cfg.stress_duration_days)
    stress_window = (day >= cfg.stress_start_day) & (day < stress_end)
    crops = np.asarray(cfg.crop_types)[process_rng.integers(0, len(cfg.crop_types), size=f)]
    crop_domain = np.asarray([cfg.crop_types.index(c) for c in crops], dtype=np.int16)

    # Rs: MJ m-2 day-1; Tmean: deg C; precipitation and ET0: mm day-1.
    phase = process_rng.uniform(-0.4, 0.4, size=f)
    seasonal = np.sin(2.0 * np.pi * day[None, :] / d + phase[:, None])
    rs = np.clip(17.0 + 5.0 * seasonal + process_rng.normal(0, 1.0, (f, d)), 3.0, 30.0)
    tmean = 23.0 + 7.0 * seasonal + process_rng.normal(0, 1.2, (f, d))
    precipitation = process_rng.gamma(0.7, 2.0, (f, d))
    et0 = np.clip(3.2 + 1.4 * np.maximum(seasonal, 0) + process_rng.normal(0, .25, (f, d)), .2, 8.0)
    # Controlled stress scenarios perturb the causal environmental forcing,
    # rather than injecting arbitrary state decrements into the process model.
    if cfg.stress_type == "water":
        precipitation[:, stress_window] *= (1.0 - 0.9 * cfg.stress_severity)
    elif cfg.stress_type == "heat":
        heat_delta = 10.0 * cfg.stress_severity
        tmean[:, stress_window] += heat_delta
        # Simplified evaporative-demand response; humidity/VPD are not modeled.
        et0[:, stress_window] = np.clip(et0[:, stress_window] + 0.12 * heat_delta, .2, 10.0)
    weather = np.stack((rs, tmean, precipitation, et0), axis=-1).astype(np.float32)

    shape = (f, p, d)
    biomass = np.zeros(shape, np.float32); lai = np.zeros(shape, np.float32)
    soil_water = np.zeros(shape, np.float32); et = np.zeros(shape, np.float32)
    runoff = np.zeros(shape, np.float32); water_balance_error = np.zeros(shape, np.float32)
    fapar_truth = np.zeros(shape, np.float32)
    apar_truth = np.zeros(shape, np.float32)
    growth_truth = np.zeros(shape, np.float32)
    senescence_truth = np.zeros(shape, np.float32)
    temperature_factor_truth = np.zeros(shape, np.float32)
    water_factor_truth = np.zeros(shape, np.float32)
    nutrient_factor_truth = np.zeros(shape, np.float32)
    stress_severity = np.zeros(shape, np.float32)
    stress_mask = np.zeros(shape, bool); stress_effective_mask = np.zeros(shape, bool)
    stress_impact_factor = np.ones(shape, np.float32); stress_type = np.zeros(shape, np.int8)
    phase_state = np.zeros(shape, np.int8); harvest_mask = np.zeros(shape, bool)
    soil_capacity = np.clip(process_rng.normal(.34, .035, (f, p)), .22, .46)
    sw = np.clip(process_rng.normal(.29, .035, (f, p)), .16, .42)
    sw = np.minimum(sw, soil_capacity)
    max_lai = np.empty((f, p), np.float32); rue = np.empty((f, p), np.float32)
    maturity = np.empty(f, np.float32); tbase = np.empty(f, np.float32)
    for fi, crop in enumerate(crops):
        pars = CROP_PARAMETERS[str(crop)]
        maturity[fi], tbase[fi] = pars["maturity_tt"], pars["tbase"]
        max_lai[fi] = np.maximum(.5, pars["max_lai"] * process_rng.normal(1.0, cfg.spatial_heterogeneity, p))
        rue[fi] = np.maximum(.1, pars["rue"] * process_rng.normal(1.0, cfg.spatial_heterogeneity, p))
    stress_codes = {"none": 0, "water": 1, "heat": 2, "nutrient": 3}
    stress_code = stress_codes[cfg.stress_type]
    tt = np.zeros((f, d), np.float32)
    for fi in range(f):
        tt[fi] = np.cumsum(np.maximum(tmean[fi] - tbase[fi], 0.0))

    b = process_rng.uniform(20.0, 45.0, (f, p)).astype(np.float32)
    live_lai = np.zeros((f, p), np.float32)
    for ti in range(d):
        progress = np.clip(tt[:, ti] / maturity, 0.0, 1.25)[:, None]
        expansion = _sigmoid(13.0 * (progress - .20))
        decline = 1.0 - _sigmoid(18.0 * (progress - .94))
        target_lai = max_lai * expansion * decline
        rain = precipitation[:, ti, None]
        et_demand = et0[:, ti, None] * np.clip(.35 + .85 * (1.0 - np.exp(-.55 * live_lai)), .2, 1.3)
        stress_now = np.broadcast_to(stress_window[ti], (f, p))
        sw, et_actual, runoff_day, water_error = root_zone_bucket_step(
            sw, rain, et_demand, soil_capacity, root_depth_mm=1000.0, theta_min=.04)
        water_factor = np.clip((sw - .08) / .22, 0.0, 1.0)
        heat_factor = np.exp(-((tmean[:, ti, None] - 29.0) / 11.0) ** 2)
        nutrient_factor = np.ones((f, p), np.float32)
        if cfg.stress_type == "nutrient":
            nutrient_factor *= (1.0 - cfg.stress_severity * stress_now)
        if cfg.stress_type == "water":
            impact_factor = water_factor
        elif cfg.stress_type == "heat":
            impact_factor = heat_factor
        elif cfg.stress_type == "nutrient":
            impact_factor = nutrient_factor
        else:
            impact_factor = np.ones((f, p), dtype=np.float32)
        fapar = fapar_from_lai(live_lai, extinction_coefficient=.55)
        growth = rue_growth_increment(rue, rs[:, ti, None], fapar, heat_factor,
                                       water_factor, nutrient_factor, par_fraction=.48)
        senescence = np.maximum(b - 30.0, 0.0) * (.0015 + .006 * _sigmoid(18.0 * (progress - .90)))
        b = np.maximum(0.0, b + growth - senescence)
        fapar_truth[:, :, ti] = fapar
        apar_truth[:, :, ti] = 0.48 * rs[:, ti, None] * fapar
        growth_truth[:, :, ti] = growth
        senescence_truth[:, :, ti] = senescence
        temperature_factor_truth[:, :, ti] = heat_factor
        water_factor_truth[:, :, ti] = water_factor
        nutrient_factor_truth[:, :, ti] = nutrient_factor
        canopy_water_factor = 1.0 - .25 * (1.0 - water_factor)
        canopy_nutrient_factor = .75 + .25 * nutrient_factor
        canopy_heat_factor = .80 + .20 * heat_factor
        live_lai = np.maximum(0.0, target_lai * canopy_water_factor
                              * canopy_nutrient_factor * canopy_heat_factor)
        harvest = ti == int(.97 * d)
        if harvest:
            b *= .18; live_lai *= .08; harvest_mask[:, :, ti] = True
        biomass[:, :, ti] = b; lai[:, :, ti] = live_lai
        soil_water[:, :, ti] = sw
        et[:, :, ti] = et_actual
        runoff[:, :, ti] = runoff_day
        water_balance_error[:, :, ti] = water_error
        stress_mask[:, :, ti] = stress_now & (cfg.stress_type != "none") & (cfg.stress_severity > 0)
        stress_impact_factor[:, :, ti] = impact_factor
        stress_effective_mask[:, :, ti] = stress_mask[:, :, ti] & (impact_factor < 0.9)
        stress_severity[:, :, ti] = np.where(stress_mask[:, :, ti], cfg.stress_severity, 0.0)
        stress_type[:, :, ti] = np.where(stress_mask[:, :, ti], stress_code, 0)
        phase_state[:, :, ti] = np.where(progress < .2, 0, np.where(progress < .8, 1,
                                             np.where(progress < .96, 2, 3)))

    canopy = (1.0 - np.exp(-.62 * lai))[..., None]
    soil = np.empty((f, p, 1, 3), np.float32)
    soil[..., 0] = process_rng.uniform(.06, .12, (f, p, 1))
    soil[..., 1] = process_rng.uniform(.08, .16, (f, p, 1))
    soil[..., 2] = process_rng.uniform(.12, .24, (f, p, 1))
    leaf = np.asarray([.035, .045, .48], np.float32).reshape(1, 1, 1, 3)
    true_reflectance = soil * (1.0 - canopy) + leaf * canopy
    ndvi, savi, evi = _vegetation_indices(true_reflectance)
    observed = true_reflectance + sensor_rng.normal(0.0, cfg.optical_noise_std, true_reflectance.shape)
    cloud = cloud_rng.random((f, p, d)) < cfg.cloud_probability
    observed[cloud] = np.clip(observed[cloud] * .35 + .55, 0.0, 1.0)
    qa_missed = qa_rng.random((f, p, d)) < cfg.cloud_qa_false_negative_rate
    qa_false_alarm = qa_rng.random((f, p, d)) < cfg.cloud_qa_false_positive_rate
    cloud_qa_mask = (cloud & ~qa_missed) | (~cloud & qa_false_alarm)
    missing = missing_rng.random((f, p, d)) < cfg.missing_probability
    valid = ~missing  # clouds remain visible as contaminated observations
    observed = np.clip(observed, 0.0, 1.0).astype(np.float32)

    return SyntheticBundle(
        observations=ObservationDataset(observed, weather, valid, day, crop_domain, cloud_qa_mask),
        truth=GroundTruth(biomass, lai, soil_water, et, ndvi.astype(np.float32),
                          savi.astype(np.float32), evi.astype(np.float32), stress_mask,
                          stress_effective_mask, stress_impact_factor, stress_type,
                          phase_state, harvest_mask, stress_severity, runoff,
                          water_balance_error, cloud, missing, fapar_truth, apar_truth,
                          np.broadcast_to(rue[:, :, None], shape).astype(np.float32),
                          growth_truth, senescence_truth, temperature_factor_truth,
                          water_factor_truth, nutrient_factor_truth),
        config=cfg,
    )
