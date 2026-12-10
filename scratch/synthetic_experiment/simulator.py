"""Independent, reproducible crop/observation simulator for PINN experiments.

The simulator is deliberately not imported by the evaluated model and does not
call ``pissm_growth_core`` or ``train_real_pinn``. Latent truth and observations
are returned in separate dictionaries; model features are built downstream from
weather + noisy observations only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List

import numpy as np

WEATHER_NAMES = ("tmean_c", "radiation_mj", "precip_mm", "vpd_kpa", "agdd_cday")
OBS_NAMES = ("ndvi_l30", "ndmi_l30", "ndvi_s30", "optram_s30",
             "sar_vv_db", "sar_vh_db", "bt_rel_c")

TRAIN_SCENARIOS = ("normal", "short_water", "persistent_water", "heat",
                   "combined", "harvest", "natural_senescence")
OOD_SCENARIOS = TRAIN_SCENARIOS + ("novel_suppression",)


@dataclass(frozen=True)
class SimConfig:
    n_farms: int = 48
    n_days: int = 210
    seed: int = 42
    split: str = "train"  # train / val / test; scenarios are split-aware
    cloud_probability: float = 0.24
    observation_interval_scale: float = 1.0
    optical_bias_sd: float = 0.018
    optical_noise_sd: float = 0.025
    sar_noise_sd: float = 0.8
    thermal_noise_sd: float = 0.7
    missing_band_probability: float = 0.08

    def validate(self) -> None:
        if self.n_farms < 1 or self.n_days < 30:
            raise ValueError("n_farms must be >=1 and n_days >=30")
        if self.split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if not 0 <= self.cloud_probability < 1:
            raise ValueError("cloud_probability must be in [0,1)")
        if self.observation_interval_scale <= 0:
            raise ValueError("observation_interval_scale must be >0")


def _sigmoid(x):
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _scenarios(n: int, split: str, rng: np.random.Generator) -> List[str]:
    choices = OOD_SCENARIOS if split == "test" else TRAIN_SCENARIOS
    # Balanced scenario assignment, then shuffled to avoid scenario = farm index.
    vals = [choices[i % len(choices)] for i in range(n)]
    rng.shuffle(vals)
    return vals


def _event_window(scenario: str, n_days: int, rng: np.random.Generator):
    if scenario in {"normal", "natural_senescence"}:
        return None
    lo, hi = max(24, int(.28*n_days)), max(25, int(.72*n_days))
    start = int(rng.integers(lo, max(lo+1, hi)))
    if scenario == "short_water":
        duration = int(rng.integers(8, 19))
    elif scenario in {"persistent_water", "novel_suppression"}:
        duration = int(rng.integers(38, 75))
    elif scenario == "heat":
        duration = int(rng.integers(6, 16))
    elif scenario == "combined":
        duration = int(rng.integers(18, 42))
    else:  # harvest/reset
        duration = 1
    return start, min(n_days, start + duration)


def _simulate_farm(config: SimConfig, farm_idx: int, scenario: str, seed: int):
    rng = np.random.default_rng(seed)
    n = config.n_days
    day = np.arange(n, dtype=np.float32)
    annual_phase = 2*np.pi*(day + rng.uniform(-45, 45))/365.25
    tmean = (24.5 + 7.0*np.sin(annual_phase) + rng.normal(0, 1.5, n)
             + rng.normal(0, 1.7))
    radiation = np.clip(17.0 + 5.5*np.sin(annual_phase - .55)
                        + rng.normal(0, 1.8, n), 5.0, 29.0)
    rain = np.where(rng.random(n) < .095, rng.gamma(1.8, 4.2, n), 0.0)
    rh = np.clip(.58 - .12*np.sin(annual_phase) + rng.normal(0, .06, n), .20, .95)
    vpd = np.clip(.61*np.exp((tmean-25.0)/17.0)*(1-rh), .15, 5.5)

    window = _event_window(scenario, n, rng)
    active = np.zeros(n, dtype=bool)
    if window:
        active[window[0]:window[1]] = True
    harvest_event = np.zeros(n, dtype=bool)
    if scenario == "harvest" and window:
        harvest_event[window[0]] = True

    # A different process formulation from the candidate model: daily carbon
    # assimilation in g m-2, a bounded soil-water bucket, smooth cardinal
    # temperature response, and age-dependent allocation/senescence.
    capacity = rng.uniform(1900.0, 3100.0)       # g dry matter m-2
    rue = rng.uniform(1.25, 2.25)                 # g dry matter / MJ APAR
    lai_max = rng.uniform(4.0, 7.5)
    extinction = rng.uniform(.48, .72)
    soil_capacity = rng.uniform(105.0, 185.0)     # mm root-zone capacity
    water = rng.uniform(.54, .91)                # fraction of capacity
    irrigation_spacing = int(rng.integers(4, 10))
    irrigation_amount = rng.uniform(7.0, 18.0)
    base_temp = rng.uniform(8.0, 12.0)
    optimum_temp = rng.uniform(26.0, 31.0)
    # Farm-specific optical response prevents an exact hand-inversion from
    # turning NDVI into simulator truth for the baseline models.
    ndvi_floor = rng.uniform(.105,.165)
    ndvi_amplitude = rng.uniform(.66,.76)
    ndvi_saturation = rng.uniform(2.15,3.25)

    agdd = np.zeros(n, dtype=np.float32)
    biomass = np.zeros(n, dtype=np.float32)
    lai = np.zeros(n, dtype=np.float32)
    fapar = np.zeros(n, dtype=np.float32)
    apar = np.zeros(n, dtype=np.float32)
    water_state = np.zeros(n, dtype=np.float32)
    water_lim = np.zeros(n, dtype=np.float32)
    heat_lim = np.zeros(n, dtype=np.float32)
    disease_lim = np.ones(n, dtype=np.float32)
    stress_intensity = np.zeros(n, dtype=np.float32)
    growth_rate = np.zeros(n, dtype=np.float32)
    senescence_rate = np.zeros(n, dtype=np.float32)
    phenology_state = np.zeros(n, dtype=np.float32)
    reset_truth = harvest_event.copy()
    regime_change = np.zeros(n, dtype=bool)
    if window and scenario != "harvest":
        regime_change[window[0]] = True
    if scenario == "harvest" and window:
        regime_change[window[0]] = True

    b = float(rng.uniform(55.0, 145.0))
    thermal_age = float(rng.uniform(0.0, 480.0))
    field_bias = rng.normal(0, config.optical_bias_sd, len(OBS_NAMES))
    # Sensor offsets are not shared between farms or between optical platforms.
    optical_sensor_bias = {"l30": rng.normal(0, .018), "s30": rng.normal(0, .018)}
    soil_prev = water

    for t in range(n):
        in_event = bool(active[t])
        irr = irrigation_amount if (t % irrigation_spacing == 0 and not in_event) else 0.0
        if scenario in {"short_water", "persistent_water", "combined"} and in_event:
            # Suppress rainfall and irrigation in the event window; the weather
            # series still exposes rainfall, but management irrigation is latent.
            rain[t] = 0.0
        et_demand = float(np.clip(.65 + .46*vpd[t] + .018*max(tmean[t]-30, 0), .3, 5.0))
        soil_prev = float(np.clip(soil_prev + (rain[t] + irr - et_demand)/soil_capacity, 0.0, 1.0))
        water = soil_prev
        if scenario in {"short_water", "persistent_water", "combined"} and in_event:
            water_lim_t = float(np.clip((water-.10)/.55, 0.0, 1.0))**.85
        else:
            water_lim_t = float(np.clip((water-.08)/.48, 0.0, 1.0))**.85

        if scenario in {"heat", "combined"} and in_event:
            tmean[t] += rng.uniform(7.0, 11.0)
            vpd[t] = min(5.5, vpd[t] + rng.uniform(1.0, 2.2))
        heat_lim_t = float(np.exp(-.012 * max(tmean[t]-optimum_temp, 0.0)**1.55))
        if scenario == "novel_suppression" and in_event:
            # OOD biological limitation: not caused by the simulated water or
            # temperature processes and deliberately absent from training.
            disease_lim[t] = float(rng.uniform(.34, .53))

        gdd_t = max(float(tmean[t])-base_temp, 0.0)
        thermal_age += gdd_t
        agdd[t] = gdd_t if t == 0 else agdd[t-1] + gdd_t
        phenology_state[t] = float(_sigmoid((thermal_age-780.0)/190.0))

        if harvest_event[t]:
            b *= float(rng.uniform(.12, .24))
            thermal_age = 0.0
        lai_t = lai_max * np.clip(b/capacity, 0, 1)**.82
        fapar_t = 1.0 - np.exp(-extinction*lai_t)
        apar_t = float(radiation[t]) * .48 * fapar_t
        temp_resp = float(np.exp(-((float(tmean[t])-optimum_temp)/16.0)**2))
        # Smooth crop development then maturation. The generator is biomass- and
        # bucket-based; the evaluated model is a separate normalized-state ODE.
        establishment = .52 + .55*float(_sigmoid((thermal_age-190.0)/135.0))
        maturity_loss = .00010 + .00155*float(_sigmoid((thermal_age-1900.0)/260.0))
        sink = max(0.0, 1.0 - (b/capacity))**.32
        potential = rue * apar_t * temp_resp * establishment * sink
        actual = potential * water_lim_t * heat_lim_t * float(disease_lim[t])
        loss = maturity_loss*b
        if t == 0:
            delta = actual - loss
        else:
            # Reset is applied before this day's growth increment.
            delta = actual - loss
        b = float(np.clip(b + delta, 5.0, capacity*1.04))

        biomass[t] = b
        lai[t] = lai_t
        fapar[t] = fapar_t
        apar[t] = apar_t
        water_state[t] = water
        water_lim[t] = water_lim_t
        heat_lim[t] = heat_lim_t
        growth_rate[t] = delta/capacity
        senescence_rate[t] = loss/capacity
        stress_intensity[t] = 1.0 - min(water_lim_t, heat_lim_t, float(disease_lim[t]))

    # Event truth excludes ordinary maturation and harvest/reset. It marks actual
    # environmental or OOD suppression, not merely a low canopy observation.
    stress = stress_intensity >= .28
    if scenario in {"normal", "natural_senescence", "harvest"}:
        stress[:] = False
    if scenario == "short_water" and window:
        stress &= active
    elif scenario == "persistent_water" and window:
        stress &= active
    elif scenario == "heat" and window:
        stress &= active
    elif scenario == "combined" and window:
        stress &= active
    elif scenario == "novel_suppression" and window:
        stress &= active
    else:
        stress[:] = False
    stress_onset = np.zeros(n, dtype=bool)
    stress_onset[0] = bool(stress[0])
    stress_onset[1:] = stress[1:] & ~stress[:-1]
    recovery = np.zeros(n, dtype=bool)
    recovery[1:] = stress[:-1] & ~stress[1:]

    # Synthetic observations sampled on separate, jittered revisit calendars.
    obs = np.full((n, len(OBS_NAMES)), np.nan, dtype=np.float32)
    mask = np.zeros_like(obs, dtype=bool)
    ndvi_true = ndvi_floor + ndvi_amplitude*(1.0 - np.exp(-ndvi_saturation*np.clip(biomass/capacity, 0, 1)))
    ndmi_true = .06 + .32*np.clip(biomass/capacity, 0, 1) - .24*(1-water_state)
    # A bounded OPTRAM-like relative moisture-deficit proxy. It is an
    # observation channel, not soil-moisture ground truth or a literal product.
    optram_true = .12 + .76*(1.0-water_lim)
    vv_true = -15.8 + 4.9*np.clip(biomass/capacity, 0, 1) + 1.8*water_state
    vh_true = -23.0 + 7.1*np.clip(biomass/capacity, 0, 1) + 1.0*water_state
    # Relative brightness-temperature-like signal only (degrees C relative to
    # the episode median); it is explicitly NOT LST and has no emissivity model.
    bt_true = 2.4*(1-water_lim) + 1.7*(1-heat_lim) - .75*np.clip(biomass/capacity, 0, 1)

    schedule = {"l30": 8, "s30": 6, "s1": 7}
    phase = {k: int(rng.integers(0, max(1, int(v*config.observation_interval_scale))))
             for k,v in schedule.items()}
    for t in range(n):
        for sensor, nominal in schedule.items():
            interval = max(2, int(round(nominal*config.observation_interval_scale)))
            if t < phase[sensor] or (t-phase[sensor]) % interval != 0:
                continue
            is_cloudy = sensor != "s1" and rng.random() < config.cloud_probability
            contaminated = sensor != "s1" and rng.random() < .025
            if is_cloudy:
                continue
            if sensor == "l30":
                vals = [ndvi_true[t] + optical_sensor_bias["l30"],
                        ndmi_true[t] + optical_sensor_bias["l30"],
                        np.nan, np.nan, np.nan, np.nan, bt_true[t]]
                noise = [config.optical_noise_sd, config.optical_noise_sd,
                         0,0,0,0,config.thermal_noise_sd]
                cols = [0,1,6]
            elif sensor == "s30":
                vals = [np.nan,np.nan,ndvi_true[t]+optical_sensor_bias["s30"],
                        optram_true[t],np.nan,np.nan,np.nan]
                noise = [0,0,config.optical_noise_sd,.055,0,0,0]
                cols = [2,3]
            else:
                vals = [np.nan,np.nan,np.nan,np.nan,vv_true[t],vh_true[t],np.nan]
                noise = [0,0,0,0,config.sar_noise_sd,config.sar_noise_sd,0]
                cols = [4,5]
            if contaminated:
                vals = [v + rng.normal(0,.15) if np.isfinite(v) else v for v in vals]
            for j in cols:
                if rng.random() < config.missing_band_probability:
                    continue
                val = float(vals[j] + field_bias[j] + rng.normal(0,noise[j]))
                obs[t,j] = val
                mask[t,j] = True

    weather = np.stack([tmean, radiation, rain, vpd, agdd], axis=-1).astype(np.float32)
    truth = {
        "biomass_g_m2": biomass.astype(np.float32),
        "canopy_relative": np.clip(biomass/capacity,0,1).astype(np.float32),
        "growth_rate": growth_rate,
        "gdd_cday": agdd,
        "apar_mj": apar,
        "fapar": fapar,
        "lai": lai,
        "water_fraction": water_state,
        "water_limitation": water_lim,
        "heat_limitation": heat_lim,
        "stress_intensity": stress_intensity,
        "stress": stress.astype(bool),
        "stress_onset": stress_onset,
        "recovery": recovery,
        "phenology_state": phenology_state,
        "senescence_rate": senescence_rate,
        "harvest_reset": reset_truth,
        "regime_change": regime_change,
        "cloud_free_truth": np.ones(n, dtype=bool),
    }
    inputs = {"weather": weather, "observations": obs, "observation_mask": mask}
    meta = {"farm_id": f"{config.split}-{farm_idx:04d}", "scenario": scenario,
            "split": config.split, "parameter_config_id": f"{config.split}-{farm_idx:04d}",
            "n_days": n, "seed": int(seed), "observation_names": OBS_NAMES,
            "weather_names": WEATHER_NAMES,
            "thermal_semantics": "relative_BT_like_proxy_not_LST",
            "labels_excluded_from_inputs": True}
    return inputs, truth, meta


def generate_dataset(config: SimConfig):
    """Return ``{inputs, truth, metadata, config}`` for one split.

    Per-farm seeds are derived from the root seed and index, so farm generation
    is stable if the implementation later parallelizes farm simulations.
    """
    config.validate()
    root = np.random.default_rng(config.seed + {"train": 11, "val": 23, "test": 37}[config.split])
    scenario_list = _scenarios(config.n_farms, config.split, root)
    inputs_list, truth_list, metadata = [], [], []
    for i, scenario in enumerate(scenario_list):
        farm_seed = int(config.seed + 1009*i + sum(map(ord, config.split)))
        x, y, m = _simulate_farm(config, i, scenario, farm_seed)
        inputs_list.append(x)
        truth_list.append(y)
        metadata.append(m)
    input_arrays = {k: np.stack([row[k] for row in inputs_list]) for k in inputs_list[0]}
    truth_arrays = {k: np.stack([row[k] for row in truth_list]) for k in truth_list[0]}
    return {"inputs": input_arrays, "truth": truth_arrays, "metadata": metadata,
            "config": asdict(config)}


def save_dataset(dataset, out_dir) -> None:
    """Save user-facing inputs and ground truth as physically separate files."""
    from pathlib import Path
    import json
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "inputs.npz", **dataset["inputs"])
    np.savez_compressed(out / "ground_truth.npz", **dataset["truth"])
    (out / "metadata.json").write_text(json.dumps({"config": dataset["config"],
        "farms": dataset["metadata"], "ground_truth_separate": True}, indent=2))
