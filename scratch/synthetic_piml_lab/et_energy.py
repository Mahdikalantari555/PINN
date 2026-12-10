"""Daily FAO-56 Penman-Monteith ET and a transparent energy-closure module.

Inputs are daily aggregates. This module deliberately requires net radiation,
humidity and wind explicitly; the current synthetic observation schema does not
contain all of them, so no ET estimate is silently fabricated from NDVI alone.
"""
from __future__ import annotations

import numpy as np


def _finite_array(name, value):
    out = np.asarray(value, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must contain only finite values")
    return out


def penman_monteith_et0(rn_mj_m2_day, temp_c, wind_2m_m_s,
                        es_kpa, ea_kpa, *, pressure_kpa=101.3,
                        soil_heat_flux_mj_m2_day=0.0):
    """Daily reference ET0 (mm/day), FAO-56 form with supplied net radiation."""
    rn = _finite_array("rn_mj_m2_day", rn_mj_m2_day)
    temp = _finite_array("temp_c", temp_c)
    wind = _finite_array("wind_2m_m_s", wind_2m_m_s)
    es = _finite_array("es_kpa", es_kpa)
    ea = _finite_array("ea_kpa", ea_kpa)
    pressure = _finite_array("pressure_kpa", pressure_kpa)
    heat = _finite_array("soil_heat_flux_mj_m2_day", soil_heat_flux_mj_m2_day)
    if np.any(temp <= -237.3) or np.any(wind < 0) or np.any(pressure <= 0):
        raise ValueError("temperature, wind or pressure is outside the physical domain")
    if np.any(es < 0) or np.any(ea < 0) or np.any(ea > es):
        raise ValueError("vapor pressures must satisfy 0 <= ea <= es")
    delta = 4098.0 * (0.6108 * np.exp(17.27 * temp / (temp + 237.3))) / (temp + 237.3) ** 2
    gamma = 0.000665 * pressure
    vpd = es - ea
    numerator = (0.408 * delta * (rn - heat)
                 + gamma * (900.0 / (temp + 273.0)) * wind * vpd)
    denominator = delta + gamma * (1.0 + 0.34 * wind)
    return np.maximum(numerator / denominator, 0.0)


def soil_water_stress_coefficient(depletion_mm, total_available_water_mm,
                                  *, depletion_fraction: float = 0.5):
    """FAO-style Ks from root-zone depletion (mm), bounded to [0, 1]."""
    depletion = _finite_array("depletion_mm", depletion_mm)
    taw = _finite_array("total_available_water_mm", total_available_water_mm)
    if not np.isfinite(depletion_fraction) or not 0 < depletion_fraction < 1:
        raise ValueError("depletion_fraction must be in (0, 1)")
    if np.any(taw <= 0) or np.any(depletion < 0) or np.any(depletion > taw):
        raise ValueError("require TAW > 0 and depletion in [0, TAW]")
    raw = depletion_fraction * taw
    return np.where(depletion <= raw, 1.0,
                    np.clip((taw - depletion) / (taw - raw), 0.0, 1.0))


def daily_actual_et_energy_balance(et0_mm_day, crop_coefficient,
                                   water_stress_coefficient,
                                   rn_mj_m2_day, *,
                                   soil_heat_flux_mj_m2_day=0.0,
                                   latent_heat_mj_kg: float = 2.45) -> dict:
    """Compute daily ETa and close Rn-G = LE+H (MJ m-2 day-1).

    ET is capped by available energy. This is a deliberately simple daily
    closure; it does not resolve sub-daily canopy/soil resistances or advection.
    """
    et0 = _finite_array("et0_mm_day", et0_mm_day)
    kc = _finite_array("crop_coefficient", crop_coefficient)
    ks = _finite_array("water_stress_coefficient", water_stress_coefficient)
    rn = _finite_array("rn_mj_m2_day", rn_mj_m2_day)
    heat = _finite_array("soil_heat_flux_mj_m2_day", soil_heat_flux_mj_m2_day)
    if not np.isfinite(latent_heat_mj_kg) or latent_heat_mj_kg <= 0:
        raise ValueError("latent_heat_mj_kg must be finite and positive")
    if np.any(et0 < 0) or np.any(kc < 0) or np.any((ks < 0) | (ks > 1)):
        raise ValueError("ET0/Kc must be non-negative and Ks must be in [0, 1]")
    potential = et0 * kc * ks
    available_energy = np.maximum(rn - heat, 0.0)
    energy_limited_et = available_energy / latent_heat_mj_kg
    actual = np.minimum(potential, energy_limited_et)
    latent_heat = actual * latent_heat_mj_kg
    sensible_heat = np.maximum(available_energy - latent_heat, 0.0)
    closure_error = available_energy - latent_heat - sensible_heat
    return {
        "et_potential_mm_day": potential,
        "et_actual_mm_day": actual,
        "latent_heat_mj_m2_day": latent_heat,
        "sensible_heat_mj_m2_day": sensible_heat,
        "available_energy_mj_m2_day": available_energy,
        "energy_closure_error_mj_m2_day": closure_error,
    }
