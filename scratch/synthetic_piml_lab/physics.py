"""Independent synthetic physics primitives with explicit units and assumptions.

These are deliberately simple teaching/test equations, not a validated crop,
soil-hydrology or energy-balance model.
"""
from __future__ import annotations
import numpy as np


def fapar_from_lai(lai, extinction_coefficient: float = 0.55):
    """Beer-Lambert canopy approximation; LAI dimensionless, fAPAR in [0, 1]."""
    lai = np.asarray(lai, dtype=np.float64)
    if not np.isfinite(extinction_coefficient) or extinction_coefficient <= 0:
        raise ValueError("extinction_coefficient must be finite and positive")
    if not np.isfinite(lai).all():
        raise ValueError("LAI must contain only finite values")
    return 1.0 - np.exp(-extinction_coefficient * np.maximum(lai, 0.0))


def rue_growth_increment(rue_g_mj, rs_mj_m2_day, fapar, temperature_factor,
                         water_factor, nutrient_factor=1.0, par_fraction: float = 0.48):
    """Daily biomass increment in g DM m-2 day-1.

    RUE is g DM / MJ APAR; Rs is MJ global radiation m-2 day-1.
    PAR fraction and dimensionless limitation factors are explicit.
    """
    if not np.isfinite(par_fraction) or not 0 <= par_fraction <= 1:
        raise ValueError("par_fraction must be finite and in [0, 1]")
    rue = np.asarray(rue_g_mj, dtype=np.float64)
    radiation = np.asarray(rs_mj_m2_day, dtype=np.float64)
    fapar = np.asarray(fapar, dtype=np.float64)
    temperature = np.asarray(temperature_factor, dtype=np.float64)
    water = np.asarray(water_factor, dtype=np.float64)
    nutrient = np.asarray(nutrient_factor, dtype=np.float64)
    if any(not np.isfinite(x).all() for x in (rue, radiation, fapar, temperature, water, nutrient)):
        raise ValueError("RUE inputs must contain only finite values")
    if np.any(rue < 0):
        raise ValueError("RUE must be non-negative")
    apar = par_fraction * np.maximum(radiation, 0.0) * np.clip(fapar, 0.0, 1.0)
    return rue * apar * np.clip(temperature, 0.0, 1.0) * np.clip(water, 0.0, 1.0) * np.clip(nutrient, 0.0, 1.0)


def root_zone_bucket_step(theta, precipitation_mm, et_demand_mm, theta_capacity,
                          *, root_depth_mm: float = 1000.0, theta_min: float = 0.04):
    """One-step root-zone bucket balance; all fluxes are mm/day.

    Returns (theta_next, ET_actual, runoff, closure_error_mm). ET is limited
    by extractable water; overflow above field capacity becomes runoff.
    No drainage below field capacity is represented in this minimal model.
    """
    if (not np.isfinite(root_depth_mm) or root_depth_mm <= 0
            or not np.isfinite(theta_min) or not 0 <= theta_min < 1):
        raise ValueError("invalid root-zone depth or lower water-content bound")
    theta = np.asarray(theta, dtype=np.float64)
    rain = np.maximum(np.asarray(precipitation_mm), 0.0)
    demand = np.maximum(np.asarray(et_demand_mm), 0.0)
    capacity = np.asarray(theta_capacity, dtype=np.float64)
    if any(not np.isfinite(x).all() for x in (theta, rain, demand, capacity)):
        raise ValueError("water-balance inputs must contain only finite values")
    if np.any(capacity <= theta_min) or np.any(capacity > 1):
        raise ValueError("theta_capacity must be above theta_min and at most 1")
    if np.any(theta < theta_min) or np.any(theta > capacity):
        raise ValueError("initial theta must lie between theta_min and theta_capacity")
    available = np.maximum((theta - theta_min) * root_depth_mm + rain, 0.0)
    et_actual = np.minimum(demand, available)
    theta_raw = theta + (rain - et_actual) / root_depth_mm
    runoff = np.maximum(theta_raw - capacity, 0.0) * root_depth_mm
    theta_next = np.clip(theta_raw, theta_min, capacity)
    closure_error = ((theta_next - theta) * root_depth_mm
                    - (rain - et_actual - runoff))
    return theta_next, et_actual, runoff, closure_error
