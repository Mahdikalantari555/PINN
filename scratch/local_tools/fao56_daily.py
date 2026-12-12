#!/usr/bin/env python
"""
Daily FAO-56 Penman-Monteith terms from daily aggregates (Allen et al., 1998).

Computes what the registered ET0 kernel
(``synthetic_piml_lab.et_energy.penman_monteith_et0``, FAO-56 Eq. 6) needs but
the Stage-1 payload does not carry: actual vapour pressure, net radiation and
station pressure. Every function is FAO-56 with the equation number named.

Purpose: cross-check the ET0 delivered with the reanalysis forcing against the
same equation computed here. It does not validate the reanalysis against field
measurements and it is not used by any model.

Evidence dossier: Research/physics_registry/stage1_fao56_et0_crosscheck_v1.md
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

try:
    from synthetic_piml_lab.et_energy import penman_monteith_et0
except ImportError:  # imported as a top-level module: put the scratch root on the path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from synthetic_piml_lab.et_energy import penman_monteith_et0

SOLAR_CONSTANT_MJ_M2_MIN = 0.0820      # Gsc (Eq. 21)
STEFAN_BOLTZMANN_MJ_K4_M2_DAY = 4.903e-9  # sigma for 24-hour steps (Eq. 39)
ALBEDO_REFERENCE_GRASS = 0.23          # Eq. 38
KELVIN_OFFSET = 273.16                 # K = degC + 273.16 (Eq. 39)
MIN_U2_M_S = 0.5                       # floor recommended for Eq. 6 (Chapter 3, missing wind speed data)


def saturation_vapour_pressure(temperature_c):
    """e°(T) in kPa (Eq. 11)."""
    t = np.asarray(temperature_c, dtype=float)
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def mean_saturation_vapour_pressure(tmax_c, tmin_c):
    """es in kPa: mean of e° at the daily maximum and minimum temperature (Eq. 12)."""
    return 0.5 * (saturation_vapour_pressure(tmax_c) + saturation_vapour_pressure(tmin_c))


def vapour_pressure_from_dewpoint(dewpoint_c):
    """ea in kPa from the dew-point temperature (Eq. 14)."""
    return saturation_vapour_pressure(dewpoint_c)


def vapour_pressure_from_relative_humidity(tmax_c, tmin_c, rh_max_percent, rh_min_percent):
    """ea in kPa from daily maximum and minimum relative humidity (Eq. 17)."""
    rh_max = np.asarray(rh_max_percent, dtype=float)
    rh_min = np.asarray(rh_min_percent, dtype=float)
    if np.any((rh_max < 0) | (rh_max > 100)) or np.any((rh_min < 0) | (rh_min > 100)):
        raise ValueError("relative humidity must lie in [0, 100] percent")
    return 0.5 * (saturation_vapour_pressure(tmin_c) * rh_max / 100.0
                  + saturation_vapour_pressure(tmax_c) * rh_min / 100.0)


def atmospheric_pressure(elevation_m):
    """P in kPa from the station elevation (Eq. 7)."""
    return 101.3 * ((293.0 - 0.0065 * np.asarray(elevation_m, dtype=float)) / 293.0) ** 5.26


def wind_speed_at_2m(wind_speed, height_m):
    """u2 in m s-1 from a wind speed measured at `height_m` above short grass (Eq. 47)."""
    if height_m < 2.0:
        raise ValueError("measurement height must be at or above the 2 m reference")
    return np.asarray(wind_speed, dtype=float) * 4.87 / math.log(67.8 * float(height_m) - 5.42)


def extraterrestrial_radiation(latitude_deg, day_of_year):
    """Ra in MJ m-2 day-1 for a 24-hour period (Eqs. 21-25).

    Eq. 25 needs |tan(phi) tan(delta)| <= 1. Where it is exceeded the sun never
    rises (Ra = 0) or never sets (sunset angle pi); clipping the arccos argument
    gives exactly those limiting cases.
    """
    phi = math.pi / 180.0 * float(latitude_deg)
    if abs(phi) >= math.pi / 2:
        raise ValueError("latitude must be strictly between the poles")
    j = np.asarray(day_of_year, dtype=float)
    dr = 1.0 + 0.033 * np.cos(2.0 * math.pi * j / 365.0)              # Eq. 23
    delta = 0.409 * np.sin(2.0 * math.pi * j / 365.0 - 1.39)          # Eq. 24
    omega_s = np.arccos(np.clip(-math.tan(phi) * np.tan(delta), -1.0, 1.0))  # Eq. 25
    return (24.0 * 60.0 / math.pi) * SOLAR_CONSTANT_MJ_M2_MIN * dr * (
        omega_s * math.sin(phi) * np.sin(delta)
        + math.cos(phi) * np.cos(delta) * np.sin(omega_s))            # Eq. 21


def clear_sky_radiation(ra_mj_m2_day, elevation_m):
    """Rso in MJ m-2 day-1 without calibrated Angstrom coefficients (Eq. 37)."""
    return (0.75 + 2e-5 * np.asarray(elevation_m, dtype=float)) * np.asarray(ra_mj_m2_day, dtype=float)


def net_shortwave_radiation(rs_mj_m2_day):
    """Rns in MJ m-2 day-1 (Eq. 38)."""
    return (1.0 - ALBEDO_REFERENCE_GRASS) * np.asarray(rs_mj_m2_day, dtype=float)


def net_longwave_radiation(tmax_c, tmin_c, ea_kpa, rs_mj_m2_day, rso_mj_m2_day):
    """Rnl (upward loss) in MJ m-2 day-1 (Eq. 39); Rs/Rso is limited to 1.0."""
    relative = np.minimum(np.asarray(rs_mj_m2_day, dtype=float)
                          / np.asarray(rso_mj_m2_day, dtype=float), 1.0)
    tmax_k = np.asarray(tmax_c, dtype=float) + KELVIN_OFFSET
    tmin_k = np.asarray(tmin_c, dtype=float) + KELVIN_OFFSET
    return STEFAN_BOLTZMANN_MJ_K4_M2_DAY * 0.5 * (tmax_k ** 4 + tmin_k ** 4) \
        * (0.34 - 0.14 * np.sqrt(np.asarray(ea_kpa, dtype=float))) * (1.35 * relative - 0.35)


def net_radiation(rs_mj_m2_day, rnl_mj_m2_day):
    """Rn in MJ m-2 day-1 (Eq. 40)."""
    return net_shortwave_radiation(rs_mj_m2_day) - np.asarray(rnl_mj_m2_day, dtype=float)


def daily_et0_terms(*, latitude_deg, day_of_year, elevation_m, tmax_c, tmin_c, rs_mj_m2_day,
                    wind_speed_10m_m_s, ea_kpa, min_u2_m_s=MIN_U2_M_S):
    """All terms of one daily FAO-56 ET0 step (Eq. 6, G = 0 per Eq. 42).

    `ea_kpa` is supplied by the caller so its source (Eq. 14 or Eq. 17) stays
    explicit. `u2` follows Eq. 47 and is floored at `min_u2_m_s`.
    """
    ra = extraterrestrial_radiation(latitude_deg, day_of_year)
    rso = clear_sky_radiation(ra, elevation_m)
    rnl = net_longwave_radiation(tmax_c, tmin_c, ea_kpa, rs_mj_m2_day, rso)
    rn = net_radiation(rs_mj_m2_day, rnl)
    tmean = 0.5 * (np.asarray(tmax_c, dtype=float) + np.asarray(tmin_c, dtype=float))  # Eq. 9
    es = mean_saturation_vapour_pressure(tmax_c, tmin_c)
    u2 = np.maximum(wind_speed_at_2m(wind_speed_10m_m_s, 10.0), float(min_u2_m_s))
    pressure = atmospheric_pressure(elevation_m)
    et0 = penman_monteith_et0(rn, tmean, u2, es, ea_kpa, pressure_kpa=pressure)
    return {"ra_mj_m2_day": ra, "rso_mj_m2_day": rso, "rns_mj_m2_day": net_shortwave_radiation(rs_mj_m2_day),
            "rnl_mj_m2_day": rnl, "rn_mj_m2_day": rn, "tmean_c": tmean, "es_kpa": es, "ea_kpa": np.asarray(ea_kpa, dtype=float),
            "u2_m_s": u2, "pressure_kpa": pressure, "et0_mm_day": et0}
