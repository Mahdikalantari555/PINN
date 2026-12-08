#!/usr/bin/env python
"""
FAO-56 root-zone soil-water balance → daily PISSM stress forcing (`s_prior`).

Implements the daily depletion bookkeeping of FAO-56 (Allen et al., 1998) for a
single homogeneous layer (root zone):

    Dr(t) = min(TAW, max(0, Dr(t-1) + ETc(t) - Peff(t) - Ieff(t) - CR(t)))
    ETc(t) = Kc(t) * ET0(t)
    Ks(t)  = 1                                   if Dr <= RAW
             max(0, (TAW - Dr) / ((1 - p) * TAW))  otherwise
    s_prior(t) = 1 - Ks(t)          # PISSM depletion fraction in [0, 1]

with RAW = p * TAW (readily available water), p = depletion fraction (default 0.5),
TAW = 1000 * (FC - WP) * Zr (default 180 mm for Zr = 1.2 m, FC-WP = 0.15).

Effective precipitation uses the USDA-SCS approximation (FAO-56 eq. 88 style):
    Peff = P * (125 - 0.2 * P) / 125   if P <= 125 mm
           125 + 0.1 * P               otherwise

Irrigation is an explicit input; when unknown it is zero and the caller must
label outputs as `irrigation=absent` (never silently filled from guesswork).
Capillary rise is set to 0 by default.

Kc curve: indicative sugarcane profile (FAO-56 Table 12, indicative only) given
as normalized-cycle-progress breakpoints (default 0.4 / 1.15 / 0.75). Override with
an explicit daily `kc` array for field-specific calibration; never treat defaults
as measured truth.

Every output carries `irrigation_known: False` unless irrigation was supplied,
and `[Stage-1 forcing — L2 ceiling]` labelling. This module computes no claims;
it only materializes forcing.
"""
from __future__ import annotations

import numpy as np

KC_SUGARCANE_PROGRESS = (0.0, 0.3, 0.75, 1.0)   # fraction of cycle progress
KC_SUGARCANE_VALUES = (0.5, 1.15, 1.15, 0.75)   # indicative FAO-56 sugarcane


def kc_sugarcane(progress):
    """Indicative sugarcane Kc as a function of normalized cycle progress in [0, 1]."""
    progress = np.asarray(progress, dtype=float)
    p = np.clip(progress, 0.0, 1.0)
    return np.interp(p, KC_SUGARCANE_PROGRESS, KC_SUGARCANE_VALUES)


def effective_precip(p_mm):
    p = np.asarray(p_mm, dtype=float)
    out = np.where(p <= 125.0, p * (125.0 - 0.2 * p) / 125.0, 125.0 + 0.1 * p)
    return np.clip(out, 0.0, None)


def fao56_water_balance(et0, precip, n_days=None, kc=None, progress=None,
                        zr_m=1.2, taw_mm=180.0, p_depl=0.5,
                        irrigation=None, capillary_rise=None, dr0_mm=0.0):
    """
    Parameters
    ----------
    et0 : (n,) array   FAO-56 reference evapotranspiration [mm/day]
    precip : (n,) array daily precipitation [mm/day]
    kc : (n,) array or None   crop coefficient; if None and progress given, uses kc_sugarcane
    progress : (n,) array in [0, 1] or None   normalized cycle progress for the Kc curve
    irrigation : (n,) array [mm/day] or None  effective irrigation (default 0)
    capillary_rise : (n,) array or None       (default 0)
    Returns dict with s_prior, Dr, Ks, kc, plus metadata flags.
    """
    et0 = np.asarray(et0, dtype=float).ravel()
    precip = np.asarray(precip, dtype=float).ravel()
    if et0.shape != precip.shape:
        raise ValueError("et0 and precip must have the same length")
    if np.any(~np.isfinite(et0)) or np.any(~np.isfinite(precip)):
        raise ValueError("et0/precip contain NaN/inf")
    n = et0.shape[0]
    if n_days is not None and n_days != n:
        raise ValueError("n_days mismatch")
    if np.any(et0 < 0) or np.any(precip < 0):
        raise ValueError("et0/precip must be non-negative")

    if kc is None:
        if progress is None:
            progress = np.linspace(0.0, 1.0, n)
        progress = np.asarray(progress, dtype=float).ravel()
        kc = kc_sugarcane(progress)
    kc = np.asarray(kc, dtype=float).ravel()
    if kc.shape != et0.shape:
        raise ValueError("kc length mismatch")
    if np.any(kc <= 0) or np.any(~np.isfinite(kc)):
        raise ValueError("kc must be positive and finite")

    irrigation_known = irrigation is not None
    irr = (np.zeros(n) if irrigation is None
           else np.asarray(irrigation, dtype=float).ravel())
    if np.any(irr < 0):
        raise ValueError("irrigation must be non-negative")
    if capillary_rise is None:
        cr = np.zeros(n)
    else:
        cr = np.asarray(capillary_rise, dtype=float).ravel()
        if np.any(cr < 0):
            raise ValueError("capillary_rise must be non-negative")

    if not (0.0 < p_depl < 1.0):
        raise ValueError("p_depl must be in (0, 1)")
    if taw_mm <= 0 or zr_m <= 0:
        raise ValueError("taw_mm and zr_m must be positive")
    raw = p_depl * taw_mm

    et_c = kc * et0
    peff = effective_precip(precip)

    dr = np.empty(n)
    dr_prev = float(np.clip(dr0_mm, 0.0, taw_mm))
    for t in range(n):
        dr_t = dr_prev + et_c[t] - peff[t] - irr[t] - cr[t]
        dr_prev = float(np.clip(dr_t, 0.0, taw_mm))
        dr[t] = dr_prev

    ks = np.where(dr <= raw, 1.0,
                  np.maximum(0.0, (taw_mm - dr) / ((1.0 - p_depl) * taw_mm)))
    s_prior = 1.0 - ks
    return {
        "s_prior": s_prior,
        "Dr_mm": dr,
        "Ks": ks,
        "kc": kc,
        "et_c_mm": et_c,
        "peff_mm": peff,
        "taw_mm": float(taw_mm),
        "raw_mm": float(raw),
        "zr_m": float(zr_m),
        "p_depl": float(p_depl),
        "irrigation_known": bool(irrigation_known),
        "claim_level": "[Stage-1 forcing — L2 ceiling] FAO-56 root-zone balance; irrigation unknown if not supplied",
    }
