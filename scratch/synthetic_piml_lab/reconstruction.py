"""Transparent baselines for missing NDVI observations."""
from __future__ import annotations
import numpy as np


def ndvi_from_reflectance(reflectance: np.ndarray) -> np.ndarray:
    """Derive NDVI from model-facing blue/red/NIR reflectance."""
    x = np.asarray(reflectance, dtype=float)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("reflectance must have shape [field, pixel, day, 3] (blue, red, nir)")
    red, nir = x[..., 1], x[..., 2]
    return (nir - red) / np.maximum(nir + red, 1e-6)


def linear_interpolation_ndvi(reflectance: np.ndarray, acquisition_mask: np.ndarray) -> np.ndarray:
    """Per-pixel linear interpolation baseline; does not use latent truth or cloud labels."""
    vi = ndvi_from_reflectance(reflectance)
    mask = np.asarray(acquisition_mask, dtype=bool)
    if mask.shape != vi.shape:
        raise ValueError("acquisition_mask must align with [field, pixel, day]")
    days = np.arange(vi.shape[-1])
    output = np.full_like(vi, np.nan, dtype=float)
    for fi in range(vi.shape[0]):
        for pi in range(vi.shape[1]):
            valid = mask[fi, pi] & np.isfinite(vi[fi, pi])
            if not valid.any():
                continue
            if valid.sum() == 1:
                output[fi, pi] = vi[fi, pi, valid][0]
            else:
                output[fi, pi] = np.interp(days, days[valid], vi[fi, pi, valid])
    return output


def persistence_ndvi(reflectance: np.ndarray, acquisition_mask: np.ndarray) -> np.ndarray:
    """Forward-fill persistence baseline, backfilled from first valid acquisition."""
    vi = ndvi_from_reflectance(reflectance)
    mask = np.asarray(acquisition_mask, dtype=bool)
    if mask.shape != vi.shape:
        raise ValueError("acquisition_mask must align with [field, pixel, day]")
    out = np.full_like(vi, np.nan, dtype=float)
    for fi in range(vi.shape[0]):
        for pi in range(vi.shape[1]):
            valid = np.flatnonzero(mask[fi, pi] & np.isfinite(vi[fi, pi]))
            if valid.size:
                out[fi, pi] = vi[fi, pi, valid[0]]
                for day in range(valid[0] + 1, vi.shape[-1]):
                    out[fi, pi, day] = vi[fi, pi, day] if mask[fi, pi, day] else out[fi, pi, day - 1]
    return out
