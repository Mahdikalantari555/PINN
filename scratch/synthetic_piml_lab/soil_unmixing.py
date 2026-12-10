"""Soil-specific temporal endmember unmixing for synthetic optical diagnostics.

This estimates fractional green cover (FVC), NOT fAPAR, LAI or biomass.
It is retrospective/transductive: per-pixel endmembers are estimated from the
same time series being unmixed. It is not a sensor-calibrated retrieval.
"""
from __future__ import annotations

import numpy as np


def _validate(reflectance, valid_mask):
    x = np.asarray(reflectance, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("reflectance must have shape [field, pixel, time, 3] (blue, red, NIR)")
    if valid.shape != x.shape[:-1]:
        raise ValueError("valid_mask must have shape [field, pixel, time]")
    # Invalid acquisitions may legitimately contain NaN (e.g. fill values
    # converted by the HLS adapter). Only model-valid samples must be finite.
    if np.any(~np.isfinite(x[valid])):
        raise ValueError("valid reflectance samples must be finite")
    # Do not constrain reflectance to [0, 1]: atmospherically corrected
    # surface reflectance can contain small negative or >1 values. Clipping
    # here would bias temporal endmembers and conceal upstream QA issues.
    return x, valid


def estimate_soil_specific_fvc(
    reflectance,
    valid_mask,
    *,
    soil_quantile: float = 0.10,
    vegetation_quantile: float = 0.90,
    min_observations: int = 6,
    separation_epsilon: float = 1e-8,
    soil_ndvi_max: float | None = None,
    vegetation_ndvi_min: float | None = None,
) -> dict:
    """Estimate per-pixel FVC using temporal soil/green endmembers.

    Endmembers are robust temporal medians from the lowest/highest NDVI
    quantile observations for each pixel. Abundance is the clipped least-
    squares projection onto the soil-to-vegetation spectral vector.

    The caller must provide a QA-cleared valid_mask. Acquisition availability
    alone is not cloud QA. Endmember fitting uses the full time series, so this
    method is retrospective and must not be used for causal forecasting.
    """
    x, valid = _validate(reflectance, valid_mask)
    if not (0.0 <= soil_quantile < vegetation_quantile <= 1.0):
        raise ValueError("quantiles must satisfy 0 <= soil < vegetation <= 1")
    if min_observations < 3:
        raise ValueError("min_observations must be >= 3")
    if separation_epsilon <= 0 or not np.isfinite(separation_epsilon):
        raise ValueError("separation_epsilon must be finite and positive")
    if soil_ndvi_max is not None and (
        not np.isfinite(soil_ndvi_max) or not -1.0 <= soil_ndvi_max <= 1.0
    ):
        raise ValueError("soil_ndvi_max must be None or within [-1, 1]")
    if vegetation_ndvi_min is not None and (
        not np.isfinite(vegetation_ndvi_min) or not -1.0 <= vegetation_ndvi_min <= 1.0
    ):
        raise ValueError("vegetation_ndvi_min must be None or within [-1, 1]")
    if (soil_ndvi_max is not None and vegetation_ndvi_min is not None
            and soil_ndvi_max >= vegetation_ndvi_min):
        raise ValueError("soil_ndvi_max must be lower than vegetation_ndvi_min")

    red, nir = x[..., 1], x[..., 2]
    denominator = nir + red
    ndvi = np.divide(
        nir - red, denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float64),
        where=np.abs(denominator) > 1e-8,
    )
    nf, npix, nt, nb = x.shape
    soil = np.full((nf, npix, nb), np.nan, dtype=np.float64)
    vegetation = np.full_like(soil, np.nan)
    n_valid = valid.sum(axis=-1).astype(np.int32)
    ndvi_valid = valid & np.isfinite(ndvi)
    n_ndvi_valid = ndvi_valid.sum(axis=-1).astype(np.int32)
    usable = n_ndvi_valid >= min_observations

    for fi in range(nf):
        for pi in range(npix):
            indices = np.flatnonzero(ndvi_valid[fi, pi])
            if indices.size < min_observations:
                continue
            order = indices[np.argsort(ndvi[fi, pi, indices], kind="mergesort")]
            n_tail = max(2, int(np.ceil(order.size * soil_quantile)))
            n_head = max(2, int(np.ceil(order.size * (1.0 - vegetation_quantile))))
            soil[fi, pi] = np.median(x[fi, pi, order[:n_tail]], axis=0)
            vegetation[fi, pi] = np.median(x[fi, pi, order[-n_head:]], axis=0)

    delta = vegetation - soil
    norm2 = np.sum(delta * delta, axis=-1)
    soil_ndvi = np.divide(
        soil[..., 2] - soil[..., 1], soil[..., 2] + soil[..., 1],
        out=np.full((nf, npix), np.nan),
        where=np.abs(soil[..., 2] + soil[..., 1]) > 1e-8,
    )
    vegetation_ndvi = np.divide(
        vegetation[..., 2] - vegetation[..., 1],
        vegetation[..., 2] + vegetation[..., 1],
        out=np.full((nf, npix), np.nan),
        where=np.abs(vegetation[..., 2] + vegetation[..., 1]) > 1e-8,
    )
    soil_support_ok = (
        np.ones((nf, npix), dtype=bool) if soil_ndvi_max is None
        else np.isfinite(soil_ndvi) & (soil_ndvi <= soil_ndvi_max)
    )
    vegetation_support_ok = (
        np.ones((nf, npix), dtype=bool) if vegetation_ndvi_min is None
        else np.isfinite(vegetation_ndvi) & (vegetation_ndvi >= vegetation_ndvi_min)
    )
    support_ok = soil_support_ok & vegetation_support_ok
    identifiable = (
        usable & support_ok & np.isfinite(norm2) & (norm2 > separation_epsilon)
    )
    centered = x - soil[:, :, None, :]
    numerator = np.sum(centered * delta[:, :, None, :], axis=-1)
    fvc = np.full((nf, npix, nt), np.nan, dtype=np.float64)
    projectable = valid & identifiable[:, :, None]
    fvc[projectable] = np.clip(
        numerator[projectable] / np.broadcast_to(norm2[:, :, None], valid.shape)[projectable],
        0.0, 1.0,
    )

    return {
        "fvc": fvc.astype(np.float32),
        "soil_endmember": soil.astype(np.float32),
        "vegetation_endmember": vegetation.astype(np.float32),
        "valid_observations": n_valid,
        "ndvi_valid_observations": n_ndvi_valid,
        "soil_endmember_ndvi": soil_ndvi.astype(np.float32),
        "vegetation_endmember_ndvi": vegetation_ndvi.astype(np.float32),
        "ndvi_endmember_contrast": (vegetation_ndvi - soil_ndvi).astype(np.float32),
        "soil_support_ok": soil_support_ok,
        "vegetation_support_ok": vegetation_support_ok,
        "endmember_support_ok": support_ok,
        "identifiable": identifiable,
        "endmember_separation": np.sqrt(np.maximum(norm2, 0.0)).astype(np.float32),
        "claim_boundary": (
            "synthetic/diagnostic FVC estimate; retrospective per-pixel endmembers; "
            "not fAPAR, LAI, biomass, a causal forecast, or a sensor-calibrated product"
        ),
    }
