"""Phenology-stage-aware, label-free growth-anomaly baseline.

This is a field-peer diagnostic, not a trained classifier. It detects pixels
whose green-up slope or peak canopy index is unusually low relative to pixels
in the same field and date. Field-wide common-mode stress is not identifiable
from this peer-only baseline.
"""
from __future__ import annotations

import numpy as np
from .reconstruction import linear_interpolation_ndvi

PHASE_CODES = {"trough": 0, "greenup": 1, "peak": 2, "decline": 3, "transition": 4}


def _robust_scale(values, floor=0.0025):
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    return max(1.4826 * float(mad), floor)


def detect_phenology_anomalies(observations, *, threshold: float = 3.0,
                               min_peers: int = 3,
                               greenup_slope_min: float = 0.003,
                               decline_slope_min: float = -0.003) -> dict:
    """Infer field-level phase and score low growth relative to same-field peers."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if min_peers < 2:
        raise ValueError("min_peers must be at least 2")
    ndvi = linear_interpolation_ndvi(
        observations.reflectance, observations.observation_mask
    )
    nf, npix, ndays = ndvi.shape
    padded = np.pad(ndvi, ((0, 0), (0, 0), (2, 2)), mode="edge")
    smooth = np.nanmedian(
        np.lib.stride_tricks.sliding_window_view(padded, 5, axis=-1), axis=-1
    )
    slope = np.diff(smooth, axis=-1, prepend=smooth[..., :1])
    phase = np.full((nf, ndays), PHASE_CODES["transition"], dtype=np.int8)
    score = np.zeros((nf, npix, ndays), dtype=np.float32)
    anomaly = np.zeros((nf, npix, ndays), dtype=bool)

    for fi in range(nf):
        field_curve = np.nanmedian(smooth[fi], axis=0)
        field_slope = np.nanmedian(slope[fi], axis=0)
        q20, q80, q90 = np.nanquantile(field_curve, [.20, .80, .90])
        for t in range(ndays):
            level = field_curve[t]
            rate = field_slope[t]
            if not np.isfinite(level) or not np.isfinite(rate):
                continue
            if level <= q20 + .025 and abs(rate) < .004:
                stage = PHASE_CODES["trough"]
            elif rate >= greenup_slope_min and level < q90:
                stage = PHASE_CODES["greenup"]
            elif rate <= decline_slope_min:
                stage = PHASE_CODES["decline"]
            elif level >= q80 - .025 and abs(rate) < .012:
                stage = PHASE_CODES["peak"]
            else:
                stage = PHASE_CODES["transition"]
            phase[fi, t] = stage

            # Never alert on dormant/trough or normal senescence/decline.
            if stage == PHASE_CODES["greenup"]:
                values = slope[fi, :, t]
                center = float(np.nanmedian(values))
                scale = _robust_scale(values)
                valid = np.isfinite(values)
                if valid.sum() < min_peers + 1:
                    continue
                residual = np.maximum(0.0, (center - values) / scale)
                score[fi, :, t] = np.where(valid, residual, 0.0)
                anomaly[fi, :, t] = valid & (residual >= threshold)
            elif stage == PHASE_CODES["peak"]:
                values = smooth[fi, :, t]
                center = float(np.nanmedian(values))
                scale = _robust_scale(values, floor=.01)
                valid = np.isfinite(values)
                if valid.sum() < min_peers + 1:
                    continue
                residual = np.maximum(0.0, (center - values) / scale)
                score[fi, :, t] = np.where(valid, residual, 0.0)
                anomaly[fi, :, t] = valid & (residual >= threshold)

    return {
        "score": score,
        "anomaly_mask": anomaly,
        "phase": np.broadcast_to(phase[:, None, :], (nf, npix, ndays)).copy(),
        "phase_codes": dict(PHASE_CODES),
        "ndvi": ndvi.astype(np.float32),
        "parameters": {
            "threshold": float(threshold),
            "min_peers": int(min_peers),
            "greenup_slope_min": float(greenup_slope_min),
            "decline_slope_min": float(decline_slope_min),
        },
        "limitations": [
            "same-field pixel peers are not guaranteed spatial neighbors",
            "field-wide common-mode stress may be invisible",
            "phase is inferred from observed NDVI, not independent crop-stage records",
            "cloud contamination and harvest management can confound scores",
        ],
        "claim_boundary": "synthetic/software baseline only; not a validated crop-stress detector",
    }
