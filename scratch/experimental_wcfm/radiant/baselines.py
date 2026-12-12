"""Leakage-safe, crop-agnostic baselines for RADIANT time-series evaluation.

Inputs are generic per-pixel target series (e.g. NDVI/LAI). These functions
produce predictions only; the caller must score them with the same masks,
spatial groups, and regression_metrics harness as the candidate model.
"""
from __future__ import annotations

import numpy as np


def _as_2d(values, name):
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError(f"{name} must be [time] or [pixel,time]")
    return x


def _doy(values, name):
    x = np.asarray(values)
    if np.issubdtype(x.dtype, np.datetime64) or x.dtype.kind in "USO":
        try:
            dates = x.astype("datetime64[D]")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain ISO dates or day-of-year values") from exc
        if np.isnat(dates).any():
            raise ValueError(f"{name} contains invalid dates")
        return (dates - dates.astype("datetime64[Y]")).astype(int) + 1
    x = x.astype(float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any((x < 1) | (x > 366)):
        raise ValueError(f"{name} must be a finite 1-D day-of-year array in [1,366]")
    return x


def calendar_climatology(train_values, train_dates_or_doy, target_dates_or_doy,
                         *, half_window_days=15):
    """Pixel-wise circular day-of-year median using training data only.

    Returns [pixel,target_time]. Values outside the seasonal window are not
    borrowed; an empty window yields NaN rather than global/temporal filling.
    """
    values = _as_2d(train_values, "train_values")
    train = _doy(train_dates_or_doy, "train_dates_or_doy")
    target = _doy(target_dates_or_doy, "target_dates_or_doy")
    if values.shape[1] != len(train):
        raise ValueError("train_values time axis must match train dates")
    if not np.isfinite(half_window_days) or not 0 <= half_window_days <= 182:
        raise ValueError("half_window_days must be in [0,182]")
    out = np.full((values.shape[0], len(target)), np.nan, dtype=float)
    period = 365.25
    for j, day in enumerate(target):
        delta = np.abs(train - day)
        distance = np.minimum(delta, period - np.minimum(delta, period))
        selected = distance <= half_window_days
        if selected.any():
            block = values[:, selected]
            for p in range(values.shape[0]):
                finite = block[p, np.isfinite(block[p])]
                if finite.size:
                    out[p, j] = np.median(finite)
    return out


def persistence_last_valid(values, observation_dates, target_dates, mask=None):
    """Last-valid-observation baseline using only dates strictly before target.

    Missing values are skipped per pixel. Same-day observations are excluded,
    which prevents target leakage when multiple sensors share an acquisition day.
    Returns [pixel,target_time], with NaN if no prior valid value exists.
    """
    x = _as_2d(values, "values")
    dates = np.asarray(observation_dates).astype("datetime64[D]")
    targets = np.asarray(target_dates).astype("datetime64[D]")
    if dates.ndim != 1 or targets.ndim != 1 or len(dates) != x.shape[1]:
        raise ValueError("dates must be 1-D and match the observation time axis")
    if np.isnat(dates).any() or np.isnat(targets).any():
        raise ValueError("dates must not contain NaT")
    if len(dates) > 1 and np.any(np.diff(dates).astype("timedelta64[D]").astype(int) <= 0):
        raise ValueError("observation_dates must be strictly increasing and unique")
    valid = np.isfinite(x)
    if mask is not None:
        m = _as_2d(mask, "mask").astype(bool)
        if m.shape != x.shape:
            raise ValueError("mask shape must match values")
        valid &= m
    out = np.full((x.shape[0], len(targets)), np.nan, dtype=float)
    for j, target in enumerate(targets):
        prior = np.flatnonzero(dates < target)
        if not prior.size:
            continue
        for p in range(x.shape[0]):
            candidates = prior[valid[p, prior]]
            if candidates.size:
                out[p, j] = x[p, candidates[-1]]
    return out
