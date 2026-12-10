"""Synthetic fAPAR observation-proxy calibration diagnostics.

The calibrator is a monotone binned isotonic lookup. It is supervised by
simulator-only latent fAPAR and therefore measures an optimistic synthetic
calibration ceiling, not a field-ready NDVI-to-fAPAR retrieval.
"""
from __future__ import annotations

import numpy as np

from .metrics import regression_metrics
from .reconstruction import linear_interpolation_ndvi


def _pava(values, weights):
    """Weighted pool-adjacent-violators algorithm for a nondecreasing fit."""
    means = []
    masses = []
    starts = []
    ends = []
    for i, (value, weight) in enumerate(zip(values, weights)):
        means.append(float(value))
        masses.append(float(weight))
        starts.append(i)
        ends.append(i + 1)
        while len(means) >= 2 and means[-2] > means[-1]:
            total = masses[-2] + masses[-1]
            pooled = (means[-2] * masses[-2] + means[-1] * masses[-1]) / total
            means[-2:] = [pooled]
            masses[-2:] = [total]
            ends[-2:] = [ends[-1]]
            starts.pop()
    fitted = np.empty(len(values), dtype=np.float64)
    for mean, start, end in zip(means, starts, ends):
        fitted[start:end] = mean
    return fitted


def fit_monotone_fapar_mapping(ndvi, fapar, *, bins: int = 32) -> dict:
    """Fit a bounded monotone NDVI→fAPAR lookup from synthetic calibration pairs."""
    x = np.asarray(ndvi, dtype=np.float64).ravel()
    y = np.asarray(fapar, dtype=np.float64).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if bins < 4 or x.size < bins:
        raise ValueError("need at least four bins and at least one sample per requested bin")
    if np.any((y < 0) | (y > 1)):
        raise ValueError("fAPAR calibration targets must lie in [0, 1]")
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if edges.size < 5:
        raise ValueError("NDVI calibration has insufficient distinct values")
    centers, means, counts = [], [], []
    for i in range(edges.size - 1):
        in_bin = (x >= edges[i]) & (x <= edges[i + 1] if i == edges.size - 2 else x < edges[i + 1])
        if not np.any(in_bin):
            continue
        centers.append(float(np.mean(x[in_bin])))
        means.append(float(np.mean(y[in_bin])))
        counts.append(int(in_bin.sum()))
    fitted = np.clip(_pava(means, counts), 0.0, 1.0)
    return {
        "x_knots": centers,
        "fapar_knots": fitted.tolist(),
        "bin_counts": counts,
        "n_calibration": int(x.size),
        "bins_used": int(len(centers)),
        "method": "quantile_binned_weighted_isotonic_regression",
        "claim_boundary": "synthetic-supervised calibration using latent fAPAR; not field-calibrated",
    }


def predict_monotone_fapar(ndvi, mapping: dict):
    x = np.asarray(ndvi, dtype=np.float64)
    knots = np.asarray(mapping["x_knots"], dtype=np.float64)
    values = np.asarray(mapping["fapar_knots"], dtype=np.float64)
    return np.clip(np.interp(x, knots, values, left=values[0], right=values[-1]), 0, 1)


def evaluate_fapar_proxy_calibration(training_bundle, validation_bundles: dict,
                                     *, bins: int = 32) -> dict:
    """Fit on primary training seed; compare fixed and calibrated maps on holdouts."""
    train_obs = training_bundle.training_view()
    train_ndvi = linear_interpolation_ndvi(train_obs.reflectance, train_obs.observation_mask)
    train_truth = training_bundle.evaluation_truth().fapar
    mapping = fit_monotone_fapar_mapping(train_ndvi, train_truth, bins=bins)

    results = {}
    for name, bundle in validation_bundles.items():
        obs = bundle.training_view()
        ndvi = linear_interpolation_ndvi(obs.reflectance, obs.observation_mask)
        truth = bundle.evaluation_truth().fapar
        valid = np.isfinite(ndvi) & np.isfinite(truth)
        baseline = np.clip((ndvi - 0.10) / 0.70, 0, 1)
        calibrated = predict_monotone_fapar(ndvi, mapping)
        results[name] = {
            "fixed_linear": regression_metrics(truth[valid], baseline[valid]),
            "isotonic_calibrated": regression_metrics(truth[valid], calibrated[valid]),
            "n": int(valid.sum()),
            "claim_boundary": "synthetic-only fAPAR proxy diagnostic; not an LAI/fAPAR retrieval validation",
        }
    return {
        "application": "04_rue_informed_growth",
        "protocol": "primary_seed_supervised_monotone_fapar_calibration_with_domain_holdouts",
        "mapping": mapping,
        "validation": results,
        "claim_boundary": (
            "synthetic-supervised observation-proxy calibration; latent fAPAR is used only "
            "for calibration/evaluation, not available in real remote-sensing inputs"
        ),
    }
