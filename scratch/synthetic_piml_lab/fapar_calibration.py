"""Synthetic fAPAR observation-proxy calibration diagnostics.

The calibrator is a monotone binned isotonic lookup. It is supervised by
simulator-only latent fAPAR and therefore measures an optimistic synthetic
calibration ceiling, not a field-ready NDVI-to-fAPAR retrieval.
"""
from __future__ import annotations

import numpy as np

from .metrics import regression_metrics
from .reconstruction import linear_interpolation_ndvi


def _savi_from_reflectance(reflectance, soil_adjustment: float = 0.5):
    x = np.asarray(reflectance, dtype=np.float64)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("reflectance must have shape [field, pixel, day, 3]")
    red, nir = x[..., 1], x[..., 2]
    return (1.0 + soil_adjustment) * (nir - red) / np.maximum(
        nir + red + soil_adjustment, 1e-8
    )

def _msavi2_from_reflectance(reflectance):
    """Qi et al. (1994) inductive MSAVI2 from dimensionless red/NIR reflectance."""
    x = np.asarray(reflectance, dtype=np.float64)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("reflectance must have shape [field, pixel, day, 3]")
    if np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 1)):
        raise ValueError("MSAVI2 requires finite reflectance fractions in [0, 1]")
    red, nir = x[..., 1], x[..., 2]
    radicand = (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red)
    if np.any(radicand < -1e-10):
        raise ValueError("MSAVI2 reflectance produced a negative radicand")
    return 0.5 * (2.0 * nir + 1.0 - np.sqrt(np.maximum(radicand, 0.0)))


def _interpolate_index(index, acquisition_mask):
    vi = np.asarray(index, dtype=np.float64)
    mask = np.asarray(acquisition_mask, dtype=bool)
    if vi.shape != mask.shape:
        raise ValueError("index and acquisition mask must have identical shapes")
    days = np.arange(vi.shape[-1])
    out = np.full_like(vi, np.nan, dtype=np.float64)
    for fi in range(vi.shape[0]):
        for pi in range(vi.shape[1]):
            valid = mask[fi, pi] & np.isfinite(vi[fi, pi])
            if not valid.any():
                continue
            if valid.sum() == 1:
                out[fi, pi] = vi[fi, pi, valid][0]
            else:
                out[fi, pi] = np.interp(days, days[valid], vi[fi, pi, valid])
    return out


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
    train_savi = _interpolate_index(
        _savi_from_reflectance(train_obs.reflectance), train_obs.observation_mask)
    train_msavi2 = _interpolate_index(
        _msavi2_from_reflectance(train_obs.reflectance), train_obs.observation_mask)
    train_truth = training_bundle.evaluation_truth().fapar
    mapping = fit_monotone_fapar_mapping(train_ndvi, train_truth, bins=bins)
    savi_mapping = fit_monotone_fapar_mapping(train_savi, train_truth, bins=bins)
    msavi2_mapping = fit_monotone_fapar_mapping(train_msavi2, train_truth, bins=bins)

    results = {}
    for name, bundle in validation_bundles.items():
        obs = bundle.training_view()
        ndvi = linear_interpolation_ndvi(obs.reflectance, obs.observation_mask)
        savi = _interpolate_index(
            _savi_from_reflectance(obs.reflectance), obs.observation_mask)
        msavi2 = _interpolate_index(
            _msavi2_from_reflectance(obs.reflectance), obs.observation_mask)
        truth = bundle.evaluation_truth().fapar
        valid = np.isfinite(ndvi) & np.isfinite(savi) & np.isfinite(msavi2) & np.isfinite(truth)
        baseline = np.clip((ndvi - 0.10) / 0.70, 0, 1)
        calibrated = predict_monotone_fapar(ndvi, mapping)
        savi_calibrated = predict_monotone_fapar(savi, savi_mapping)
        msavi2_calibrated = predict_monotone_fapar(msavi2, msavi2_mapping)
        predictions = {
            "fixed_linear": baseline,
            "isotonic_calibrated": calibrated,
            "isotonic_savi": savi_calibrated,
            "isotonic_msavi2": msavi2_calibrated,
        }
        quartile_edges = np.unique(np.quantile(truth[valid], [0, .25, .5, .75, 1]))
        by_fapar_quartile = {}
        for qi in range(max(0, len(quartile_edges) - 1)):
            qmask = valid & (truth >= quartile_edges[qi]) & (
                truth <= quartile_edges[qi + 1] if qi == len(quartile_edges) - 2
                else truth < quartile_edges[qi + 1])
            if qmask.any():
                by_fapar_quartile[f"q{qi + 1}"] = {
                    method: regression_metrics(truth[qmask], prediction[qmask])
                    for method, prediction in predictions.items()
                }
        results[name] = {
            method: regression_metrics(truth[valid], prediction[valid])
            for method, prediction in predictions.items()
        }
        results[name]["by_fapar_quartile"] = by_fapar_quartile
        results[name]["n"] = int(valid.sum())
        results[name]["claim_boundary"] = (
            "synthetic-only fAPAR proxy diagnostic; latent fAPAR quartiles are evaluator-only; "
            "not an LAI/fAPAR retrieval validation"
        )
    return {
        "application": "04_rue_informed_growth",
        "protocol": "primary_seed_supervised_monotone_fapar_calibration_with_domain_holdouts",
        "mapping": mapping,
        "mappings": {"ndvi": mapping, "savi_l_0_5": savi_mapping},
        "validation": results,
        "claim_boundary": (
            "synthetic-supervised observation-proxy calibration; latent fAPAR is used only "
            "for calibration/evaluation, not available in real remote-sensing inputs"
        ),
    }


def evaluate_fapar_calibration_seed_sweep(config, train_seeds, validation_seeds,
                                          twin_seeds, *, bins: int = 32) -> dict:
    """Paired multi-seed calibration comparison with primary and twin holdouts."""
    from dataclasses import replace
    from .independent_twin import generate_independent_twin
    from .simulator import generate_dataset

    train_seeds = tuple(int(x) for x in train_seeds)
    validation_seeds = tuple(int(x) for x in validation_seeds)
    twin_seeds = tuple(int(x) for x in twin_seeds)
    if not train_seeds or len(train_seeds) != len(validation_seeds) or len(train_seeds) != len(twin_seeds):
        raise ValueError("train, primary-validation and twin-validation seed groups must be nonempty and equal length")
    all_seeds = train_seeds + validation_seeds + twin_seeds
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("all calibration and validation seeds must be unique and disjoint")

    folds = []
    for train_seed, validation_seed, twin_seed in zip(train_seeds, validation_seeds, twin_seeds):
        training = generate_dataset(replace(config, seed=train_seed))
        primary_validation = generate_dataset(replace(config, seed=validation_seed))
        twin_validation = generate_independent_twin(replace(config, seed=twin_seed))
        result = evaluate_fapar_proxy_calibration(
            training,
            {"primary_holdout": primary_validation, "twin_holdout": twin_validation},
            bins=bins,
        )
        folds.append({
            "train_seed": train_seed,
            "validation_seed": validation_seed,
            "twin_seed": twin_seed,
            "validation": result["validation"],
        })

    aggregate = {}
    paired_effects = {}
    for condition in ("primary_holdout", "twin_holdout"):
        aggregate[condition] = {}
        deltas = []
        for method in ("fixed_linear", "isotonic_calibrated", "isotonic_savi", "isotonic_msavi2"):
            aggregate[condition][method] = {}
            for metric in ("rmse", "mae", "bias", "r2"):
                values = [
                    fold["validation"][condition][method][metric]
                    for fold in folds
                    if fold["validation"][condition][method][metric] is not None
                ]
                aggregate[condition][method][metric] = {
                    "mean": float(np.mean(values)) if values else None,
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None,
                    "n_folds": len(values),
                }
        paired_effects[condition] = {}
        for method, label in (
            ("isotonic_calibrated", "isotonic_ndvi_minus_fixed_rmse"),
            ("isotonic_savi", "isotonic_savi_minus_fixed_rmse"),
            ("isotonic_msavi2", "isotonic_msavi2_minus_fixed_rmse"),
        ):
            deltas = []
            for fold in folds:
                fixed = fold["validation"][condition]["fixed_linear"]["rmse"]
                calibrated = fold["validation"][condition][method]["rmse"]
                deltas.append(float(calibrated - fixed))
            paired_effects[condition][label] = {
                "mean_delta_rmse": float(np.mean(deltas)),
                "std_delta_rmse": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "n_pairs": len(deltas),
                "calibrated_worse_fraction": float(np.mean(np.asarray(deltas) > 0)),
                "interpretation": "positive favors fixed NDVI linear mapping; descriptive paired effect, not a significance test",
            }
    return {
        "application": "04_rue_informed_growth",
        "protocol": "paired_multiseed_ndvi_savi_msavi2_fapar_proxy_comparison_primary_and_twin_holdouts",
        "train_seeds": list(train_seeds),
        "validation_seeds": list(validation_seeds),
        "twin_seeds": list(twin_seeds),
        "bins": int(bins),
        "folds": folds,
        "aggregate": aggregate,
        "paired_effects": paired_effects,
        "claim_boundary": "synthetic-supervised multi-seed calibration diagnostic; latent fAPAR is unavailable in real remote-sensing inputs",
    }
