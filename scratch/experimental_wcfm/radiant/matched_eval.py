"""Matched scoring of RADIANT against its two baselines on the same hidden tokens.

One protocol for every method. A fixed random share of the clear tokens of a
held-out chunk is hidden (``masked_training_view``, mode ``random``, fixed
seed). The model sees the context only. Persistence uses the last clear
observation strictly before each hidden token, also from the context only.
The calendar baseline is the day-of-year median of the training-partition
chunks. All methods are scored on the tokens for which every available method
predicts, and again on the subset whose hidden token has no same-day visible
observation from the other sensor.

This is reconstruction of hidden observations. It is not a stress claim and
not a forecast-skill claim.
"""
from __future__ import annotations

import numpy as np

from .baselines import calendar_climatology, persistence_last_valid
from .evaluation import paired_cluster_bootstrap, regression_metrics
from .losses import masked_training_view

HIDE_FRACTION = 0.15
HALF_WINDOW_DAYS = 15
BASELINES = ("calendar", "persistence")


def token_dates(chunk):
    """Acquisition date of every token as ``day_index`` days after the chunk start."""
    day = np.asarray(chunk.day_index)
    if day.ndim != 2:
        raise ValueError("day_index must be [pixels, tokens]")
    return np.datetime64(str(chunk.metadata["start_date"]), "D") + day.astype("timedelta64[D]")


def hidden_token_view(chunk, *, seed, fraction=HIDE_FRACTION):
    """Context batch and the boolean mask of the tokens hidden for scoring."""
    context, hidden = masked_training_view(chunk, seed, mode="random", fraction=fraction)
    return context, np.asarray(hidden, bool)


def persistence_on_hidden(chunk, context, hidden):
    """Last clear observation strictly before each hidden token, from the context only.

    Same-day observations of one pixel are collapsed to their median first,
    because the persistence contract requires unique days.
    """
    reflectance = np.asarray(chunk.reflectance, float)
    visible, dates = np.asarray(context.token_mask, bool), token_dates(chunk)
    out = np.full(reflectance.shape, np.nan)
    for i in range(reflectance.shape[0]):
        targets, source = np.flatnonzero(hidden[i]), np.flatnonzero(visible[i])
        if not targets.size or not source.size:
            continue
        days = np.unique(dates[i, source])
        collapsed = np.stack([np.median(reflectance[i, source][dates[i, source] == d], axis=0) for d in days])
        for k in range(reflectance.shape[2]):
            out[i, targets, k] = persistence_last_valid(collapsed[:, k][None, :], days, dates[i, targets])[0]
    return out


def training_calendar(train_chunks, target_dates, *, half_window_days=HALF_WINDOW_DAYS):
    """Day-of-year median reflectance of the training partition for the target dates.

    Each training farm first contributes the mean over its clear pixels per
    acquisition day, so a large farm does not outweigh a small one; the median
    is then taken over farms in a circular window. One curve serves every
    target pixel: the baseline knows the calendar, not the farm. A day-of-year
    window without training observations stays NaN.
    """
    rows, days = [], []
    for chunk in train_chunks:
        reflectance, valid = np.asarray(chunk.reflectance, float), np.asarray(chunk.token_mask, bool)
        dates = token_dates(chunk)
        for d in np.unique(dates[valid]):
            rows.append(reflectance[valid][dates[valid] == d].mean(axis=0))
            days.append(d)
    values = np.asarray(rows, float)
    targets = np.asarray(target_dates).astype("datetime64[D]")
    return np.stack([calendar_climatology(values[:, k][None, :], np.asarray(days), targets,
                                          half_window_days=half_window_days)[0]
                     for k in range(values.shape[1])], axis=1)


def hidden_token_table(chunk, context, hidden, model_prediction, calendar_dates, calendar_values):
    """One row per hidden token: observation, the predictions, farm, same-day sibling flag.

    ``calendar_values`` holds one row per date of the sorted ``calendar_dates``.
    ``model_prediction`` is [pixels, n_tokens, n_bands] or None when no model
    checkpoint is scored.
    """
    reflectance = np.asarray(chunk.reflectance, float)
    visible, dates = np.asarray(context.token_mask, bool), token_dates(chunk)
    groups = np.asarray(chunk.group_id).astype(str).reshape(-1)
    if len(set(groups)) != 1:
        raise ValueError("a chunk must hold exactly one farm")
    persistence = persistence_on_hidden(chunk, context, hidden)
    pixels, tokens = np.nonzero(hidden)
    when = np.searchsorted(np.asarray(calendar_dates).astype("datetime64[D]"), dates[pixels, tokens])
    return {
        "observed": reflectance[pixels, tokens],
        "model": None if model_prediction is None else np.asarray(model_prediction, float)[pixels, tokens],
        "calendar": np.asarray(calendar_values, float)[when],
        "persistence": persistence[pixels, tokens],
        "groups": np.full(len(pixels), groups[0]),
        # A visible observation of the other sensor on the same day: the model
        # can use it, the persistence baseline cannot by its own rule.
        "same_day_visible_sibling": np.array([bool(((dates[i] == dates[i, j]) & visible[i]).any())
                                              for i, j in zip(pixels, tokens)]),
    }


def _metrics(observed, predicted, band_names):
    per_band = {name: regression_metrics(observed[:, k], predicted[:, k]) for k, name in enumerate(band_names)}
    error = predicted - observed
    pooled = {"n_values": int(error.size), "MAE": float(np.mean(np.abs(error))),
              "RMSE": float(np.sqrt(np.mean(error ** 2)))}
    return {"per_band": per_band, "pooled": pooled}


def matched_metrics(tables, *, band_names, n_boot=2000, seed=0):
    """Metrics of every method on the same tokens, with a paired farm-cluster bootstrap.

    ``delta_MAE_baseline_minus_model`` is positive where the model has the
    smaller absolute error. Its interval resamples farms, so with few held-out
    farms it is wide, and it does not by itself rank the methods.
    """
    stack = lambda key: np.concatenate([t[key] for t in tables])  # noqa: E731
    observed, groups = stack("observed"), stack("groups")
    predicted = {m: stack(m) for m in BASELINES}
    has_model = tables[0]["model"] is not None
    if has_model:
        predicted["model"] = stack("model")
    methods = ("model",) + BASELINES if has_model else BASELINES
    n_bands = observed.shape[1]
    common = np.isfinite(observed).all(axis=1)
    for m in methods:
        common &= np.isfinite(predicted[m]).all(axis=1)
    sibling = stack("same_day_visible_sibling")

    def subset(mask):
        y = observed[mask]
        p = {m: predicted[m][mask] for m in methods}
        g = np.repeat(groups[mask], n_bands)
        out = {"n_tokens": int(mask.sum()), "n_farms": int(len(np.unique(groups[mask]))),
               "methods": {m: _metrics(y, p[m], band_names) for m in methods}}
        if has_model and out["n_farms"] >= 2:
            out["paired_farm_bootstrap_MAE"] = {
                m: paired_cluster_bootstrap(y.ravel(), p["model"].ravel(), p[m].ravel(), g,
                                            n_boot=n_boot, seed=seed)
                for m in BASELINES}
        return out

    missing = {m: int((~np.isfinite(predicted[m]).all(axis=1)).sum()) for m in methods}
    return {
        "n_hidden_tokens": int(len(observed)), "n_common_tokens": int(common.sum()),
        "n_hidden_with_same_day_visible_sibling": int(sibling.sum()),
        "n_tokens_without_prediction_by_method": missing,
        "all_common_tokens": subset(common),
        "without_same_day_visible_sibling": subset(common & ~sibling),
        "protocol": {"hide_fraction": HIDE_FRACTION, "masking": "random tokens, fixed seed",
                     "persistence": "last clear observation strictly before the token, context only, "
                                    "same-day collapsed to the median",
                     "calendar": f"training-partition day-of-year median, +-{HALF_WINDOW_DAYS} days",
                     "bootstrap": {"unit": "farm", "n_boot": int(n_boot), "seed": int(seed)}},
        "claim": ("reconstruction of hidden observations on held-out farms and years; "
                  "not a stress claim and not forecast skill"),
    }
