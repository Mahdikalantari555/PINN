"""Leakage-resistant field-group and chronological split helpers."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FieldSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    def validate(self, n_fields: int) -> "FieldSplit":
        groups = [np.asarray(x, dtype=int) for x in (self.train, self.validation, self.test)]
        if any(x.ndim != 1 or x.size == 0 for x in groups):
            raise ValueError("each field split must be a non-empty 1D index array")
        if any(np.any(x < 0) or np.any(x >= n_fields) for x in groups):
            raise ValueError("field index outside dataset range")
        joined = np.concatenate(groups)
        if np.unique(joined).size != joined.size:
            raise ValueError("field leakage: splits overlap")
        if set(joined.tolist()) != set(range(n_fields)):
            raise ValueError("field split must assign every field exactly once")
        return self


@dataclass(frozen=True)
class TemporalSplit:
    train_days: np.ndarray
    validation_days: np.ndarray
    test_days: np.ndarray

    def validate(self, n_days: int) -> "TemporalSplit":
        parts = [np.asarray(x, dtype=int) for x in
                 (self.train_days, self.validation_days, self.test_days)]
        if any(x.ndim != 1 or x.size == 0 for x in parts):
            raise ValueError("each temporal split must be a non-empty 1D index array")
        joined = np.concatenate(parts)
        if np.any(joined < 0) or np.any(joined >= n_days):
            raise ValueError("day index outside dataset range")
        if np.unique(joined).size != joined.size:
            raise ValueError("temporal leakage: splits overlap")
        if set(joined.tolist()) != set(range(n_days)):
            raise ValueError("temporal split must assign every day exactly once")
        if not (np.max(parts[0]) < np.min(parts[1]) and
                np.max(parts[1]) < np.min(parts[2])):
            raise ValueError("temporal split must preserve chronological order")
        return self


def _fractions(fractions):
    values = np.asarray(fractions, dtype=float)
    if values.shape != (3,) or np.any(values <= 0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("fractions must be three positive values summing to one")
    return values


def make_field_split(n_fields: int, fractions=(.6, .2, .2), seed: int = 42) -> FieldSplit:
    """Assign whole fields to disjoint train/validation/test groups."""
    if n_fields < 3:
        raise ValueError("at least three fields are required for three-way holdout")
    frac = _fractions(fractions)
    order = np.random.default_rng(seed).permutation(n_fields)
    exact = frac * n_fields
    counts = np.floor(exact).astype(int)
    remainder = n_fields - int(counts.sum())
    largest_remainder_order = np.argsort(-(exact - counts), kind="stable")
    counts[largest_remainder_order[:remainder]] += 1
    # Three-way validation requires at least one field per partition. Transfer
    # from the most over-allocated donor rather than creating an empty split.
    for empty in np.flatnonzero(counts == 0):
        donors = np.flatnonzero(counts > 1)
        if donors.size == 0:
            raise ValueError("not enough fields to populate all three splits")
        donor_surplus = counts[donors] - exact[donors]
        donor = donors[int(np.argmax(donor_surplus))]
        counts[donor] -= 1
        counts[empty] += 1
    n_train, n_val, n_test = map(int, counts)
    split = FieldSplit(order[:n_train], order[n_train:n_train+n_val],
                       order[n_train+n_val:n_train+n_val+n_test])
    return split.validate(n_fields)


def make_temporal_split(n_days: int, fractions=(.6, .2, .2)) -> TemporalSplit:
    """Create contiguous chronological train/validation/test windows."""
    if n_days < 3:
        raise ValueError("at least three days are required for three-way temporal split")
    frac = _fractions(fractions)
    n_train = max(1, int(np.floor(n_days * frac[0])))
    n_val = max(1, int(np.floor(n_days * frac[1])))
    if n_train + n_val >= n_days:
        n_train = max(1, n_days - 2)
        n_val = 1
    split = TemporalSplit(np.arange(0, n_train),
        np.arange(n_train, n_train+n_val), np.arange(n_train+n_val, n_days))
    return split.validate(n_days)
