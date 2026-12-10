import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest
from synthetic_piml_lab.splits import make_field_split, make_temporal_split, FieldSplit, TemporalSplit


def test_field_split_is_reproducible_and_disjoint():
    a = make_field_split(20, seed=13)
    b = make_field_split(20, seed=13)
    assert np.array_equal(a.train, b.train)
    assert np.array_equal(a.validation, b.validation)
    assert np.array_equal(a.test, b.test)
    assert set(a.train).isdisjoint(a.validation)
    assert set(a.train).isdisjoint(a.test)
    assert set(a.validation).isdisjoint(a.test)
    assert len(np.concatenate((a.train, a.validation, a.test))) == 20


def test_temporal_split_is_ordered_and_disjoint():
    split = make_temporal_split(101)
    assert split.train_days[-1] < split.validation_days[0]
    assert split.validation_days[-1] < split.test_days[0]
    assert len(np.concatenate((split.train_days, split.validation_days, split.test_days))) == 101


def test_split_validation_rejects_leakage_and_invalid_sizes():
    with pytest.raises(ValueError, match="overlap"):
        FieldSplit(np.array([0, 1]), np.array([1]), np.array([2])).validate(3)
    with pytest.raises(ValueError, match="chronological"):
        TemporalSplit(np.array([1]), np.array([0]), np.array([2])).validate(3)
    with pytest.raises(ValueError, match="three-way"):
        make_field_split(2)


def test_field_split_keeps_all_three_partitions_nonempty_for_skewed_fractions():
    for n_fields in (3, 4, 5, 10):
        split = make_field_split(n_fields, fractions=(.8, .1, .1), seed=17)
        assert len(split.train) >= 1
        assert len(split.validation) >= 1
        assert len(split.test) >= 1
        assert len(np.concatenate((split.train, split.validation, split.test))) == n_fields
