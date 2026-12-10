"""Small split-integrity helpers; LOFO across this estate is not geographic replication."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SplitManifest:
    split_id: str
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    train_groups: tuple[str,...]
    validation_groups: tuple[str,...]
    test_groups: tuple[str,...]
    protocol: str

    def __post_init__(self):
        if not self.split_id or not self.protocol: raise ValueError("split id and protocol are required")
        a,b,c=(np.asarray(x,dtype=int).ravel() for x in
               (self.train_indices,self.validation_indices,self.test_indices))
        if any(x.size==0 for x in (a,b,c)): raise ValueError("train/validation/test splits must be non-empty")
        if np.intersect1d(a,b).size or np.intersect1d(a,c).size or np.intersect1d(b,c).size:
            raise ValueError("row indices leak across train/validation/test")
        if set(self.train_groups)&set(self.test_groups):
            raise ValueError("groups leak between train and test")
        if set(self.train_groups)&set(self.validation_groups):
            raise ValueError("groups leak between train and validation")
        if set(self.validation_groups)&set(self.test_groups):
            raise ValueError("groups leak between validation and test")


def make_lofo_split(groups: Sequence[str], holdout_group: str, *,
                    validation_group: str|None=None) -> SplitManifest:
    """Group-disjoint LOFO indices; optionally reserve a second farm for validation."""
    g=np.asarray(groups).astype(str)
    uniq=tuple(sorted(set(g.tolist())))
    if holdout_group not in uniq: raise ValueError("holdout group not present")
    if validation_group is not None and (validation_group not in uniq or validation_group==holdout_group):
        raise ValueError("validation group must be a distinct present group")
    test=np.flatnonzero(g==holdout_group)
    val=np.flatnonzero(g==validation_group) if validation_group else np.flatnonzero(g!=holdout_group)[:0]
    train=np.flatnonzero((g!=holdout_group)&((g!=validation_group) if validation_group else True))
    if validation_group is None:
        # LOFO evaluator may already own a separate temporal validation subset.
        # Here, use an explicit empty validation only if callers construct a custom manifest.
        raise ValueError("LOFO requires an explicit validation_group to prevent implicit validation leakage")
    return SplitManifest(f"lofo_{holdout_group}",train,val,test,
        tuple(sorted(set(g[train]))),tuple(sorted(set(g[val]))),tuple(sorted(set(g[test]))),
        "leave-one-group-out; validation group held out from training")


def assert_temporal_order(train_dates, validation_dates, test_dates, *, buffer_days: int=0):
    """Fail unless chronological blocks are ordered with the requested embargo."""
    def bounds(x):
        d=np.asarray(x,dtype="datetime64[D]")
        if d.size==0: raise ValueError("date split cannot be empty")
        return d.min(),d.max()
    _,tr_end=bounds(train_dates); va_start,va_end=bounds(validation_dates); te_start,_=bounds(test_dates)
    gap1=int((va_start-tr_end).astype(int)); gap2=int((te_start-va_end).astype(int))
    if gap1<buffer_days or gap2<buffer_days:
        raise ValueError(f"temporal embargo violated: gaps {gap1}/{gap2} d, required {buffer_days} d")
