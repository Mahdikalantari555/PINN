"""Typed, unit-labelled contracts for composable physical process modules.

NumPy is the reference backend. PyTorch tensors are accepted without detaching,
so arithmetic in process modules remains differentiable. This is a library
scaffold, not an authorization to interpret an unobserved quantity as truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


def _is_torch(value: Any) -> bool:
    return value.__class__.__module__.startswith("torch")


def _shape(value: Any) -> tuple[int, ...]:
    return tuple(value.shape)


def _finite(value: Any):
    if _is_torch(value):
        import torch
        return torch.isfinite(value)
    return np.isfinite(value)


def _as_mask(mask: Any, values: Any):
    if _is_torch(values):
        import torch
        mask = torch.as_tensor(mask, dtype=torch.bool, device=values.device)
        try:
            return torch.broadcast_to(mask, values.shape)
        except RuntimeError as exc:
            raise ValueError("validity mask is not broadcastable to values") from exc
    mask = np.asarray(mask, dtype=bool)
    try:
        return np.broadcast_to(mask, np.shape(values))
    except ValueError as exc:
        raise ValueError("validity mask is not broadcastable to values") from exc


@dataclass(frozen=True)
class Quantity:
    """An array/scalar, explicit unit, validity mask, and optional std uncertainty.

    Invalid entries may carry NaN, but a non-finite value marked valid is an
    error. Units are intentionally explicit strings at this stage; the graph
    checks exact contracts rather than attempting unsafe implicit conversion.
    """
    values: Any
    unit: str
    valid: Any = True
    uncertainty: Any | None = None

    def __post_init__(self):
        if not self.unit or not isinstance(self.unit, str):
            raise ValueError("unit must be a non-empty string")
        if not _is_torch(self.values):
            object.__setattr__(self, "values", np.asarray(self.values, dtype=float))
        mask = _as_mask(self.valid, self.values)
        finite = _finite(self.values)
        if _is_torch(finite):
            import torch
            if bool(torch.any(mask & ~finite).item()):
                raise ValueError("valid Quantity values must be finite")
            object.__setattr__(self, "valid", mask)
            if self.uncertainty is not None:
                u = self.uncertainty
                if not _is_torch(u):
                    u = torch.as_tensor(u, dtype=self.values.dtype, device=self.values.device)
                if bool(torch.any(mask & (~torch.isfinite(u) | (u < 0))).item()):
                    raise ValueError("valid uncertainty must be finite and non-negative")
                object.__setattr__(self, "uncertainty", u)
        else:
            if np.any(mask & ~finite):
                raise ValueError("valid Quantity values must be finite")
            object.__setattr__(self, "valid", mask)
            if self.uncertainty is not None:
                u = np.asarray(self.uncertainty, dtype=float)
                try:
                    u = np.broadcast_to(u, np.shape(self.values))
                except ValueError as exc:
                    raise ValueError("uncertainty is not broadcastable to values") from exc
                if np.any(mask & (~np.isfinite(u) | (u < 0))):
                    raise ValueError("valid uncertainty must be finite and non-negative")
                object.__setattr__(self, "uncertainty", u)

    @property
    def shape(self) -> tuple[int, ...]:
        return _shape(self.values)


@dataclass(frozen=True)
class ParameterSpec:
    """A parameter's physical unit, admissible interval and optional prior."""
    name: str
    unit: str
    lower: float
    upper: float
    prior_mean: float | None = None
    prior_sd: float | None = None
    source: str = "unspecified"

    def __post_init__(self):
        if not self.name or not self.unit:
            raise ValueError("parameter name and unit are required")
        if not np.isfinite(self.lower) or not np.isfinite(self.upper) or self.lower >= self.upper:
            raise ValueError("parameter bounds must be finite and lower < upper")
        if (self.prior_mean is None) != (self.prior_sd is None):
            raise ValueError("prior_mean and prior_sd must be provided together")
        if self.prior_sd is not None:
            if self.prior_sd <= 0 or not self.lower <= self.prior_mean <= self.upper:
                raise ValueError("prior must have positive sd and a bounded mean")

    def validate(self, value: float) -> float:
        value = float(value)
        if not np.isfinite(value) or not self.lower <= value <= self.upper:
            raise ValueError(f"{self.name}={value} outside [{self.lower}, {self.upper}]")
        return value


@dataclass(frozen=True)
class ParameterEstimate:
    """Calibrated scalar plus uncertainty and training-data provenance."""
    spec: ParameterSpec
    value: float
    std: float | None
    interval95: tuple[float, float] | None
    fitted_on: str
    method: str
    identifiable: bool | None = None

    def __post_init__(self):
        self.spec.validate(self.value)
        if self.std is not None and (not np.isfinite(self.std) or self.std < 0):
            raise ValueError("parameter std must be finite and non-negative")
        if self.interval95 is not None:
            lo, hi = self.interval95
            if not self.spec.lower <= lo <= hi <= self.spec.upper:
                raise ValueError("parameter interval must lie within configured bounds")
        if not self.fitted_on:
            raise ValueError("fitted_on provenance is required")


@dataclass(frozen=True)
class ParameterSet:
    """Immutable name-to-value mapping; estimates may be supplied directly."""
    values: Mapping[str, float | ParameterEstimate]

    def get(self, name: str) -> float:
        if name not in self.values:
            raise KeyError(f"missing physical parameter {name!r}")
        item = self.values[name]
        return float(item.value if isinstance(item, ParameterEstimate) else item)
