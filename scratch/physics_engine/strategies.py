"""Independent extension points for the four physics-learning strategies.

These protocols deliberately do not implement a trainer or silently activate
multiple strategies. Callers choose and record one strategy at a time.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence

from .contracts import ParameterEstimate, Quantity


class StrategyKind(str,Enum):
    LOSS="physics_informed_loss"
    PRETRAIN="physics_generated_pretraining"
    FEATURES="physics_guided_features"
    CALIBRATION="physics_based_calibration"


@dataclass(frozen=True)
class LossTerm:
    name: str
    value: Any
    weight: float
    unit: str="dimensionless"
    def __post_init__(self):
        if not self.name or self.weight<0: raise ValueError("loss name required and weight must be non-negative")


class PhysicsFeatureProvider(Protocol):
    def features(self, observations: Mapping[str,Quantity], parameters: Mapping[str,float]) -> Mapping[str,Quantity]: ...


class PhysicsLossProvider(Protocol):
    def loss_terms(self, predictions: Mapping[str,Any], forcings: Mapping[str,Quantity],
                   parameters: Mapping[str,float]) -> Sequence[LossTerm]: ...


class PretrainingProvider(Protocol):
    def trajectories(self, *, seed: int, n_sequences: int, horizon: int) -> Any: ...


class CalibrationProvider(Protocol):
    def calibrate(self, observations: Mapping[str,Quantity], *, split_id: str) -> Mapping[str,ParameterEstimate]: ...


@dataclass(frozen=True)
class StrategySelection:
    """Explicit opt-in; combined experiments must enumerate selected arms."""
    enabled: tuple[StrategyKind,...]
    def __post_init__(self):
        if len(set(self.enabled))!=len(self.enabled): raise ValueError("strategies must not be duplicated")
        if not self.enabled: raise ValueError("select at least one strategy")
