"""Differentiable candidate RUE/APAR process kernel; not approved for real-data use."""
from dataclasses import dataclass
import math
import torch
from torch import nn


@dataclass(frozen=True)
class PhysicsConfig:
    rue_min: float
    rue_max: float
    initial_rue: float
    residual_rate_max: float
    senescence_rate_max: float
    apar_unit: str
    rue_unit: str
    proxy_unit: str
    proxy_scale: float
    reference_note: str

    def __post_init__(self):
        numeric = (self.rue_min, self.rue_max, self.initial_rue,
                   self.residual_rate_max, self.senescence_rate_max,
                   self.proxy_scale)
        if not all(math.isfinite(float(x)) for x in numeric):
            raise ValueError("all physical bounds and scales must be finite")
        if not (0 <= self.rue_min < self.rue_max):
            raise ValueError("Require 0 <= rue_min < rue_max")
        if not self.rue_min < self.initial_rue < self.rue_max:
            raise ValueError("initial_rue must lie strictly inside RUE bounds")
        if self.residual_rate_max < 0 or self.senescence_rate_max < 0:
            raise ValueError("rate bounds must be non-negative")
        labels = (self.apar_unit, self.rue_unit, self.proxy_unit, self.reference_note)
        if not all(isinstance(x, str) and x.strip() for x in labels):
            raise ValueError("APAR/RUE/proxy units and reference_note are mandatory")
        if self.proxy_scale <= 0:
            raise ValueError("proxy_scale must be positive and externally justified")


class GrowthPhysics(nn.Module):
    """Interval process increment from APAR, temperature scalar and event gate.

    APAR is interval-integrated. Temperature response and event gate are
    dimensionless in [0,1]. All units and the proxy conversion are explicit.
    """
    def __init__(self, config: PhysicsConfig):
        super().__init__()
        if not isinstance(config, PhysicsConfig):
            raise ValueError("a valid PhysicsConfig is required")
        self.config = config
        p = (config.initial_rue - config.rue_min) / (config.rue_max - config.rue_min)
        self.raw_rue = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(p)))))
        self.raw_residual = nn.Parameter(torch.tensor(-3.0))
        self.raw_senescence = nn.Parameter(torch.tensor(-3.0))

    @property
    def rue(self):
        c = self.config
        return c.rue_min + (c.rue_max - c.rue_min) * torch.sigmoid(self.raw_rue)

    def forward(self, apar, temperature_response, dt_days, senescence_gate=None):
        values = (apar, temperature_response, dt_days)
        if not all(torch.is_tensor(x) and x.is_floating_point() for x in values):
            raise TypeError("APAR, temperature_response and dt_days must be floating tensors")
        if apar.shape != temperature_response.shape or apar.shape != dt_days.shape:
            raise ValueError("apar, temperature_response and dt_days must have identical shapes")
        if not all(torch.isfinite(x).all() for x in values):
            raise ValueError("physical kernel inputs must be finite")
        if torch.any(apar < 0):
            raise ValueError("APAR must be non-negative")
        if torch.any((temperature_response < 0) | (temperature_response > 1)):
            raise ValueError("temperature_response must be in [0, 1]")
        if torch.any(dt_days <= 0):
            raise ValueError("dt_days must be positive")
        if senescence_gate is None:
            gate = torch.zeros_like(apar)
        else:
            if (not torch.is_tensor(senescence_gate)
                    or senescence_gate.shape != apar.shape
                    or not senescence_gate.is_floating_point()):
                raise ValueError("senescence_gate must be a floating tensor matching APAR")
            if not torch.isfinite(senescence_gate).all():
                raise ValueError("senescence_gate must be finite")
            if torch.any((senescence_gate < 0) | (senescence_gate > 1)):
                raise ValueError("senescence_gate must be in [0, 1]")
            gate = senescence_gate
        residual_rate = self.config.residual_rate_max * torch.tanh(self.raw_residual)
        senescence_rate = self.config.senescence_rate_max * torch.sigmoid(self.raw_senescence)
        return (self.rue * apar * temperature_response
                + residual_rate * dt_days
                - senescence_rate * dt_days * gate)
