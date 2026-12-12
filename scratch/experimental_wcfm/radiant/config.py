"""Validated, explicit RADIANT config. Defaults are experimental, not preregistered."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, json
from pathlib import Path


@dataclass(frozen=True)
class RadiantConfig:
    seed: int = 42
    d_model: int = 64
    encoder_layers: int = 2
    max_parameters: int = 1_000_000  # accommodates five gated 256x3 sensor emulators plus the RADIANT core
    hidden_dim: int = 64
    daily_dt_days: float = 1.0
    fapar_k: float = 0.38
    rue_g_mj: float = 1.8
    par_fraction: float = 0.48
    tbase_c: float = 9.0
    topt_c: float = 32.0
    tmax_c: float = 45.0
    event_temperature: float = 0.5
    event_sparsity_weight: float = 1e-3
    dynamics_weight: float = 0.0  # reserved; no independent closure loss is implemented yet
    canopy_removal_fraction: float = 0.70  # provisional; requires local calibration
    residue_return_fraction: float = 0.70  # provisional; requires local calibration
    kl_weight: float = 1e-3
    residual_weight: float = 0.1
    masked_observation_weight: float = 0.1  # held-out acquisition reconstruction; not causal forecasting
    batch_size: int = 64
    num_threads: int = 1
    thermal_enabled: bool = False
    sar_enabled: bool = False
    max_cloud_fraction: float = 0.30
    embargo_days: int = 30
    # Deliberately unset until owner pre-registration; the evaluator refuses locked runs.
    cloud_degradation_tolerance: float | None = None
    alert_alpha: float | None = None
    train_years: tuple[int,...] = (2020,2021,2022,2023)
    validation_years: tuple[int,...] = (2024,)
    test_years: tuple[int,...] = (2025,)
    model_version: str = "radiant-0.2-experimental"  # 0.2: hidden tokens decoded, hidden reflectance kept out of the encoder

    def validate(self):
        if self.d_model < 8 or self.encoder_layers < 1 or self.max_parameters < 1:
            raise ValueError("invalid encoder/parameter budget")
        if self.daily_dt_days <= 0 or self.fapar_k <= 0 or self.rue_g_mj <= 0:
            raise ValueError("physical scales must be positive")
        if not self.tbase_c < self.topt_c < self.tmax_c:
            raise ValueError("require tbase < topt < tmax")
        if self.num_threads < 1 or self.batch_size < 1:
            raise ValueError("CPU threads and batch size must be positive")
        if self.dynamics_weight != 0:
            raise ValueError("dynamics_weight must be zero until an independent process-closure loss is implemented")
        if self.masked_observation_weight < 0 or self.residual_weight < 0 or self.kl_weight < 0:
            raise ValueError("objective weights must be non-negative")
        if not 0 <= self.canopy_removal_fraction <= 1 or not 0 <= self.residue_return_fraction <= 1:
            raise ValueError("canopy removal and residue-return fractions must be in [0,1]")
        if not 0 <= self.max_cloud_fraction <= 1:
            raise ValueError("max_cloud_fraction must be in [0,1]")
        years=set(self.train_years)|set(self.validation_years)|set(self.test_years)
        if (set(self.train_years)&set(self.validation_years) or set(self.train_years)&set(self.test_years)
                or set(self.validation_years)&set(self.test_years) or not years):
            raise ValueError("year splits must be non-empty and disjoint")
        if self.cloud_degradation_tolerance is not None and self.cloud_degradation_tolerance < 0:
            raise ValueError("cloud tolerance must be non-negative")
        if self.alert_alpha is not None and not 0 < self.alert_alpha < 1:
            raise ValueError("alert_alpha must be in (0,1)")
        return self

    def canonical_json(self):
        self.validate()
        return json.dumps(asdict(self),sort_keys=True,separators=(",",":"))

    def sha256(self): return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    @classmethod
    def from_json(cls,path):
        payload=json.loads(Path(path).read_text())
        for key in ("train_years","validation_years","test_years"):
            if key in payload: payload[key]=tuple(payload[key])
        return cls(**payload).validate()
