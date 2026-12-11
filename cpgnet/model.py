"""Causal interval-aware hybrid physics-guided temporal state-space model."""
from dataclasses import dataclass
import torch
from torch import nn
from .physics import GrowthPhysics, PhysicsConfig


@dataclass
class CPGNetOutput:
    observation_mean: torch.Tensor
    observation_log_scale: torch.Tensor
    state: torch.Tensor
    state_uncertainty: torch.Tensor
    phenology: torch.Tensor
    anomaly_score: torch.Tensor
    observation_residual: torch.Tensor
    physics_residual: torch.Tensor
    predicted_growth: torch.Tensor
    physics_growth: torch.Tensor


class CPGNet(nn.Module):
    """Sensor-aware model for [B,T,F] observations and [B,T,3] forcings.

    Forcing channels: interval APAR, dimensionless temperature response,
    senescence/management gate. State channels are bounded vegetation proxy b,
    its interval rate v, continuous phenology descriptor phi, and unresolved q.
    None of these are calibrated biomass, crop stage or measured soil water.
    """
    def __init__(self, observation_features: int, hidden_size: int = 32,
                 physics_config: PhysicsConfig | None = None, *,
                 physics_enabled: bool = True, phenology_enabled: bool = True,
                 cycle_conditioning: bool = False, num_sensors: int = 3):
        super().__init__()
        if observation_features < 1 or hidden_size < 8:
            raise ValueError("observation_features >= 1 and hidden_size >= 8 required")
        if num_sensors < 1:
            raise ValueError("num_sensors must be positive")
        if physics_enabled and physics_config is None:
            raise ValueError("physics_config is required when physics_enabled=True")
        self.observation_features = observation_features
        self.hidden_size = hidden_size
        self.physics_enabled = physics_enabled
        self.phenology_enabled = phenology_enabled
        self.cycle_conditioning = cycle_conditioning
        self.num_sensors = num_sensors
        self.sensor_embedding = nn.Embedding(num_sensors, hidden_size)
        self.encoder = nn.Sequential(
            nn.Linear(observation_features * 2 + hidden_size, hidden_size),
            nn.GELU(), nn.Linear(hidden_size, hidden_size), nn.GELU())
        self.initial_state = nn.Parameter(torch.zeros(hidden_size))
        self.transition = nn.GRUCell(hidden_size + 4 + int(cycle_conditioning), hidden_size)
        self.state_mean = nn.Linear(hidden_size, 4)
        self.state_logvar = nn.Linear(hidden_size, 4)
        self.obs_head = nn.Linear(hidden_size, observation_features * 2)
        self.phenology_head = (
            nn.Sequential(nn.Linear(hidden_size, 16), nn.GELU(), nn.Linear(16, 2))
            if phenology_enabled else None)
        self.growth_head = nn.Linear(hidden_size, 1)
        self.raw_state_update_gate = nn.Parameter(torch.tensor(0.0))
        self.physics = GrowthPhysics(physics_config) if physics_enabled else None

    def forward(self, observations, forcing, dt_days, observation_mask=None,
                feature_mask=None, cycle_features=None, sensor_ids=None,
                forcing_mask=None):
        if not all(torch.is_tensor(x) for x in (observations, forcing, dt_days)):
            raise TypeError("observations, forcing and dt_days must be tensors")
        if observations.ndim != 3:
            raise ValueError("observations must have shape [batch,time,features]")
        b, t, f = observations.shape
        if t < 1:
            raise ValueError("time dimension must be non-empty")
        if (f != self.observation_features or forcing.shape != (b, t, 3)
                or dt_days.shape != (b, t)):
            raise ValueError("incompatible observation/forcing/dt shapes")
        if not observations.is_floating_point() or not forcing.is_floating_point() or not dt_days.is_floating_point():
            raise TypeError("observations, forcing and dt_days must be floating tensors")
        if not torch.isfinite(dt_days).all() or torch.any(dt_days < 0):
            raise ValueError("dt_days must be finite and non-negative")
        if self.cycle_conditioning:
            if cycle_features is None or cycle_features.shape != (b, t, 1):
                raise ValueError("cycle-conditioned comparator requires cycle_features [B,T,1]")
            if not torch.isfinite(cycle_features).all():
                raise ValueError("cycle_features must be finite")
        elif cycle_features is not None:
            raise ValueError("cycle_features are accepted only by cycle_conditioning comparator")
        if sensor_ids is None:
            sensor_ids = torch.zeros((b, t), dtype=torch.long, device=observations.device)
        if (sensor_ids.shape != (b, t)
                or sensor_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                or torch.any(sensor_ids < 0) or torch.any(sensor_ids >= self.num_sensors)):
            raise ValueError("sensor_ids must be integer IDs in [0,num_sensors) with shape [B,T]")
        if observation_mask is None:
            observation_mask = torch.ones((b, t), dtype=torch.bool, device=observations.device)
        elif observation_mask.shape != (b, t) or observation_mask.dtype != torch.bool:
            raise ValueError("observation_mask must be boolean with shape [B,T]")
        if feature_mask is None:
            feature_mask = torch.isfinite(observations)
        elif feature_mask.shape != observations.shape or feature_mask.dtype != torch.bool:
            raise ValueError("feature_mask must be boolean with shape [B,T,F]")
        if forcing_mask is None:
            forcing_mask = torch.isfinite(forcing)
        elif forcing_mask.shape != forcing.shape or forcing_mask.dtype != torch.bool:
            raise ValueError("forcing_mask must be boolean with shape [B,T,3]")
        valid = feature_mask & torch.isfinite(observations) & observation_mask.unsqueeze(-1)
        x = torch.where(valid, observations, torch.zeros_like(observations))
        enc = self.encoder(torch.cat(
            [x, valid.to(x.dtype), self.sensor_embedding(sensor_ids.long())], dim=-1))
        h = self.initial_state.unsqueeze(0).expand(b, -1)
        previous_b = None
        states, uncertainties, obs_means, obs_logs = [], [], [], []
        phen, growth, phys_growth, obs_res, phys_res, scores = [], [], [], [], [], []
        for k in range(t):
            dt = dt_days[:, k]
            ap_ok = forcing_mask[:, k, 0] & torch.isfinite(forcing[:, k, 0])
            ft_ok = forcing_mask[:, k, 1] & torch.isfinite(forcing[:, k, 1])
            sg_ok = forcing_mask[:, k, 2] & torch.isfinite(forcing[:, k, 2])
            # A zero-gap event has no interval over which APAR can be integrated.
            interval_ok = dt > 0
            ap_ok = ap_ok & interval_ok
            ap = torch.where(ap_ok, forcing[:, k, 0], torch.zeros_like(dt)).clamp_min(0)
            ft = torch.where(ft_ok, forcing[:, k, 1], torch.ones_like(dt)).clamp(0, 1)
            sg = torch.where(sg_ok, forcing[:, k, 2], torch.zeros_like(dt)).clamp(0, 1)
            phys_valid = ap_ok & ft_ok
            if self.physics_enabled:
                phys = self.physics(ap, ft, dt.clamp_min(1e-6), sg)
            else:
                phys = torch.zeros_like(ap)
            phys = torch.where(phys_valid, phys, torch.zeros_like(phys))
            prior_parts = [torch.zeros_like(enc[:, k]), torch.log1p(dt).unsqueeze(-1),
                           phys.unsqueeze(-1), ap.unsqueeze(-1), ft.unsqueeze(-1)]
            if self.cycle_conditioning:
                prior_parts.append(cycle_features[:, k])
            h_prior = self.transition(torch.cat(prior_parts, dim=-1), h)
            prior_obs = self.obs_head(h_prior)
            prior_mean, prior_log_scale = prior_obs.chunk(2, dim=-1)
            prior_log_scale = prior_log_scale.clamp(-6, 4)
            learned_rate = self.growth_head(h_prior).squeeze(-1)
            proxy_phys = self.physics.config.proxy_scale * phys if self.physics_enabled else torch.zeros_like(phys)
            if previous_b is None:
                b_prior = torch.sigmoid(self.state_mean(h_prior)[:, 0])
                v_state = torch.zeros_like(b_prior)
                p_res = torch.zeros_like(b_prior)
            else:
                dt_safe = dt.clamp_min(1e-6)
                increment = proxy_phys + learned_rate * dt
                b_prior = (previous_b + increment).clamp(0, 1)
                v_state = increment / dt_safe
                physical_rate = proxy_phys / dt_safe
                p_res = (torch.where(
                    phys_valid, learned_rate / (1 + physical_rate.abs()),
                    torch.zeros_like(learned_rate)) if self.physics_enabled
                    else torch.zeros_like(learned_rate))
            post_parts = [enc[:, k], torch.log1p(dt).unsqueeze(-1),
                          phys.unsqueeze(-1), ap.unsqueeze(-1), ft.unsqueeze(-1)]
            if self.cycle_conditioning:
                post_parts.append(cycle_features[:, k])
            h_post = self.transition(torch.cat(post_parts, dim=-1), h_prior)
            h = torch.where(observation_mask[:, k].unsqueeze(-1), h_post, h_prior)
            raw = self.state_mean(h)
            if previous_b is None:
                b_obs = torch.sigmoid(raw[:, 0])
                b_state = torch.where(observation_mask[:, k], b_obs, b_prior)
            else:
                update = torch.sigmoid(self.raw_state_update_gate)
                b_obs = torch.sigmoid(raw[:, 0])
                b_state = torch.where(
                    observation_mask[:, k], (1 - update) * b_prior + update * b_obs, b_prior)
            previous_b = b_state
            lv = self.state_logvar(h).clamp(-8, 5)
            state = torch.stack([b_state, v_state, torch.tanh(raw[:, 2]), raw[:, 3]], dim=-1)
            residual = torch.where(
                valid[:, k], (observations[:, k] - prior_mean).abs(),
                torch.zeros_like(prior_mean))
            n_valid = valid[:, k].sum(-1).clamp_min(1)
            obs_score = residual.sum(-1) / n_valid
            score = obs_score / torch.exp(prior_log_scale).mean(-1).clamp_min(1e-4) + p_res.abs()
            ph = (self.phenology_head(h) if self.phenology_head is not None
                  else torch.zeros((b, 2), device=h.device, dtype=h.dtype))
            states.append(state)
            uncertainties.append(torch.exp(.5 * lv))
            obs_means.append(prior_mean)
            obs_logs.append(prior_log_scale)
            phen.append(ph)
            growth.append(v_state)
            phys_growth.append(phys)
            obs_res.append(obs_score)
            phys_res.append(p_res)
            scores.append(score)
        stack = lambda xs: torch.stack(xs, dim=1)
        return CPGNetOutput(
            stack(obs_means), stack(obs_logs), stack(states), stack(uncertainties),
            stack(phen), stack(scores), stack(obs_res), stack(phys_res),
            stack(growth), stack(phys_growth))
