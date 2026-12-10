"""Small CPU-trainable NN and physics-regularized biomass models.

The NN and PINN share the same MLP architecture and supervised synthetic
training targets. The PINN adds a one-sided RUE/APAR upper-bound residual.
This is a controlled prototype, not a fully mechanistic PINN.
"""
from __future__ import annotations

import numpy as np
from .metrics import regression_metrics
from .reconstruction import linear_interpolation_ndvi


def _feature_arrays(bundle):
    obs = bundle.training_view()
    ndvi = linear_interpolation_ndvi(obs.reflectance, obs.observation_mask)
    ndvi = np.nan_to_num(ndvi, nan=0.0, posinf=0.0, neginf=0.0)
    weather = np.broadcast_to(obs.weather[:, None, :, :],
                              (obs.weather.shape[0], ndvi.shape[1], ndvi.shape[2], 4))
    day = np.broadcast_to(
        np.linspace(0, 1, ndvi.shape[-1], dtype=np.float32)[None, None, :],
        ndvi.shape)
    mask = obs.observation_mask.astype(np.float32)
    features = np.stack((
        ndvi,
        weather[..., 0] / 30.0,
        weather[..., 1] / 45.0,
        weather[..., 2] / 30.0,
        weather[..., 3] / 10.0,
        day,
        mask,
    ), axis=-1).astype(np.float32)
    radiation = weather[..., 0].astype(np.float32)
    fapar_proxy = np.clip((ndvi - .1) / .7, 0, 1).astype(np.float32)
    return features, radiation, fapar_proxy


def train_growth_model(training_bundle, validation_bundle, *, model_kind: str,
                       epochs: int = 100, learning_rate: float = 2e-3,
                       physics_weight: float = 0.2, seed: int = 42) -> dict:
    """Train on one generator and evaluate on a separate bundle/generator."""
    if model_kind not in ("nn", "pinn"):
        raise ValueError("model_kind must be 'nn' or 'pinn'")
    if epochs < 1 or learning_rate <= 0 or physics_weight < 0:
        raise ValueError("invalid training hyperparameters")
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for trainable PIML experiments") from exc

    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    x_train, rs_train, fapar_train = _feature_arrays(training_bundle)
    x_val, _, _ = _feature_arrays(validation_bundle)
    y_train = training_bundle.evaluation_truth().biomass_g_m2.astype(np.float32)
    y_val = validation_bundle.evaluation_truth().biomass_g_m2.astype(np.float32)

    class GrowthMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(7, 48), nn.Tanh(),
                nn.Linear(48, 24), nn.Tanh(),
                nn.Linear(24, 1), nn.Softplus(),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    model = GrowthMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tx = torch.from_numpy(x_train)
    ty = torch.from_numpy(y_train / 500.0)
    trs = torch.from_numpy(rs_train)
    tfapar = torch.from_numpy(fapar_train)
    scale = 500.0
    history = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = model(tx) * scale
        data_loss = torch.mean(((pred - ty * scale) / scale) ** 2)
        physics_loss = torch.zeros((), dtype=torch.float32)
        if model_kind == "pinn":
            delta = pred[..., 1:] - pred[..., :-1]
            apar_upper = 3.8 * .48 * trs[..., 1:] * tfapar[..., 1:]
            violation = torch.relu(delta - apar_upper) / scale
            physics_loss = torch.mean(violation ** 2)
        total_loss = data_loss + (physics_weight * physics_loss if model_kind == "pinn" else 0.0)
        total_loss.backward()
        optimizer.step()
        history.append({
            "data_loss": float(data_loss.detach()),
            "physics_loss": float(physics_loss.detach()),
            "total_loss": float(total_loss.detach()),
        })

    model.eval()
    with torch.no_grad():
        validation_prediction = (model(torch.from_numpy(x_val)) * scale).cpu().numpy()
    valid = np.isfinite(y_val) & np.isfinite(validation_prediction)
    metrics = regression_metrics(y_val[valid], validation_prediction[valid])
    return {
        "model": model_kind,
        "architecture": "shared_temporal_pointwise_mlp_7x48x24x1",
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "physics_weight": float(physics_weight if model_kind == "pinn" else 0.0),
        "train_pixels": int(y_train.shape[0] * y_train.shape[1]),
        "validation_pixels": int(y_val.shape[0] * y_val.shape[1]),
        "n_validation": int(valid.sum()),
        "metrics": metrics,
        "final_losses": history[-1],
        "training_history": history,
        "claim_boundary": "synthetic-only; supervised model trained on synthetic biomass, cross-generator holdout required",
    }


def compare_trainable_growth_models(training_bundle, validation_bundle, **kwargs) -> dict:
    """Run NN and physics-regularized PINN with matched architecture/budget."""
    nn_result = train_growth_model(training_bundle, validation_bundle,
                                   model_kind="nn", **kwargs)
    pinn_result = train_growth_model(training_bundle, validation_bundle,
                                     model_kind="pinn", **kwargs)
    return {
        "application": "04_rue_informed_growth",
        "protocol": "matched_supervised_nn_vs_rue_upper_bound_pinn",
        "models": {"nn": nn_result, "pinn": pinn_result},
        "comparison_note": "The PINN adds only a one-sided radiation-supported growth bound; it is not a full mechanistic PINN.",
        "claim_boundary": "synthetic-only; independent generator holdout, not real crop validation",
    }
