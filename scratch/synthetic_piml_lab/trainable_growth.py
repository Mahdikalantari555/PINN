"""Small CPU-trainable NN and physics-regularized biomass models.

The NN and PIML model share the same MLP and supervised synthetic targets.
The physics-regularized variant adds a discrete biomass mass-balance residual:
observed-radiation APAR growth minus a simple phenology/senescence term.
This remains a simplified PIML prototype, not a fully mechanistic PINN.
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from .independent_twin import generate_independent_twin
from .metrics import regression_metrics
from .physics import root_zone_bucket_step
from .reconstruction import linear_interpolation_ndvi
from .simulator import CROP_PARAMETERS, SimulationConfig, generate_dataset


def _feature_arrays(bundle):
    obs = bundle.training_view()
    ndvi = linear_interpolation_ndvi(obs.reflectance, obs.observation_mask)
    ndvi = np.nan_to_num(ndvi, nan=0.0, posinf=0.0, neginf=0.0)
    nf, npix, ndays = ndvi.shape
    weather = np.broadcast_to(obs.weather[:, None, :, :], (nf, npix, ndays, 4))
    day = np.broadcast_to(np.linspace(0, 1, ndays, dtype=np.float32)[None, None, :], ndvi.shape)
    mask = obs.observation_mask.astype(np.float32)
    radiation = weather[..., 0].astype(np.float32)
    temperature = weather[..., 1].astype(np.float32)
    precipitation = weather[..., 2].astype(np.float32)
    et0 = weather[..., 3].astype(np.float32)
    fapar = np.clip((ndvi - .1) / .7, 0, 1).astype(np.float32)
    temperature_factor = np.exp(-((temperature - 29.0) / 11.0) ** 2).astype(np.float32)
    crop_rows = [CROP_PARAMETERS[bundle.config.crop_types[int(domain)]]
                 for domain in obs.crop_domain]
    crop_rue = np.asarray([row["rue"] for row in crop_rows], dtype=np.float32)[:, None, None]
    crop_maturity = np.asarray([row["maturity_tt"] for row in crop_rows], dtype=np.float32)[:, None, None]
    crop_tbase = np.asarray([row["tbase"] for row in crop_rows], dtype=np.float32)[:, None, None]
    thermal_progress = np.cumsum(np.maximum(temperature - crop_tbase, 0), axis=-1) / crop_maturity
    cumulative_apar = np.cumsum(radiation * fapar, axis=-1) / 1000.0
    cumulative_water_balance = np.cumsum(precipitation - et0, axis=-1) / 300.0
    features = np.stack((
        ndvi, radiation / 30.0, temperature / 45.0, precipitation / 30.0,
        et0 / 10.0, day, mask, thermal_progress, cumulative_apar,
        cumulative_water_balance, np.broadcast_to(crop_rue / 3.0, ndvi.shape),
        np.broadcast_to(crop_maturity / 3000.0, ndvi.shape),
    ), axis=-1).astype(np.float32)

    # Reconstruct a transparent one-layer water limitation proxy from weather.
    theta = np.full((nf, npix), .29, dtype=np.float64)
    water_factor = np.zeros((nf, npix, ndays), dtype=np.float32)
    for t in range(ndays):
        demand = et0[:, :, t] * (.35 + .85 * fapar[:, :, t])
        theta, _, _, _ = root_zone_bucket_step(
            theta, precipitation[:, :, t], demand, .34,
            root_depth_mm=1000.0, theta_min=.04)
        water_factor[:, :, t] = np.clip((theta - .08) / .22, 0, 1)

    expected_growth = (
        crop_rue * .48 * radiation * fapar * temperature_factor * water_factor
    ).astype(np.float32)
    ndvi_delta = np.diff(ndvi, axis=-1, prepend=ndvi[..., :1])
    senescence_rate = np.where(ndvi_delta < -.002, .0075, .0015).astype(np.float32)
    physics_valid = np.abs(ndvi_delta) < .15  # mask abrupt harvest-like optical drops
    return features, expected_growth, senescence_rate, physics_valid


def train_growth_model(training_bundle, validation_bundle, *, model_kind: str,
                       epochs: int = 100, learning_rate: float = 2e-3,
                       physics_weight: float = 1.0, seed: int = 42) -> dict:
    """Train on one generator and evaluate on a separate bundle/generator."""
    if model_kind not in ("nn", "pinn", "pinn_misspecified"):
        raise ValueError("model_kind must be 'nn', 'pinn' or 'pinn_misspecified'")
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
    x_train, growth_train, senescence_train, valid_physics_train = _feature_arrays(training_bundle)
    x_val, _, _, _ = _feature_arrays(validation_bundle)
    y_train = training_bundle.evaluation_truth().biomass_g_m2.astype(np.float32)
    y_val = validation_bundle.evaluation_truth().biomass_g_m2.astype(np.float32)

    class GrowthMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(12, 32), nn.Tanh(),
                nn.Dropout(.10),
                nn.Linear(32, 16), nn.Tanh(),
                nn.Linear(16, 1), nn.Softplus(),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    model = GrowthMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    tx = torch.from_numpy(x_train)
    ty = torch.from_numpy(y_train / 500.0)
    t_growth = torch.from_numpy(growth_train[..., 1:])
    t_senescence = torch.from_numpy(senescence_train[..., 1:])
    t_valid_physics = torch.from_numpy(valid_physics_train[..., 1:])
    scale = 500.0
    history = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = model(tx) * scale
        data_loss = torch.mean(((pred - ty * scale) / scale) ** 2)
        physics_loss = torch.zeros((), dtype=torch.float32)
        if model_kind in ("pinn", "pinn_misspecified"):
            delta_pred = pred[..., 1:] - pred[..., :-1]
            senescence = torch.relu(pred[..., :-1] - 30.0) * t_senescence
            # The negative control reverses the sign of APAR-driven growth.
            # It is intentionally wrong and must never be treated as a candidate model.
            expected_delta = ((-t_growth if model_kind == "pinn_misspecified" else t_growth)
                              - senescence)
            residual = (delta_pred - expected_delta) / scale
            if torch.any(t_valid_physics):
                physics_loss = torch.mean(residual[t_valid_physics] ** 2)
        total_loss = data_loss + (physics_weight * physics_loss
                                  if model_kind in ("pinn", "pinn_misspecified") else 0.0)
        total_loss.backward()
        optimizer.step()
        history.append({
            "data_loss": float(data_loss.detach()),
            "physics_loss": float(physics_loss.detach()),
            "total_loss": float(total_loss.detach()),
        })

    model.eval()
    with torch.no_grad():
        train_prediction = (model(tx) * scale).cpu().numpy()
        validation_prediction = (model(torch.from_numpy(x_val)) * scale).cpu().numpy()
    train_valid = np.isfinite(y_train) & np.isfinite(train_prediction)
    valid = np.isfinite(y_val) & np.isfinite(validation_prediction)
    metrics = regression_metrics(y_val[valid], validation_prediction[valid])
    train_metrics = regression_metrics(y_train[train_valid], train_prediction[train_valid])
    return {
        "model": model_kind,
        "architecture": "regularized_temporal_mlp_12x32x16x1",
        "physics_constraint": (
            "misspecified_negative_rue_growth_minus_senescence"
            if model_kind == "pinn_misspecified"
            else "discrete_biomass_balance_rue_apar_minus_senescence"
            if model_kind == "pinn" else "none"
        ),
        "physics_is_negative_control": model_kind == "pinn_misspecified",
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "physics_weight": float(
            physics_weight if model_kind in ("pinn", "pinn_misspecified") else 0.0
        ),
        "train_pixels": int(y_train.shape[0] * y_train.shape[1]),
        "validation_pixels": int(y_val.shape[0] * y_val.shape[1]),
        "n_validation": int(valid.sum()),
        "train_metrics": train_metrics,
        "metrics": metrics,
        "final_losses": history[-1],
        "physics_valid_fraction": float(valid_physics_train[..., 1:].mean()),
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
        "protocol": "matched_supervised_nn_vs_rue_mass_balance_piml",
        "models": {"nn": nn_result, "pinn": pinn_result},
        "comparison_note": "The physics-regularized model adds a discrete RUE/APAR growth-minus-senescence residual; this is a simplified PIML model, not a full mechanistic PINN.",
        "claim_boundary": "synthetic-only; independent generator holdout, not real crop validation",
    }



def compare_physics_negative_control(training_bundle, validation_bundle, **kwargs) -> dict:
    """Compare data-only, correctly signed PIML and deliberately wrong-sign physics.

    All three models share architecture, optimizer budget and initialization seed.
    The wrong-sign arm is a falsification control, not a deployable model.
    """
    models = {
        kind: train_growth_model(training_bundle, validation_bundle,
                                 model_kind=kind, **kwargs)
        for kind in ("nn", "pinn", "pinn_misspecified")
    }
    return {
        "application": "04_rue_informed_growth",
        "protocol": "matched_data_only_correct_physics_misspecified_physics",
        "models": models,
        "negative_control": {
            "model": "pinn_misspecified",
            "perturbation": "reverses the sign of APAR-driven biomass growth",
            "purpose": "test whether the evaluation detects a physically contradictory constraint",
        },
        "claim_boundary": "synthetic-only falsification diagnostic; not real crop validation",
    }


def _compare_three_arms(training_bundle, validation_bundle, **kwargs) -> dict:
    """Matched data-only, correct-physics and wrong-physics comparison."""
    models = {
        kind: train_growth_model(training_bundle, validation_bundle,
                                 model_kind=kind, **kwargs)
        for kind in ("nn", "pinn", "pinn_misspecified")
    }
    return {
        "application": "04_rue_informed_growth",
        "protocol": "matched_nn_correct_physics_misspecified_physics",
        "models": models,
        "claim_boundary": "synthetic-only falsification diagnostic; not real crop validation",
    }


def compare_growth_generalization(training_bundle, same_generator_validation_bundle,
                                  independent_twin_validation_bundle, **kwargs) -> dict:
    """Separate in-domain seed generalization from independent-generator transfer."""
    in_domain = _compare_three_arms(
        training_bundle, same_generator_validation_bundle, **kwargs)
    cross_generator = _compare_three_arms(
        training_bundle, independent_twin_validation_bundle, **kwargs)
    return {
        "application": "04_rue_informed_growth",
        "protocol": "matched_nn_piml_in_domain_vs_independent_generator",
        "in_domain": in_domain,
        "cross_generator": cross_generator,
        "interpretation": "If in-domain succeeds but independent-twin validation fails, the dominant issue is generator/domain shift rather than only optimization.",
        "claim_boundary": "synthetic-only; no real crop validation",
    }



def evaluate_growth_seed_sweep(config: SimulationConfig, train_seeds,
                               validation_seeds, *, epochs: int = 25) -> dict:
    """Evaluate matched NN/PIML across paired train seeds and held-out seeds.

    Each fold reports both same-generator and independent-generator validation.
    The aggregate is a small-sample diagnostic; use more folds for inference.
    """
    train = tuple(int(seed) for seed in train_seeds)
    validation = tuple(int(seed) for seed in validation_seeds)
    if not train or not validation or len(train) != len(validation):
        raise ValueError("train_seeds and validation_seeds must be non-empty and equal length")
    if len(set(train)) != len(train) or len(set(validation)) != len(validation):
        raise ValueError("seed lists must contain unique integers")
    if set(train) & set(validation):
        raise ValueError("training and validation seeds must be disjoint")
    if epochs < 1:
        raise ValueError("epochs must be positive")

    folds = []
    metric_values = {
        condition: {model: {metric: [] for metric in ("rmse", "mae", "bias", "r2")}
                    for model in ("nn", "pinn", "pinn_misspecified")}
        for condition in ("in_domain", "cross_generator")
    }
    for train_seed, validation_seed in zip(train, validation):
        training = generate_dataset(replace(config, seed=train_seed))
        in_domain_validation = generate_dataset(replace(config, seed=validation_seed))
        twin_validation = generate_independent_twin(replace(config, seed=validation_seed))
        fold = compare_growth_generalization(
            training, in_domain_validation, twin_validation,
            epochs=epochs, seed=train_seed)
        folds.append({
            "train_seed": train_seed,
            "validation_seed": validation_seed,
            "in_domain": fold["in_domain"],
            "cross_generator": fold["cross_generator"],
        })
        for condition in ("in_domain", "cross_generator"):
            for model in ("nn", "pinn", "pinn_misspecified"):
                metrics = fold[condition]["models"][model]["metrics"]
                for metric in metric_values[condition][model]:
                    value = metrics.get(metric)
                    if value is not None and np.isfinite(value):
                        metric_values[condition][model][metric].append(float(value))

    aggregate = {}
    for condition, model_results in metric_values.items():
        aggregate[condition] = {}
        for model, metrics in model_results.items():
            aggregate[condition][model] = {
                name: {
                    "mean": float(np.mean(values)) if values else None,
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None,
                    "n_folds": len(values),
                }
                for name, values in metrics.items()
            }
    paired_effects = {}
    for condition in ("in_domain", "cross_generator"):
        paired_effects[condition] = {}
        for label, left, right in (
            ("piml_minus_nn_rmse", "pinn", "nn"),
            ("wrong_physics_minus_correct_rmse", "pinn_misspecified", "pinn"),
        ):
            deltas = []
            for fold in folds:
                left_value = fold[condition]["models"][left]["metrics"].get("rmse")
                right_value = fold[condition]["models"][right]["metrics"].get("rmse")
                if left_value is not None and right_value is not None:
                    deltas.append(float(left_value - right_value))
            paired_effects[condition][label] = {
                "mean_delta_rmse": float(np.mean(deltas)) if deltas else None,
                "std_delta_rmse": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0 if deltas else None,
                "n_pairs": len(deltas),
                "left_lower_rmse_fraction": float(np.mean(np.asarray(deltas) < 0)) if deltas else None,
                "interpretation": "negative favors the left model; descriptive paired effect, not a significance test",
            }

    return {
        "application": "04_rue_informed_growth",
        "protocol": "paired_multiseed_nn_piml_in_domain_and_independent_generator",
        "train_seeds": list(train),
        "validation_seeds": list(validation),
        "epochs": int(epochs),
        "folds": folds,
        "aggregate": aggregate,
        "paired_effects": paired_effects,
        "claim_boundary": "synthetic-only; small-sample paired descriptive robustness and falsification diagnostic, not real crop validation",
    }
