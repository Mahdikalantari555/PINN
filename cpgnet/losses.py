"""Masked uncertainty-aware objective terms for CPGNet."""
import math
import torch


def masked_gaussian_nll(target, mean, log_scale, mask):
    if target.shape != mean.shape or target.shape != log_scale.shape or target.shape != mask.shape:
        raise ValueError("target, mean, log_scale and mask must have identical shapes")
    if mask.dtype != torch.bool:
        raise TypeError("loss mask must be boolean")
    valid = mask & torch.isfinite(target) & torch.isfinite(mean) & torch.isfinite(log_scale)
    if not torch.any(valid):
        return mean.sum() * 0.0
    z = (target[valid] - mean[valid]) / torch.exp(log_scale[valid]).clamp_min(1e-5)
    return (.5 * z.square() + log_scale[valid]).mean()


def cpgnet_loss(output, observations, feature_mask, *, observation_mask=None,
                lambda_phys=.1, lambda_dyn=.01, lambda_phen=.001, lambda_reg=1e-4):
    weights = (lambda_phys, lambda_dyn, lambda_phen, lambda_reg)
    if not all(math.isfinite(float(w)) and w >= 0 for w in weights):
        raise ValueError("all loss weights must be finite and non-negative")
    if observations.shape != output.observation_mean.shape:
        raise ValueError("observations must match model observation output shape")
    if feature_mask.shape != observations.shape or feature_mask.dtype != torch.bool:
        raise ValueError("feature_mask must be boolean and match observations")
    if observation_mask is not None:
        if observation_mask.shape != observations.shape[:2] or observation_mask.dtype != torch.bool:
            raise ValueError("observation_mask must be boolean with shape [B,T]")
        feature_mask = feature_mask & observation_mask.unsqueeze(-1)
    obs = masked_gaussian_nll(
        observations, output.observation_mean, output.observation_log_scale, feature_mask)
    phys_masked = torch.where(
        torch.isfinite(output.physics_residual), output.physics_residual,
        torch.zeros_like(output.physics_residual))
    phys = phys_masked.square().mean()
    if output.state.shape[1] > 1:
        dyn_delta = output.state[:, 1:, 1] - output.state[:, :-1, 1]
        phen_delta = output.phenology[:, 1:, 0] - output.phenology[:, :-1, 0]
        dyn = dyn_delta.square().mean()
        phen = phen_delta.square().mean()
    else:
        dyn = output.state.sum() * 0.
        phen = output.state.sum() * 0.
    reg = torch.log(output.state_uncertainty.clamp_min(1e-5)).square().mean()
    total = obs + lambda_phys * phys + lambda_dyn * dyn + lambda_phen * phen + lambda_reg * reg
    return total, {"observation": obs, "physics": phys, "dynamics": dyn,
                   "phenology": phen, "regularization": reg}
