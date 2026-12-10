"""Oracle-vs-observation-proxy RUE parameter recovery diagnostics.

The oracle arm is a positive control that uses simulator-only APAR and
limitation factors. The proxy arm uses model-facing optical/weather inputs.
Neither arm is a real-world biomass estimator.
"""
from __future__ import annotations

import numpy as np

from .metrics import regression_metrics
from .physics import root_zone_bucket_step
from .reconstruction import linear_interpolation_ndvi


def _zero_intercept_slope(x, y, *, min_energy: float = 1e-8):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    denominator = np.sum(x * x, axis=-1)
    numerator = np.sum(x * y, axis=-1)
    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan),
                     where=denominator > min_energy)


def evaluate_rue_parameter_recovery(bundle) -> dict:
    """Compare exact latent-factor recovery with the operational proxy pathway.

    The oracle arm uses latent fAPAR, water, temperature and nutrient factors.
    The proxy arm reconstructs NDVI from model-facing observations, maps NDVI
    linearly to fAPAR, and reconstructs the same simple bucket proxy used by
    the trainable growth features. The oracle is a simulator positive control;
    it is not an admissible model input or evidence of remote-sensing skill.
    """
    obs = bundle.training_view()
    truth = bundle.evaluation_truth()
    rs = np.asarray(obs.weather[..., 0], dtype=np.float64)[:, None, :]
    temp = np.asarray(obs.weather[..., 1], dtype=np.float64)[:, None, :]
    precipitation = np.asarray(obs.weather[..., 2], dtype=np.float64)[:, None, :]
    et0 = np.asarray(obs.weather[..., 3], dtype=np.float64)[:, None, :]

    oracle_apar = (
        0.48 * rs * truth.fapar * truth.temperature_factor
        * truth.water_factor * truth.nutrient_factor
    )
    true_rue = np.asarray(truth.rue_g_mj[..., 0], dtype=np.float64)
    oracle_estimate = _zero_intercept_slope(oracle_apar, truth.growth_g_m2_day)

    ndvi = linear_interpolation_ndvi(obs.reflectance, obs.observation_mask)
    ndvi = np.nan_to_num(ndvi, nan=0.0, posinf=0.0, neginf=0.0)
    fapar_proxy = np.clip((ndvi - 0.10) / (0.80 - 0.10), 0.0, 1.0)
    temperature_factor = np.exp(-((temp - 29.0) / 11.0) ** 2)

    nf, npix, ndays = ndvi.shape
    theta = np.full((nf, npix), 0.29, dtype=np.float64)
    water_proxy = np.zeros((nf, npix, ndays), dtype=np.float64)
    for day in range(ndays):
        demand = et0[:, :, day] * (0.35 + 0.85 * fapar_proxy[:, :, day])
        theta, _, _, _ = root_zone_bucket_step(
            theta, precipitation[:, :, day], demand, 0.34,
            root_depth_mm=1000.0, theta_min=0.04,
        )
        water_proxy[:, :, day] = np.clip((theta - 0.08) / 0.22, 0.0, 1.0)

    proxy_apar = 0.48 * rs * fapar_proxy * temperature_factor * water_proxy
    proxy_estimate = _zero_intercept_slope(proxy_apar, truth.growth_g_m2_day)

    oracle_valid = np.isfinite(oracle_estimate) & np.isfinite(true_rue)
    proxy_valid = np.isfinite(proxy_estimate) & np.isfinite(true_rue)
    if not oracle_valid.any() or not proxy_valid.any():
        raise ValueError("insufficient APAR energy to estimate pixel-level RUE")

    return {
        "application": "04_rue_informed_growth",
        "protocol": "oracle_latent_factors_vs_observation_proxy_parameter_recovery",
        "oracle": {
            "metrics": regression_metrics(true_rue[oracle_valid], oracle_estimate[oracle_valid]),
            "valid_pixels": int(oracle_valid.sum()),
            "input_contract": "simulator-only latent fAPAR, temperature, water and nutrient factors",
        },
        "observation_proxy": {
            "metrics": regression_metrics(true_rue[proxy_valid], proxy_estimate[proxy_valid]),
            "valid_pixels": int(proxy_valid.sum()),
            "input_contract": "NDVI-threshold fAPAR proxy, observed weather and assumed bucket parameters",
        },
        "diagnostics": {
            "mean_true_rue_g_mj": float(np.mean(true_rue)),
            "mean_oracle_estimated_rue_g_mj": float(np.nanmean(oracle_estimate)),
            "mean_proxy_estimated_rue_g_mj": float(np.nanmean(proxy_estimate)),
            "oracle_fapar_rmse_not_applicable": True,
        },
        "claim_boundary": (
            "synthetic-only parameter-recovery diagnostic; oracle arm is not a model input; "
            "proxy arm is not field-calibrated and neither supports real biomass claims"
        ),
    }
