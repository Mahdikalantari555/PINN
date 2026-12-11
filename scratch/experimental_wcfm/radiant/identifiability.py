"""Local parameter identifiability and bounded recovery utilities for RADIANT.
These routines analyze the candidate forward model supplied by the caller.
They do not infer identifiability from an oracle that exposes latent truth.
"""
from __future__ import annotations
import numpy as np

def finite_difference_jacobian(forward, parameters, *, relative_step=1e-4):
    """Central-difference Jacobian of flattened forward outputs wrt parameters."""
    p = np.asarray(parameters, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all():
        raise ValueError("parameters must be a non-empty finite vector")
    if relative_step <= 0: raise ValueError("relative_step must be positive")
    y0 = np.asarray(forward(p), dtype=np.float64)
    if y0.size == 0 or not np.isfinite(y0).all(): raise ValueError("forward model must return finite non-empty outputs")
    jac = np.empty((y0.size, p.size), dtype=np.float64)
    for j in range(p.size):
        step = relative_step * max(abs(p[j]), 1.0)
        plus = p.copy(); minus = p.copy(); plus[j] += step; minus[j] -= step
        yp = np.asarray(forward(plus), dtype=np.float64); ym = np.asarray(forward(minus), dtype=np.float64)
        if yp.shape != y0.shape or ym.shape != y0.shape: raise ValueError("forward output shape changed during finite differences")
        if not np.isfinite(yp).all() or not np.isfinite(ym).all(): raise ValueError("forward model returned non-finite perturbed outputs")
        jac[:, j] = ((yp - ym) / (2.0 * step)).reshape(-1)
    return jac

def identifiability_report(jacobian, parameter_names, *, parameter_scales=None,
                           relative_rank_tolerance=1e-6, maximum_condition=1e6,
                           minimum_scaled_sensitivity=1e-8):
    """SVD-based local identifiability using declared physical parameter scales."""
    j = np.asarray(jacobian, dtype=np.float64); names = tuple(map(str, parameter_names))
    if j.ndim != 2 or j.shape[1] != len(names) or not names: raise ValueError("Jacobian must have one column per named parameter")
    if not np.isfinite(j).all(): raise ValueError("Jacobian must be finite")
    if len(set(names)) != len(names): raise ValueError("parameter names must be unique")
    if not 0 < relative_rank_tolerance < 1 or maximum_condition <= 1: raise ValueError("invalid rank/condition thresholds")
    scales = np.ones(len(names), dtype=np.float64) if parameter_scales is None else np.asarray(parameter_scales, dtype=np.float64)
    if scales.shape != (len(names),) or not np.isfinite(scales).all() or np.any(scales <= 0): raise ValueError("parameter_scales must be positive finite values, one per parameter")
    scaled = j * scales[None, :]; norms = np.linalg.norm(scaled, axis=0)
    normalized = scaled / np.maximum(norms, 1e-30); correlation = normalized.T @ normalized
    singular = np.linalg.svd(scaled, compute_uv=False); largest = float(singular[0]) if singular.size else 0.0
    tolerance = relative_rank_tolerance * largest; rank = int(np.sum(singular > tolerance)) if largest > 0 else 0
    condition = float(singular[0] / singular[-1]) if singular.size and singular[-1] > tolerance else float("inf")
    weak = [names[i] for i, value in enumerate(norms) if value < minimum_scaled_sensitivity]
    status = "IDENTIFIABLE" if rank == len(names) and condition <= maximum_condition and not weak else "NOT_IDENTIFIABLE"
    return {"status": status, "n_observations": int(j.shape[0]), "n_parameters": len(names),
            "rank": rank, "singular_values": singular.tolist(), "condition_number": condition,
            "parameter_names": list(names), "scaled_sensitivity_norms": {name: float(norms[i]) for i, name in enumerate(names)},
            "weak_parameters": weak, "absolute_parameter_correlation": np.abs(correlation).tolist(),
            "parameter_scales": scales.tolist(), "scale_source": "declared_parameter_scales" if parameter_scales is not None else "unit_scales",
            "claim": "local structural/practical identifiability at this operating point only"}

def fit_bounded_parameters(forward, observations, initial, lower, upper, parameter_names,
                           *, parameter_scales=None, max_nfev=1000):
    """Fit a caller-supplied forward operator and report local identifiability."""
    try: from scipy.optimize import least_squares
    except ImportError as exc: raise RuntimeError("bounded parameter recovery requires scipy") from exc
    y = np.asarray(observations, dtype=np.float64).reshape(-1); p0 = np.asarray(initial, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64); hi = np.asarray(upper, dtype=np.float64)
    if p0.ndim != 1 or lo.shape != p0.shape or hi.shape != p0.shape: raise ValueError("initial/lower/upper must be matching 1-D vectors")
    if len(parameter_names) != len(p0) or not np.all(lo < hi) or np.any(p0 < lo) or np.any(p0 > hi): raise ValueError("parameter names or bounds are invalid")
    if not np.isfinite(y).all() or not np.isfinite(p0).all(): raise ValueError("observations and initial parameters must be finite")
    def residual(p):
        prediction = np.asarray(forward(p), dtype=np.float64).reshape(-1)
        if prediction.shape != y.shape or not np.isfinite(prediction).all(): raise ValueError("forward prediction must be finite and match observation shape")
        return prediction - y
    result = least_squares(residual, p0, bounds=(lo, hi), max_nfev=int(max_nfev), x_scale="jac", method="trf")
    ident = identifiability_report(np.asarray(result.jac), parameter_names, parameter_scales=parameter_scales)
    return {"status": "FIT_COMPLETED" if result.success else "FIT_FAILED", "success": bool(result.success),
            "message": str(result.message), "parameters": {name: float(result.x[i]) for i, name in enumerate(parameter_names)},
            "rmse": float(np.sqrt(np.mean(np.square(result.fun)))), "nfev": int(result.nfev),
            "identifiability": ident, "claim": "bounded forward-model fit; acceptance requires independent observations and preregistered tolerances"}


def fit_radiant_growth_parameters_to_twin(twin, pixel_index=0, *, max_nfev=300):
    """Fit RADIANT process traits to an independent synthetic fAPAR trajectory.

    The initial biomass and root-zone water are fixed to the twin's first-day
    latent values to isolate process-parameter sensitivity. This is an oracle-
    initialized synthetic experiment, not an HLS-only retrieval or field result.
    """
    import torch
    from .physics import decode_traits, initial_state, rollout
    i=int(pixel_index)
    if i<0 or i>=np.asarray(twin.truth["fapar"]).shape[0]:
        raise IndexError("pixel_index outside independent twin")
    weather=torch.as_tensor(np.asarray(twin.batch.weather[i:i+1,:,:6]),dtype=torch.float64)
    traits0=decode_traits(torch.zeros(1,18,dtype=torch.float64))
    initial=initial_state(torch.zeros(1,4,dtype=torch.float64),traits0)
    initial[0,0]=float(twin.truth["biomass"][i,0])
    initial[0,3]=float(twin.truth["soil_water"][i,0])
    initial[0,4]=float(twin.truth["soil_water"][i,0])
    observed=np.asarray(twin.truth["fapar"][i],dtype=np.float64)
    def forward(parameters):
        traits={name:value.clone() for name,value in traits0.items()}
        traits["epsilon"]=torch.tensor([parameters[0]],dtype=torch.float64)
        traits["sla"]=torch.tensor([parameters[1]],dtype=torch.float64)
        traits["k_ext"]=torch.tensor([parameters[2]],dtype=torch.float64)
        with torch.no_grad():
            _,diagnostics=rollout(initial,weather,traits)
        return diagnostics["fAPAR"][0].cpu().numpy()
    report=fit_bounded_parameters(
        forward,observed,initial=[1.75,15.0,0.50],lower=[0.5,5.0,0.25],
        upper=[3.0,25.0,0.85],parameter_names=("epsilon","sla","k_ext"),
        parameter_scales=[2.5,20.0,0.60],max_nfev=max_nfev)
    report["observation_source"]="independent_synthetic_twin_fAPAR"
    report["oracle_initial_conditions"]=["first_day_biomass","first_day_root_zone_water"]
    report["claim"]="RADIANT process-forward fit on independent synthetic observations with oracle initial state; not field or HLS-only recovery"
    return report
