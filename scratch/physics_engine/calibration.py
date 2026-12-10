"""Bounded, prior-regularized parameter calibration (SciPy; training data only)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .contracts import ParameterEstimate, ParameterSpec


@dataclass(frozen=True)
class CalibrationResult:
    estimates: Mapping[str,ParameterEstimate]
    cost: float
    success: bool
    message: str
    jacobian_condition: float
    n_residuals: int


def fit_parameters(residual_fn: Callable[[Mapping[str,float]],np.ndarray],
                   specs: Sequence[ParameterSpec], initial: Mapping[str,float], *,
                   fitted_on: str, method: str="bounded_least_squares",
                   max_nfev: int=2000) -> CalibrationResult:
    """Fit named parameters with bounds and optional Gaussian prior penalties.

    `residual_fn` must use training rows only and return finite, already
    standardized residuals. Prior residuals are appended as (theta-mu)/sd.
    The local covariance approximation is diagnostic and not a posterior.
    """
    specs=tuple(specs)
    if not specs or len({s.name for s in specs})!=len(specs):
        raise ValueError("provide unique parameter specs")
    if not fitted_on: raise ValueError("fitted_on split provenance is required")
    names=[s.name for s in specs]
    if set(initial)!=set(names): raise ValueError("initial values must match parameter specs exactly")
    x0=np.array([s.validate(initial[s.name]) for s in specs],dtype=float)
    lo=np.array([s.lower for s in specs]); hi=np.array([s.upper for s in specs])
    calls=0
    def residual(theta):
        nonlocal calls
        calls+=1
        p={s.name:float(v) for s,v in zip(specs,theta)}
        data=np.asarray(residual_fn(p),dtype=float).ravel()
        if not data.size or np.any(~np.isfinite(data)):
            raise ValueError("calibration objective must return non-empty finite residuals")
        prior=np.array([(p[s.name]-s.prior_mean)/s.prior_sd
                        for s in specs if s.prior_sd is not None],dtype=float)
        return np.concatenate((data,prior))
    result=least_squares(residual,x0,bounds=(lo,hi),max_nfev=max_nfev,method="trf")
    r=residual(result.x)
    j=result.jac
    dof=max(1,len(r)-len(specs))
    scale=float(np.dot(r,r)/dof)
    try:
        cov=np.linalg.pinv(j.T@j)*scale
        std=np.sqrt(np.maximum(0,np.diag(cov)))
        condition=float(np.linalg.cond(j.T@j))
    except np.linalg.LinAlgError:
        std=np.full(len(specs),np.nan); condition=float("inf")
    estimates={}
    for i,s in enumerate(specs):
        se=float(std[i]) if np.isfinite(std[i]) else None
        ci=None if se is None else (max(s.lower,float(result.x[i]-1.96*se)),
                                    min(s.upper,float(result.x[i]+1.96*se)))
        estimates[s.name]=ParameterEstimate(s,float(result.x[i]),se,ci,fitted_on,method,
                                             identifiable=bool(np.isfinite(condition) and condition<1e8))
    return CalibrationResult(estimates,float(0.5*np.dot(r,r)),bool(result.success),
                             str(result.message),condition,len(r))
