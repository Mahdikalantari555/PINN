#!/usr/bin/env python
"""Numerically identical Numba-JIT drop-in for pissm_full.integrate_B.

Used only by the D2–D8 harness to keep the full run tractable on CPU. The
reference pure-Python integrator in pissm_full.py is untouched; parity is
asserted in scratch/test_d2_d8_harness.py. Falls back to the reference when
numba is unavailable.
"""
import numpy as np

import pissm_full as _reference
_REFERENCE_INTEGRATE = _reference.integrate_B  # captured before install() patches the module

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_NUMBA = False


if HAVE_NUMBA:
    @njit(cache=True)
    def _integrate(n_days, kappa, alpha, s_prior, b0, gamma_sen, phi_sen, w_sen):
        decay = np.exp(-1.0 / 10.0)  # TAU_S = 10 d (pissm_full)
        B = np.empty(n_days)
        B[0] = min(max(b0, 0.01), 0.99)
        s_prev = 0.0
        for t in range(1, n_days):
            sp = s_prior[t]
            s = sp + (s_prev - sp) * decay
            s_prev = s
            z = (float(t) - phi_sen) / w_sen
            z = min(max(z, -60.0), 60.0)
            gate = 1.0 / (1.0 + np.exp(-z))
            b = B[t - 1]
            growth = kappa * alpha * (1.0 - s) * b * (1.0 - b)
            sen = gamma_sen * gate * b
            B[t] = min(max(b + growth - sen, 0.01), 0.99)
        return B


def integrate_B(n_days, kappa, alpha, s_prior=None, b0=0.05,
                gamma_sen=0.004, phi_sen=280.0, w_sen=20.0):
    """Same signature/semantics as pissm_full.integrate_B."""
    n_days = int(n_days)
    if n_days < 1:
        return np.empty(0)
    if s_prior is None:
        s_prior = np.zeros(n_days)
    sp = np.asarray(s_prior, dtype=float)
    if len(sp) < n_days:
        sp = np.pad(sp, (0, n_days - len(sp)))
    if not HAVE_NUMBA:  # pragma: no cover
        return _REFERENCE_INTEGRATE(n_days, kappa, alpha, sp, b0, gamma_sen, phi_sen, w_sen)
    return _integrate(n_days, float(kappa), float(alpha), np.ascontiguousarray(sp),
                      float(b0), float(gamma_sen), float(phi_sen), float(w_sen))


def install(pissm_module):
    """Patch a module's integrator for the duration of this process; return backend name."""
    pissm_module.integrate_B = integrate_B
    return "numba-jit" if HAVE_NUMBA else "python-reference"
