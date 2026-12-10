"""Runtime physics-integrity contract checks (framework-agnostic, NumPy).

Static auditing (physics_audit.py) cannot prove behaviour. Every physics-guided
model in this repo must expose its physics right-hand side as a plain callable
`rhs(**inputs) -> array` and pass these checks in a pytest before training:

  C1 target_independence  the physics RHS must not change when the observed
                          target changes (no leakage of y into physics)
  C2 stress_sensitivity   lowering each stress/limitation input must lower
                          growth (the factor is live, not locked to 1)
  C3 unit_consistency     declared units of state derivative and RHS match
  C4 physics_not_gated    the physics weight used in the loss is > 0 and is not
                          a free learnable gain (or is bounded near 1)
  C5 split_disjoint       eval keys and train keys do not overlap

Each check returns (ok: bool, message: str). Use `assert_contract(...)`
inside tests to fail loudly.
"""
from __future__ import annotations

from typing import Callable, Iterable, Mapping

import numpy as np


def target_independence(rhs: Callable[..., np.ndarray], inputs: Mapping[str, np.ndarray],
                        target_key: str, rng_seed: int = 0, tol: float = 1e-9):
    """C1. Perturb inputs[target_key] (if the RHS accepts it) and require no change."""
    base = np.asarray(rhs(**inputs), dtype=float)
    if target_key not in inputs:
        return True, f"C1 ok: '{target_key}' not an input of the physics RHS"
    rng = np.random.default_rng(rng_seed)
    pert = dict(inputs)
    pert[target_key] = np.asarray(inputs[target_key]) + rng.normal(0, 0.1, np.shape(inputs[target_key]))
    diff = float(np.max(np.abs(np.asarray(rhs(**pert), dtype=float) - base)))
    ok = diff <= tol
    return ok, f"C1 {'ok' if ok else 'FAIL'}: max |ΔRHS| = {diff:.3g} when '{target_key}' perturbed"


def stress_sensitivity(rhs: Callable[..., np.ndarray], inputs: Mapping[str, np.ndarray],
                       stress_keys: Iterable[str], low: float = 0.3):
    """C2. Setting each stress factor to `low` must reduce mean growth."""
    base = float(np.mean(rhs(**inputs)))
    msgs, ok_all = [], True
    for k in stress_keys:
        if k not in inputs:
            ok_all = False
            msgs.append(f"C2 FAIL: stress factor '{k}' is not an input of the RHS")
            continue
        pert = dict(inputs)
        pert[k] = np.full(np.shape(inputs[k]), low, dtype=float)
        new = float(np.mean(rhs(**pert)))
        ok = new < base - 1e-12
        ok_all &= ok
        msgs.append(f"C2 {'ok' if ok else 'FAIL'}: {k}={low} gives mean RHS {new:.4g} vs {base:.4g}")
    return ok_all, "; ".join(msgs)


def unit_consistency(state_unit: str, time_unit: str, rhs_unit: str):
    """C3. d(state)/d(time) must carry the RHS unit, compared as strings after normalising."""
    def norm(s: str) -> str:
        return s.replace(" ", "").replace("^-1", "-1").replace("⁻¹", "-1").lower()
    expected = norm(f"{state_unit} {time_unit}^-1")
    ok = norm(rhs_unit) == expected
    return ok, f"C3 {'ok' if ok else 'FAIL'}: d({state_unit})/d({time_unit}) vs RHS [{rhs_unit}]"


def physics_not_gated(lambda_phys: float, learnable_gain: float | None = None,
                      gain_bounds: tuple[float, float] = (0.8, 1.2),
                      process_integrated: bool = False):
    """C4. Physics must enter either as a positive loss or an explicit process transition.

    A zero auxiliary physics-loss weight is valid when the physical equations are
    structurally integrated into the forward state transition (as in RADIANT).
    """
    if lambda_phys <= 0 and not process_integrated:
        return False, f"C4 FAIL: lambda_phys = {lambda_phys} and no process integration declared"
    if learnable_gain is not None and not (gain_bounds[0] <= learnable_gain <= gain_bounds[1]):
        return False, f"C4 FAIL: physics gain {learnable_gain:.3g} outside {gain_bounds}"
    return True, f"C4 ok: lambda_phys = {lambda_phys}, process_integrated={process_integrated}"


def split_disjoint(train_keys: Iterable, eval_keys: Iterable):
    """C5. No (field, pixel, date) key may be both trained on and scored."""
    inter = set(train_keys) & set(eval_keys)
    ok = not inter
    return ok, f"C5 {'ok' if ok else 'FAIL'}: {len(inter)} overlapping keys"


def assert_contract(*results):
    bad = [m for ok, m in results if not ok]
    assert not bad, "physics contract violated:\n  " + "\n  ".join(bad)
