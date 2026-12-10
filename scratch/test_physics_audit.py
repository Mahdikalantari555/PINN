"""Tests for the physics-integrity auditor and runtime contract (stdlib + numpy)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "audit"))
import physics_audit as pa  # noqa: E402
import physics_contract as pc  # noqa: E402


def rules(src):
    return {f.rule for f in pa.audit_source(src) if not f.waived}


def test_r1_target_in_physics():
    assert "R1" in rules("apar = fixed * torch.clamp(y, 0, 1)\n")
    assert "R1" not in rules("apar = par * (1 - np.exp(-k * lai))\n")


def test_r2_locked_stress():
    assert "R2" in rules("f_w = torch.ones_like(B)\n")
    assert "R2" in rules("f_vpd = np.ones(n)\n")
    assert "R2" not in rules("f_w = water_curve(deficit)\n")


def test_r3_dead_physics():
    assert "R3" in rules("L_phys = 1\nloss = rec\n")
    assert "R3" in rules("phys = torch.var(fw) * 0.0\n")
    assert "R3" not in rules("L_phys = 1\nloss = rec + lam * L_phys\n")


def test_r4_r5_r6_r7():
    assert "R4" in rules("fixed_par = 10.0\n")
    assert "R5" in rules("self.physics_scale = nn.Parameter(torch.tensor(0.5))\n")
    assert "R6" in rules('ROOT = Path("/home/mahdi/x")\n')
    assert "R7" in rules("time_idx = np.arange(n) / float(n)\n")
    assert "R7" not in rules("t_days = (dates - dates[0]).days\n")


def test_r8_eval_without_split():
    assert "R8" in rules("def evaluate(m, data):\n    return mae(m(data), data)\n")
    assert "R8" not in rules("def evaluate(m, data):\n    d = data[data.split=='test']\n    return d\n")


def test_waiver_requires_reason_and_rule():
    src = "fixed_par = 10.0  # audit-ok: R4 unit test fixture only\n"
    f = [x for x in pa.audit_source(src) if x.rule == "R4"][0]
    assert f.waived and "fixture" in f.waiver_reason
    assert not [x for x in pa.audit_source("fixed_par = 10.0  # audit-ok: R1 wrong rule\n")
                if x.rule == "R4" and x.waived]


def test_known_defects_in_train_real_pinn_are_flagged():
    p = Path(__file__).resolve().parent / "train_real_pinn.py"
    if not p.exists():
        return
    got = {f.rule for f in pa.audit_source(p.read_text(encoding="utf-8")) if not f.waived}
    # Regression guard: until Research/34 fixes land these must stay visible.
    # When a fix lands, delete the rule from this set in the same commit.
    expected_open = {"R1", "R2", "R4", "R5", "R6", "R7", "R8"}
    missing = expected_open - got
    assert not missing, f"auditor no longer sees {missing}: fixed? update Research/34 + ARCHITECTURE.md"


def _rhs_good(apar, f_t, f_w, f_vpd, rue=1.8):
    return rue * apar * f_t * f_w * f_vpd


def _rhs_leaky(apar, f_t, f_w, f_vpd, y):
    return 1.8 * 10.0 * np.clip(y, 0, 1) * f_t


def test_contract_good_rhs_passes():
    n = 20
    inp = dict(apar=np.full(n, 5.0), f_t=np.full(n, 0.9), f_w=np.ones(n), f_vpd=np.ones(n))
    pc.assert_contract(
        pc.target_independence(_rhs_good, inp, "y"),
        pc.stress_sensitivity(_rhs_good, inp, ["f_w", "f_vpd"]),
        pc.unit_consistency("g m-2", "d", "g m-2 d^-1"),
        pc.physics_not_gated(0.1),
        pc.split_disjoint([(1, 1, "2025-01-01")], [(1, 1, "2025-01-17")]),
    )


def test_contract_leaky_rhs_fails():
    n = 20
    inp = dict(apar=np.full(n, 5.0), f_t=np.full(n, 0.9), f_w=np.ones(n), f_vpd=np.ones(n),
               y=np.full(n, 0.6))
    ok1, _ = pc.target_independence(_rhs_leaky, inp, "y")
    ok2, _ = pc.stress_sensitivity(_rhs_leaky, inp, ["f_w"])
    ok3, _ = pc.unit_consistency("1", "index", "g m-2 d^-1")
    ok4, _ = pc.physics_not_gated(0.1, learnable_gain=0.3)
    ok5, _ = pc.split_disjoint([("a",)], [("a",)])
    assert not any([ok1, ok2, ok3, ok4, ok5])
