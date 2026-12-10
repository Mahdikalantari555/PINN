"""Adversarial scalar-ledger audit of the RADIANT daily process transition.

This auditor recomputes closure identities from independently selected stocks
and fluxes. It is an internal executable check, not an external human review.
"""
from __future__ import annotations
import argparse
import json
import torch
from radiant.physics import decode_traits, initial_state, process_step

def audit_process_step(initial, weather, traits, events=None, *, tolerance=1e-4):
    next_state, d = process_step(initial, weather, traits, events)
    b0, r0 = initial[..., 0], initial[..., 6]
    b_pre, r_pre = d["biomass_pre_event"], d["residue_pre_event"]
    b_post, r_post = d["biomass_post_event"], d["residue_post_event"]
    growth, decay = d["growth"], d["residue_decay"]
    continuous = b_pre + r_pre + decay + d["continuous_clip_loss"] - (b0 + r0 + growth)
    event = b_post + r_post + d["biomass_exported"] + d["event_clip_loss"] - (b_pre + r_pre)
    total = (b_post + r_post + decay + d["continuous_clip_loss"] + d["event_clip_loss"]
             + d["biomass_exported"] - (b0 + r0 + growth))
    capacity = d["root_zone_capacity_mm"]
    water = ((next_state[..., 3] - initial[..., 3]) * capacity
             - (d["infiltration_mm"] - d["ET"] - d["drainage_mm"] - d["runoff"]))
    def maximum(value): return float(torch.max(torch.abs(value)).detach().cpu())
    checks = {"continuous_biomass_residue_mm": maximum(continuous),
              "event_transfer_g_m2": maximum(event),
              "total_biomass_residue_g_m2": maximum(total),
              "root_zone_water_mm": maximum(water)}
    passed = all(value <= tolerance for value in checks.values())
    return {"status": "PASS_INTERNAL_ADVERSARIAL_AUDIT" if passed else "FAIL",
            "checks_max_abs": checks, "tolerance": float(tolerance),
            "claim": "independent scalar-ledger recomputation; not external auditor sign-off"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    traits = decode_traits(torch.zeros(3, 17))
    initial = initial_state(torch.zeros(3, 4), traits)
    # Deliberately hit stock-cap and event-transfer edge cases.
    initial[:, 0] = torch.tensor([5900., 500., 200.])
    initial[:, 6] = torch.tensor([2900., 100., 2800.])
    weather = torch.tensor([[35., 10., 42., 34., 80., 12.],
                            [18., 8., 28., 20., 2., 3.],
                            [10., 5., 20., 13., 0., 0.]])
    events = torch.zeros(3, 5)
    events[0, 1] = 1.; events[1, 1] = .7; events[2, 2] = 1.
    report = audit_process_step(initial, weather, traits, events)
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f: json.dump(report, f, indent=2)
    if report["status"] != "PASS_INTERNAL_ADVERSARIAL_AUDIT": raise SystemExit(1)

if __name__ == "__main__": main()
