"""Independent scalar reimplementation of RADIANT stock-flow equations.

The auditor calls the candidate transition to obtain its state, but independently
recomputes expected growth, senescence, residue decay, harvest/export, clipping,
ET and water fluxes. It does not use candidate diagnostic residual fields.
"""
from __future__ import annotations
import argparse
import json
import math
import torch
from radiant.physics import decode_traits, initial_state, process_step


def audit_process_step(initial, weather, traits, events=None, *, tolerance=5e-4,
                       par_fraction=0.48, canopy_removal_fraction=0.70,
                       residue_return_fraction=0.70):
    candidate, _ = process_step(
        initial, weather, traits, events, par_fraction=par_fraction,
        canopy_removal_fraction=canopy_removal_fraction,
        residue_return_fraction=residue_return_fraction)
    B, Cab, Cw, theta_r, theta_s, flood_state, R = initial.unbind(-1)
    Rs, tmin, tmax, tmean, precip, et0 = weather.unbind(-1)
    if events is None:
        events = torch.zeros((*initial.shape[:-1], 5), device=initial.device, dtype=initial.dtype)
    events = events.clamp(0, 1)
    _, removal, irrigation, flood_event, _ = events.unbind(-1)

    # Independent biomass/residue process reconstruction.
    fT = torch.exp(-((tmean - traits["topt"]) / traits["twidth"]) ** 2)
    lai = (traits["sla"] * B * 1e-4).clamp(0, 8)
    fapar = 1 - torch.exp(-traits["k_ext"] * lai)
    apar = par_fraction * Rs.clamp_min(0) * fapar
    fW = ((theta_r - traits["theta_wp"]) /
          (traits["theta_fc"] - traits["theta_wp"]).clamp_min(1e-3)).clamp(0, 1)
    growth = traits["epsilon"] * apar * fT * fW
    senescence = traits["k_sen"] * B * torch.sigmoid((tmean - 18.0) / 4.0)
    decay = R * (1 - math.exp(-1 / 180))
    b_raw = B + growth - senescence
    r_raw = R - decay + senescence
    b_pre = b_raw.clamp(0, 6000)
    r_pre = r_raw.clamp(0, 3000)
    continuous_clip = (b_raw - b_pre).clamp_min(0) + (r_raw - r_pre).clamp_min(0)
    removed = b_pre * (canopy_removal_fraction * removal)
    residue_input = removed * residue_return_fraction
    exported = removed - residue_input
    b_event_raw = b_pre - removed
    r_event_raw = r_pre + residue_input
    b_post = b_event_raw.clamp(0, 6000)
    r_post = r_event_raw.clamp(0, 3000)
    event_clip = (b_event_raw - b_post).clamp_min(0) + (r_event_raw - r_post).clamp_min(0)

    continuous = b_pre + r_pre + decay + continuous_clip - (B + R + growth)
    event = b_post + r_post + exported + event_clip - (b_pre + r_pre)
    total = (b_post + r_post + decay + continuous_clip + event_clip + exported
             - (B + R + growth))
    stock_state = torch.maximum(torch.minimum(candidate[..., 0], torch.tensor(6000., device=initial.device,
                               dtype=initial.dtype)), torch.tensor(0., device=initial.device, dtype=initial.dtype))
    residue_state = candidate[..., 6]
    state_consistency = torch.stack((stock_state - b_post, residue_state - r_post), dim=-1)

    # Independent root-zone water reconstruction (same declared process contract).
    zmm = (traits["z_root_m"] * 1000).clamp_min(100)
    irrigation_mm = 25.0 * irrigation
    infiltration = precip.clamp_min(0) * (1 - flood_event * 0.25) + irrigation_mm
    drainage = (theta_r - traits["theta_fc"]).clamp_min(0) * zmm * 0.08
    kc = (0.35 + 0.85 * (1 - torch.exp(-0.55 * lai))).clamp(0.2, 1.3)
    ks = ((theta_r - traits["theta_wp"]) /
          (0.5 * (traits["theta_fc"] - traits["theta_wp"]).clamp_min(1e-3))).clamp(0, 1)
    et_demand = kc * ks * et0.clamp_min(0)
    available = ((theta_r - 0.02).clamp_min(0) * zmm + infiltration - drainage).clamp_min(0)
    et_actual = torch.minimum(et_demand, available)
    theta_raw = theta_r + (infiltration - et_actual - drainage) / zmm
    runoff = (theta_raw - 0.60).clamp_min(0) * zmm
    theta_expected = theta_raw.clamp(0.02, 0.60)
    water = (candidate[..., 3] - theta_r) * zmm - (infiltration - et_actual - drainage - runoff)
    theta_consistency = candidate[..., 3] - theta_expected

    maximum = lambda value: float(torch.max(torch.abs(value)).detach().cpu())
    checks = {
        "continuous_biomass_residue_g_m2": maximum(continuous),
        "event_transfer_g_m2": maximum(event),
        "total_biomass_residue_g_m2": maximum(total),
        "stock_state_reconstruction_g_m2": maximum(state_consistency),
        "root_zone_water_mm": maximum(water),
        "root_zone_state_reconstruction": maximum(theta_consistency),
    }
    passed = all(value <= tolerance for value in checks.values())
    return {
        "status": "PASS_INTERNAL_ADVERSARIAL_AUDIT" if passed else "FAIL",
        "checks_max_abs": checks,
        "tolerance": float(tolerance),
        "auditor": "independent_scalar_equation_reimplementation",
        "claim": "internal adversarial equation cross-check; not external auditor sign-off",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    traits = decode_traits(torch.zeros(3, 18))
    initial = initial_state(torch.zeros(3, 4), traits)
    initial[:, 0] = torch.tensor([6000., 500., 200.])
    initial[:, 6] = torch.tensor([3000., 100., 2800.])
    weather = torch.tensor([[35., 10., 42., 34., 80., 12.],
                            [18., 8., 28., 20., 2., 3.],
                            [10., 5., 20., 13., 0., 0.]])
    events = torch.zeros(3, 5)
    events[0, 1] = 1.; events[1, 1] = .7; events[2, 2] = 1.
    report = audit_process_step(initial, weather, traits, events)
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if report["status"] != "PASS_INTERNAL_ADVERSARIAL_AUDIT":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
