#!/usr/bin/env python3
"""Persist the RADIANT local-identifiability diagnostics (synthetic twin; L1 only).

Two registered diagnostics, both covered by unit tests, are run here and
written to a report that can be cited with a git SHA:

1. the coupled process fit of (epsilon, SLA, k_ext) to an independent synthetic
   fAPAR trajectory, with oracle first-day states;
2. the fAPAR-only Beer-Lambert subproblem, which cannot separate SLA from the
   extinction coefficient because it sees their product only.

Identifiability here is local and structural, at one operating point, on a
synthetic twin. It says nothing about parameter recovery from HLS, and an
emulator approximation residual is not evidence about the physical operator.

Usage:
  PYTHONPATH=scratch/experimental_wcfm:. python -X utf8 scratch/radiant_aux/identifiability_check.py \
    --out scratch/results/radiant_identifiability.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experimental_wcfm"))
from radiant.identifiability import (  # noqa: E402
    finite_difference_jacobian, fit_radiant_growth_parameters_to_twin, identifiability_report)
from radiant.simulator import generate_twin  # noqa: E402


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


BOUNDS = {"epsilon": (0.5, 3.0), "sla": (5.0, 25.0), "k_ext": (0.25, 0.85)}   # bounds of the coupled fit


def fapar_only_subproblem():
    """Beer-Lambert canopy proxy over a biomass range: the Jacobian sees SLA * k_ext only."""
    biomass = np.linspace(100.0, 3000.0, 40)
    forward = lambda p: 1.0 - np.exp(-p[0] * p[1] * biomass * 1e-4)  # noqa: E731
    jacobian = finite_difference_jacobian(forward, [15.0, 0.5], relative_step=1e-3)
    return identifiability_report(jacobian, ("sla", "k_ext"), parameter_scales=[20.0, 0.6])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pixels", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--seeds", type=int, nargs="+", default=[418, 419])
    p.add_argument("--max-nfev", type=int, default=300)
    args = p.parse_args(argv)
    runs = []
    for seed in args.seeds:
        twin = generate_twin(4, 180, seed)
        for pixel in args.pixels:
            report = fit_radiant_growth_parameters_to_twin(twin, pixel, max_nfev=args.max_nfev)
            ident = report["identifiability"]
            fitted = report["parameters"]
            # A parameter within 1 % of its range from a bound is pinned by the
            # bound, not located by the data.
            at_bound = [name for name, value in fitted.items()
                        if min(value - BOUNDS[name][0], BOUNDS[name][1] - value) <= 0.01 * np.ptp(BOUNDS[name])]
            observed_std = float(np.std(np.asarray(twin.truth["fapar"][pixel], dtype=float)))
            runs.append({"seed": seed, "pixel": pixel, "status": report["status"], "success": report["success"],
                         "nfev": report["nfev"], "rmse": report["rmse"],
                         "rmse_over_observed_fapar_std": report["rmse"] / observed_std,
                         "fitted_parameters": fitted, "parameters_at_bounds": at_bound,
                         "twin_truth": {"rue_g_mj": float(twin.truth["rue_g_mj"][pixel]),
                                        "biomass_capacity_g_m2": float(twin.truth["biomass_capacity_g_m2"][pixel])},
                         "identifiability": {k: ident[k] for k in ("status", "rank", "n_parameters",
                                                                    "condition_number", "weak_parameters")}})
            print(f"[identifiability] seed={seed} pixel={pixel} {report['status']} nfev={report['nfev']} "
                  f"rmse={report['rmse']:.5f} rank={ident['rank']}/3 condition={ident['condition_number']:.1f} "
                  f"{ident['status']} fitted={ {k: round(v, 4) for k, v in report['parameters'].items()} } "
                  f"at_bounds={at_bound}")
    sub = fapar_only_subproblem()
    print(f"[identifiability] fAPAR-only SLA/k_ext: rank={sub['rank']}/2 condition={sub['condition_number']:.3g} {sub['status']}")
    coupled = [r for r in runs if r["identifiability"]["status"] == "IDENTIFIABLE"]
    pinned = [r for r in runs if r["parameters_at_bounds"]]
    payload = {
        "schema_version": "radiant-identifiability-check-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(),
        "coupled_process_fit": {"parameter_names": ["epsilon", "sla", "k_ext"],
                                "bounds": {"epsilon": [0.5, 3.0], "sla": [5.0, 25.0], "k_ext": [0.25, 0.85]},
                                "initial_state": "oracle first-day biomass and root-zone water from the twin",
                                "n_runs": len(runs), "n_formally_identifiable_full_rank": len(coupled),
                                "n_runs_with_a_parameter_at_a_bound": len(pinned),
                                "parameters_at_bounds_counts": {name: sum(name in r["parameters_at_bounds"] for r in runs)
                                                                for name in ("epsilon", "sla", "k_ext")},
                                "rmse_over_observed_fapar_std_range": [round(min(r["rmse_over_observed_fapar_std"] for r in runs), 3),
                                                                      round(max(r["rmse_over_observed_fapar_std"] for r in runs), 3)],
                                "reading": ("Full rank is a local structural statement. A fit whose SLA or k_ext "
                                            "stops on a bound is set by the bound, not by the data: the canopy "
                                            "responds to SLA*k_ext, so the two trade off. Individual trait values "
                                            "from RADIANT are therefore not recovered parameters."),
                                "status_counts": {s: sum(r["status"] == s for r in runs)
                                                  for s in sorted({r["status"] for r in runs})},
                                "runs": runs},
        "fapar_only_subproblem": {k: sub[k] for k in ("status", "rank", "n_parameters", "condition_number")},
        "claim": ("local structural identifiability of three process traits on a synthetic twin with oracle "
                  "initial states (L1 in-model); not parameter recovery from HLS and not a field result. "
                  "Full rank does not make the traits practically identifiable when fits stop on a bound."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[identifiability] coupled full-rank runs {len(coupled)}/{len(runs)}; runs with a parameter at a "
          f"bound {len(pinned)}/{len(runs)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
