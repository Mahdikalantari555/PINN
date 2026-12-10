"""Command-line smoke runner for the synthetic PIML lab."""
import argparse
import json
import numpy as np
from .simulator import SimulationConfig, generate_dataset

def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic PIML remote-sensing lab")
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--seed", type=int, default=42)
    smoke.add_argument("--fields", type=int, default=3)
    smoke.add_argument("--pixels", type=int, default=8)
    smoke.add_argument("--days", type=int, default=120)
    smoke.add_argument("--stress", choices=("none", "water", "heat", "nutrient"), default="none")
    args = parser.parse_args()
    bundle = generate_dataset(SimulationConfig(n_fields=args.fields,
        pixels_per_field=args.pixels, days=args.days, seed=args.seed, stress_type=args.stress))
    obs, truth = bundle.training_view(), bundle.evaluation_truth()
    assert obs.reflectance.shape == (args.fields, args.pixels, args.days, 3)
    assert truth.biomass_g_m2.shape == (args.fields, args.pixels, args.days)
    assert np.isfinite(obs.reflectance).all() and np.isfinite(truth.biomass_g_m2).all()
    print(json.dumps({"status":"OK", "claim_boundary":"synthetic software validation only",
        "seed":args.seed, "shape":list(obs.reflectance.shape),
        "acquisition_fraction":float(obs.observation_mask.mean()),
        "cloud_fraction":float(truth.cloud_mask.mean()),
        "missing_fraction":float(truth.missing_mask.mean()),
        "stress_days":int(truth.stress_mask.sum()),
        "biomass_range_g_m2":[float(truth.biomass_g_m2.min()),float(truth.biomass_g_m2.max())]},
        sort_keys=True))

if __name__ == "__main__":
    main()
