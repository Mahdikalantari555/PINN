"""Command-line entrypoints for the synthetic PIML lab."""
import argparse
import json
from dataclasses import replace
import numpy as np
from .experiments import evaluate_ndvi_reconstruction
from .manifest import build_manifest, write_manifest
from .rue_baseline import evaluate_rue_baseline
from .rue_calibration import calibrate_rue_baseline
from .rue_sensitivity import analyze_rue_parameter_sensitivity
from .rue_identifiability import analyze_rue_parameter_identifiability
from .rue_parameter_recovery import evaluate_rue_parameter_recovery
from .fapar_calibration import (evaluate_fapar_proxy_calibration,
                                evaluate_fapar_calibration_seed_sweep)
from .simulator import SimulationConfig, generate_dataset
from .twin_evaluation import evaluate_rue_cross_generator
from .ndvi_gap_benchmark import evaluate_ndvi_gap_strata
from .phenology_anomaly import detect_phenology_anomalies
from .independent_twin import generate_independent_twin
from .trainable_growth import (compare_growth_generalization, evaluate_growth_seed_sweep,
                               compare_physics_negative_control)
from .transfer_experiments import evaluate_crop_and_generator_transfer
from .simulator import CROP_PARAMETERS


def _add_simulation_args(command):
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--fields", type=int, default=3)
    command.add_argument("--pixels", type=int, default=8)
    command.add_argument("--days", type=int, default=120)
    command.add_argument("--stress", choices=("none", "water", "heat", "nutrient"), default="none")
    command.add_argument("--crop-types", nargs="+", choices=tuple(CROP_PARAMETERS),
                         default=["maize", "wheat", "sugarcane"])
    command.add_argument("--manifest", default=None, help="optional JSON run-manifest output path")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic PIML remote-sensing lab")
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="generate data and validate simulator contracts")
    baseline = sub.add_parser("ndvi-baseline", help="evaluate interpolation baselines on missing NDVI dates")
    ndvi_gaps = sub.add_parser("ndvi-gap-benchmark", help="evaluate NDVI reconstruction over contiguous gaps and edge positions")
    ndvi_gaps.add_argument("--gap-lengths", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    transfer_growth = sub.add_parser("transfer-growth", help="probe cross-crop and independent-generator transfer")
    transfer_growth.add_argument("--source-crop", choices=tuple(CROP_PARAMETERS), default="maize")
    transfer_growth.add_argument("--target-crop", choices=tuple(CROP_PARAMETERS), default="wheat")
    transfer_growth.add_argument("--validation-seed", type=int, default=202)
    transfer_growth.add_argument("--epochs", type=int, default=50)
    train_growth = sub.add_parser("train-growth", help="train matched NN and physics-regularized models")
    train_growth.add_argument("--validation-seed", type=int, default=202)
    train_growth.add_argument("--epochs", type=int, default=100)
    train_sweep = sub.add_parser("train-growth-sweep", help="evaluate NN/PIML across paired train/validation seeds")
    train_sweep.add_argument("--train-seeds", type=int, nargs="+", default=[71, 72])
    train_sweep.add_argument("--validation-seeds", type=int, nargs="+", default=[171, 172])
    train_sweep.add_argument("--epochs", type=int, default=25)
    physics_control = sub.add_parser(
        "physics-negative-control",
        help="compare data-only, correctly signed and deliberately misspecified physics",
    )
    physics_control.add_argument("--validation-seed", type=int, default=202)
    physics_control.add_argument("--epochs", type=int, default=25)
    physics_control.add_argument("--physics-weight", type=float, default=1.0)
    anomaly = sub.add_parser("phenology-anomaly", help="run the phenology-stage-aware peer anomaly baseline")
    anomaly.add_argument("--threshold", type=float, default=3.0)
    rue = sub.add_parser("rue-baseline", help="evaluate an analytical RUE biomass baseline")
    rue_cal = sub.add_parser("rue-calibrate", help="calibrate RUE on training seeds and evaluate frozen holdout seeds")
    rue_cal.add_argument("--quick", action="store_true", help="use a compact smoke-test parameter grid")
    rue_sens = sub.add_parser("rue-sensitivity", help="run a local one-at-a-time RUE parameter sensitivity audit")
    rue_sens.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    rue_ident = sub.add_parser("rue-identifiability", help="profile pairwise RUE calibration objectives")
    rue_ident.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    rue_ident.add_argument("--quick", action="store_true", help="use compact pairwise grids")
    rue_twin = sub.add_parser("rue-cross-generator", help="calibrate on primary simulator and test on independent twin")
    rue_recovery = sub.add_parser(
        "rue-recovery",
        help="compare oracle latent-factor RUE recovery with the observation-proxy pathway",
    )
    rue_recovery.add_argument("--generator", choices=("primary", "twin"), default="primary")
    fapar_cal = sub.add_parser(
        "fapar-calibrate",
        help="fit a synthetic-supervised monotone NDVI-to-fAPAR proxy and test domain transfer",
    )
    fapar_cal.add_argument("--validation-seed", type=int, default=822)
    fapar_cal.add_argument("--twin-seed", type=int, default=823)
    fapar_cal.add_argument("--bins", type=int, default=32)
    fapar_sweep = sub.add_parser(
        "fapar-calibrate-sweep",
        help="compare fixed NDVI and isotonic NDVI/SAVI/MSAVI2 fAPAR proxies across paired seeds",
    )
    fapar_sweep.add_argument("--train-seeds", type=int, nargs="+", default=[821, 822, 823])
    fapar_sweep.add_argument("--validation-seeds", type=int, nargs="+", default=[921, 922, 923])
    fapar_sweep.add_argument("--twin-seeds", type=int, nargs="+", default=[1021, 1022, 1023])
    fapar_sweep.add_argument("--bins", type=int, default=16)
    for command in (smoke, baseline, ndvi_gaps, anomaly, train_growth, train_sweep,
                    physics_control, transfer_growth, rue, rue_cal, rue_sens, rue_ident, rue_twin, rue_recovery, fapar_cal, fapar_sweep):
        _add_simulation_args(command)
    for command in (rue_cal, rue_twin):
        command.add_argument("--calibration-seeds", type=int, nargs="+", default=[101, 102])
        command.add_argument("--validation-seeds", type=int, nargs="+", default=[201, 202])
    args = parser.parse_args()
    config = SimulationConfig(
        n_fields=args.fields, pixels_per_field=args.pixels, days=args.days,
        seed=args.seed, stress_type=args.stress, crop_types=tuple(args.crop_types),
    )

    if args.command == "fapar-calibrate-sweep":
        result = evaluate_fapar_calibration_seed_sweep(
            config, args.train_seeds, args.validation_seeds, args.twin_seeds,
            bins=args.bins,
        )
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "fapar-calibrate":
        training = generate_dataset(config)
        primary_validation = generate_dataset(replace(config, seed=args.validation_seed))
        twin_validation = generate_independent_twin(replace(config, seed=args.twin_seed))
        result = evaluate_fapar_proxy_calibration(
            training,
            {"primary_holdout": primary_validation, "twin_holdout": twin_validation},
            bins=args.bins,
        )
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "rue-recovery":
        bundle = (generate_dataset(config) if args.generator == "primary"
                  else generate_independent_twin(config))
        result = evaluate_rue_parameter_recovery(bundle)
        result["generator"] = args.generator
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "transfer-growth":
        result = evaluate_crop_and_generator_transfer(
            config, source_crop=args.source_crop, target_crop=args.target_crop,
            validation_seed=args.validation_seed, epochs=args.epochs)
        for condition in (result["same_crop_twin"], result["cross_crop_twin"]):
            for model in condition["models"].values():
                model.pop("training_history", None)
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "train-growth-sweep":
        result = evaluate_growth_seed_sweep(
            config, args.train_seeds, args.validation_seeds, epochs=args.epochs)
        for fold in result["folds"]:
            for condition in ("in_domain", "cross_generator"):
                for model in fold[condition]["models"].values():
                    model.pop("training_history", None)
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "physics-negative-control":
        training = generate_dataset(config)
        validation = generate_independent_twin(replace(config, seed=args.validation_seed))
        result = compare_physics_negative_control(
            training, validation, epochs=args.epochs,
            physics_weight=args.physics_weight, seed=args.seed)
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "train-growth":
        training = generate_dataset(config)
        same_generator_validation = generate_dataset(replace(config, seed=args.validation_seed))
        twin_validation = generate_independent_twin(replace(config, seed=args.validation_seed + 1))
        result = compare_growth_generalization(
            training, same_generator_validation, twin_validation, epochs=args.epochs)
        for condition in (result["in_domain"], result["cross_generator"]):
            for model in condition["models"].values():
                model.pop("training_history", None)
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "phenology-anomaly":
        bundle = generate_dataset(config)
        result = detect_phenology_anomalies(bundle.training_view(), threshold=args.threshold)
        summary = {
            "application": "05_phenology_aware_anomaly_detection",
            "anomaly_pixel_days": int(result["anomaly_mask"].sum()),
            "phase_pixel_days": {name: int((result["phase"] == code).sum())
                                for name, code in result["phase_codes"].items()},
            "max_score": float(result["score"].max()),
            "claim_boundary": result["claim_boundary"],
            "limitations": result["limitations"],
        }
        print(json.dumps(summary, sort_keys=True))
        return

    if args.command == "ndvi-gap-benchmark":
        bundle = generate_dataset(config)
        result = evaluate_ndvi_gap_strata(bundle, args.gap_lengths)
        print(json.dumps(result, sort_keys=True))
        return

    if args.command == "rue-sensitivity":
        result = analyze_rue_parameter_sensitivity(config, args.seeds)
        print(json.dumps(result, sort_keys=True))
        return
    if args.command == "rue-identifiability":
        quick_grids = {
            "rue_g_mj": (2.0, 2.5, 3.0),
            "initial_biomass_g_m2": (20.0, 30.0, 40.0),
            "initial_soil_water_fraction": (.24, .29, .34),
            "ndvi_min": (.08, .10, .12),
            "temperature_width_c": (9.0, 11.0, 13.0),
        } if args.quick else None
        result = analyze_rue_parameter_identifiability(
            config, args.seeds, parameter_grids=quick_grids)
        print(json.dumps(result, sort_keys=True))
        return
    if args.command == "rue-calibrate":
        quick_grid = {
            "rue_g_mj": (1.8, 2.4, 3.0),
            "initial_biomass_g_m2": (20.0, 30.0, 40.0),
            "ndvi_min": (0.10,),
            "ndvi_max": (0.80,),
            "temperature_width_c": (8.0, 11.0),
            "initial_soil_water_fraction": (0.22, 0.29),
        } if args.quick else None
        result = calibrate_rue_baseline(
            config, args.calibration_seeds, args.validation_seeds,
            parameter_grid=quick_grid)
        print(json.dumps(result, sort_keys=True))
        return
    if args.command == "rue-cross-generator":
        result = evaluate_rue_cross_generator(config, args.calibration_seeds, args.validation_seeds,
            parameter_grid={"rue_g_mj": (1.8, 2.4), "ndvi_min": (.1,), "ndvi_max": (.8,)})
        print(json.dumps(result, sort_keys=True))
        return

    bundle = generate_dataset(config)
    manifest_path = None
    if args.manifest:
        write_manifest(args.manifest, build_manifest(bundle.config, bundle.training_view()))
        manifest_path = args.manifest
    if args.command == "smoke":
        obs, truth = bundle.training_view(), bundle.evaluation_truth()
        assert obs.reflectance.shape == (args.fields, args.pixels, args.days, 3)
        assert truth.biomass_g_m2.shape == (args.fields, args.pixels, args.days)
        assert np.isfinite(obs.reflectance).all() and np.isfinite(truth.biomass_g_m2).all()
        result = {
            "status": "OK",
            "claim_boundary": "synthetic software validation only",
            "seed": args.seed,
            "manifest_path": manifest_path,
            "shape": list(obs.reflectance.shape),
            "acquisition_fraction": float(obs.observation_mask.mean()),
            "cloud_fraction": float(truth.cloud_mask.mean()),
            "missing_fraction": float(truth.missing_mask.mean()),
            "stress_exposure_pixels_days": int(truth.stress_mask.sum()),
            "stress_effective_pixels_days": int(truth.stress_effective_mask.sum()),
            "biomass_range_g_m2": [float(truth.biomass_g_m2.min()), float(truth.biomass_g_m2.max())],
        }
    elif args.command == "ndvi-baseline":
        result = evaluate_ndvi_reconstruction(bundle)
        result["manifest_path"] = manifest_path
    else:
        result = evaluate_rue_baseline(bundle)
        result["manifest_path"] = manifest_path
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
