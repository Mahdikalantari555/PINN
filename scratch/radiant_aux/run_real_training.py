#!/usr/bin/env python3
"""Real-data RADIANT training, fail-closed: every gate must hold before the first step.

Gates, each recorded in the gate report: the split proposal is explicitly
authorized and locked by the owner; its geometry hash equals the farms file;
the Stage-1 weather and ET0 checks are PASS for the archive on disk; the five
R0 decoders are gate-passed, frozen and hash-consistent; an independent
RADIANT-scoped auditor verdict containing READY TO TRAIN is supplied; the git
tree is clean. Only the train and validation partitions are read.

--dry-run builds the TRAIN partition alone and writes an inventory: no model,
no training step, no validation, calibration or test farm is read, and the
lock is not required.

Long run (owner, geo env, clean committed tree; progress in progress.jsonl,
continue with --resume):

  PYTHONPATH=scratch/experimental_wcfm:. python -X utf8 scratch/radiant_aux/run_real_training.py \\
    --proposal <locked proposal.json> --auditor-verdict <verdict.md> \\
    --out-dir scratch/results/radiant_real_train/run_v1 --epochs 60
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

AUX = Path(__file__).resolve().parent
sys.path.insert(0, str(AUX))
sys.path.insert(0, str(AUX.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from local_tools.common import sha256_file  # noqa: E402
from radiant.config import RadiantConfig  # noqa: E402
from radiant.model import RADIANTModel  # noqa: E402
from radiant.observations import load_optical_decoder_bank  # noqa: E402
from radiant.real_data import (TRAINING_PARTITIONS, build_partition_source, locked_split_from_proposal,  # noqa: E402
                               load_scene_archive, partition_farms, scene_grid)
from radiant.tokens import HLS_BANDS, discover_scenes  # noqa: E402
from radiant.training import _git_provenance, _decoder_state_sha256, train_radiant  # noqa: E402
from run_optical_gates import SENSORS  # noqa: E402
from real_inputs import (decoder_bank, farm_masks, load_proposal, load_weather,  # noqa: E402
                         weather_verification_problems)

# Owner-local inputs (archive directory, farms GeoJSON) are required arguments:
# nothing private is reachable through a default hidden in the code.
ANGLES = Path("scratch/radiant_aux/angles")
WEATHER_DIR = Path("scratch/results/radiant_real_train/weather_stage1_u2_ms_v1")
DECODER_DIR = Path("scratch/results/radiant_r0_optical/v3")
SRF_DIR = Path("scratch/radiant_aux/srf")
VERIFICATION = Path("scratch/results/radiant_real_train/stage1_weather_verification.json")
ET0_REPORT = Path("scratch/results/radiant_real_train/et0_crosscheck.json")
READY = "READY TO TRAIN"


def verdict_is_ready(text):
    """The reviewer's verdict line must say READY TO TRAIN; NOT READY is not a pass."""
    lines = [re.sub(r"[*_`]", "", line).strip() for line in text.splitlines()]
    verdicts = [line for line in lines if re.match(r"-?\s*(verdict|rag)\s*[:：]", line, re.I)]
    return bool(verdicts) and all("READY TO TRAIN" in line.upper() and "NOT" not in line.upper()
                                  for line in verdicts)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--proposal", type=Path, required=True, help="split proposal JSON")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True, help="HLS scene archive directory")
    p.add_argument("--angles", type=Path, default=ANGLES)
    p.add_argument("--farms", type=Path, required=True, help="farm polygons GeoJSON (OGC_FID + geometry)")
    p.add_argument("--farms-crs", default="EPSG:4979", help="CRS of the farms file (lon/lat)")
    p.add_argument("--weather-dir", type=Path, default=WEATHER_DIR)
    p.add_argument("--weather-verification", type=Path, default=VERIFICATION)
    p.add_argument("--et0-report", type=Path, default=ET0_REPORT)
    p.add_argument("--decoder-dir", type=Path, default=DECODER_DIR)
    p.add_argument("--srf-dir", type=Path, default=SRF_DIR)
    p.add_argument("--auditor-verdict", type=Path, help="independent RADIANT-scoped verdict containing READY TO TRAIN")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="build the train partition and write an inventory; train nothing")
    return p.parse_args(argv)


def checkpoint_paths(decoder_dir):
    return {sensor: Path(decoder_dir) / f"r0_optical_{sensor.lower()}.pt" for sensor in sorted(SENSORS)}


def reload_smoke(paths, checkpoint, chunk, config):
    """Load the saved weights into a fresh model and run one inference pass."""
    started = time.perf_counter()
    model = RADIANTModel(len(HLS_BANDS), int(np.asarray(chunk.qa).shape[-1]), config=config,
                         optical_decoder=load_optical_decoder_bank(paths))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        output = model(chunk)
    prediction = output.optical_prediction
    visible = torch.as_tensor(chunk.token_mask, dtype=torch.bool).unsqueeze(-1).expand_as(prediction)
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
            "epoch": int(saved["epoch"]), "strict_state_dict_load": True,
            "n_pixels": int(prediction.shape[0]), "inference_seconds": time.perf_counter() - started,
            "states_finite": bool(torch.isfinite(output.states).all()),
            "prediction_finite_on_visible_tokens": bool(torch.isfinite(prediction[visible]).all()),
            "prediction_range_on_visible_tokens": [float(prediction[visible].min()), float(prediction[visible].max())],
            "decoder_state_sha256": _decoder_state_sha256(model.optical_decoder)}


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    proposal, proposal_sha = load_proposal(args.proposal)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    years = {name: partition_farms(proposal, name)[1] for name in TRAINING_PARTITIONS}

    if args.dry_run:
        scenes = load_scene_archive(args.archive, args.angles, years=years["train"])
        farm_ids = partition_farms(proposal, "train")[0]
        masks = farm_masks(args.farms, discover_scenes(args.archive)[0], farm_ids, args.farms_crs)
        weather, provenance, _ = load_weather(args.weather_dir, farm_ids)
        source = build_partition_source("train", proposal, scenes=scenes, farm_masks=masks,
                                        weather_by_farm=weather, weather_provenance_by_farm=provenance)
        inventory = source.inventory()
        inventory.update({"mode": "dry-run: train partition only; no model, no training step",
                          "proposal": str(args.proposal), "proposal_sha256": proposal_sha,
                          "farms_file_sha256": sha256_file(args.farms),
                          "farms_file_matches_proposal_geometry": sha256_file(args.farms) == proposal.get("geometry_sha256"),
                          "locked": bool(proposal.get("locked")), "owner_authorized": bool(proposal.get("owner_authorized"))})
        (out / "dry_run_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in inventory.items() if k != "farms"}, indent=1))
        print(f"[radiant] dry run: partition=train farms={len(farm_ids)} pixels={inventory['pixels']} "
              f"valid_tokens={inventory['valid_tokens']} -> {out / 'dry_run_inventory.json'}")
        return 0

    gates, blockers = [], []

    def gate(name, problems, detail=""):
        gates.append({"gate": name, "status": "blocked" if problems else "passed", "detail": detail})
        blockers.extend(problems)

    try:
        split = locked_split_from_proposal(proposal)
        gate("locked_split", [], {"split_sha256": split.sha256(), "embargo_m": proposal.get("embargo_m"),
                                  "embargo_check": proposal.get("embargo_check"),
                                  "farms": {name: len(partition_farms(proposal, name)[0])
                                            for name in ("calibration", "train", "validation", "test")}})
    except (PermissionError, RuntimeError, KeyError, ValueError) as exc:
        gate("locked_split", [f"split is not usable for real training: {exc}"])
    farms_digest = sha256_file(args.farms) if args.farms.exists() else None
    gate("geometry_matches_proposal",
         [] if farms_digest == proposal.get("geometry_sha256") else
         [f"farms file SHA-256 {farms_digest} differs from the proposal geometry {proposal.get('geometry_sha256')}"],
         str(args.farms))
    try:
        weather_problems = weather_verification_problems(
            json.loads(args.weather_verification.read_text(encoding="utf-8")),
            json.loads(args.et0_report.read_text(encoding="utf-8")), args.weather_dir)
    except (OSError, ValueError) as exc:
        weather_problems = [f"weather or ET0 report unreadable: {exc}"]
    gate("weather_u2_and_et0_verified", weather_problems, str(args.weather_dir))
    try:
        bank, bank_provenance = decoder_bank(args.decoder_dir, args.srf_dir)
        trainable = [name for name, p in bank.named_parameters() if p.requires_grad]
        gate("r0_decoders", [f"decoder parameters are trainable: {trainable[:5]}"] if trainable else [],
             {"sensors": sorted(bank.keys()), "decoders_frozen": not trainable})
    except (SystemExit, RuntimeError, ValueError) as exc:
        bank, bank_provenance, gate_error = None, {}, str(exc)
        gate("r0_decoders", [f"R0 decoder bank unusable: {gate_error}"])
    verdict = args.auditor_verdict.read_text(encoding="utf-8") if args.auditor_verdict and args.auditor_verdict.exists() else None
    gate("independent_auditor_ready_to_train",
         [] if verdict is not None and verdict_is_ready(verdict) else
         [f"no independent auditor verdict whose verdict line says {READY!r} (pass --auditor-verdict)"])
    provenance = _git_provenance()
    gate("clean_git_tree", [] if not provenance["working_tree_dirty"] and provenance["git_sha"] != "unknown"
         else ["git tree is dirty or unidentified; commit the code first"], provenance["git_sha"])

    if blockers:
        payload = {"status": "BLOCKED", "training_performed": False, "metrics_written": False,
                   "blockers": blockers, "gates": gates, "git_sha": provenance["git_sha"],
                   "claim_boundary": "no training performed; no checkpoint; no metric"}
        (out / "radiant_train_status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 2

    scenes = {name: load_scene_archive(args.archive, args.angles, years=years[name]) for name in TRAINING_PARTITIONS}
    farm_ids = sorted({fid for name in TRAINING_PARTITIONS for fid in partition_farms(proposal, name)[0]})
    masks = farm_masks(args.farms, discover_scenes(args.archive)[0], farm_ids, args.farms_crs)
    weather, weather_provenance, weather_hashes = load_weather(args.weather_dir, farm_ids)
    sources = {name: build_partition_source(name, proposal, scenes=scenes[name], farm_masks=masks,
                                            weather_by_farm=weather, weather_provenance_by_farm=weather_provenance)
               for name in TRAINING_PARTITIONS}
    inventory = {name: sources[name].inventory() for name in TRAINING_PARTITIONS}
    config = RadiantConfig(seed=args.seed)
    model = RADIANTModel(len(HLS_BANDS), int(np.asarray(next(iter(sources["train"])).qa).shape[-1]),
                         config=config, optical_decoder=bank)
    scene_dirs = sorted(path for path in discover_scenes(args.archive)
                        if int(path.name[:4]) in set(years["train"]) | set(years["validation"]))
    scene_digest = hashlib.sha256()
    for path in scene_dirs:
        scene_digest.update(path.name.encode() + (path / "MTL.json").read_bytes())
    data_hashes = {"proposal_sha256": proposal_sha, "farms_geojson_sha256": farms_digest,
                   "archive_scenes": len(scene_dirs), "archive_scene_mtl_sha256": scene_digest.hexdigest(),
                   **{f"weather_manifest_sha256_{k}": v for k, v in weather_hashes.items()},
                   **{f"r0_checkpoint_sha256_{k}": v for k, v in bank_provenance["checkpoint_sha256"].items()},
                   **{f"r0_report_sha256_{k}": v for k, v in bank_provenance["report_sha256"].items()},
                   **{f"srf_sha256_{k}": v for k, v in bank_provenance["srf_sha256"].items()},
                   "auditor_verdict_sha256": sha256_file(args.auditor_verdict)}
    print(f"[radiant] training: {len(inventory['train']['farms'])} train farms "
          f"({inventory['train']['pixels']} pixels, {inventory['train']['valid_tokens']} valid tokens), "
          f"{len(inventory['validation']['farms'])} validation farms ({inventory['validation']['pixels']} pixels), "
          f"epochs={args.epochs} seed={args.seed} device=cpu -> {out}", flush=True)
    result = train_radiant(model, sources["train"], sources["validation"], out, config=config, epochs=args.epochs,
                           patience=args.patience, lr=args.lr, seed=args.seed, data_hashes=data_hashes,
                           run_kind="real",
                           split_manifest={"path": str(args.proposal), "sha256": proposal_sha,
                                           "split_sha256": split.sha256()},
                           owner_authorized=True, resume=args.resume,
                           input_paths={
                               "proposal": str(args.proposal.resolve()),
                               "archive": str(args.archive.resolve()),
                               "angles": str(args.angles.resolve()),
                               "farms": str(args.farms.resolve()),
                               "weather_dir": str(args.weather_dir.resolve()),
                               "weather_verification": str(args.weather_verification.resolve()),
                               "et0_report": str(args.et0_report.resolve()),
                               "decoder_dir": str(args.decoder_dir.resolve()),
                               "srf_dir": str(args.srf_dir.resolve()),
                               "auditor_verdict": str(args.auditor_verdict.resolve()),
                           })
    smoke = reload_smoke(checkpoint_paths(args.decoder_dir), out / "checkpoints" / "best.pt",
                         next(iter(sources["validation"])), config)
    (out / "reload_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n", encoding="utf-8")
    if not (smoke["strict_state_dict_load"] and smoke["states_finite"] and smoke["prediction_finite_on_visible_tokens"]):
        print("[radiant] reload smoke FAILED: " + json.dumps(smoke))
        return 4
    manifest = result["manifest"]
    print(f"[radiant] done: epochs={manifest['epochs_completed']} best_validation_total={manifest['best_validation_total']:.4f} "
          f"wall={manifest['wall_seconds']:.0f}s checkpoint={out / 'checkpoints' / 'best.pt'} "
          f"progress={out / 'progress.jsonl'} manifest={out / 'run_manifest.json'} "
          f"claim={manifest['claim_boundary']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
