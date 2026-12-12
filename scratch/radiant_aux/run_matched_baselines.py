#!/usr/bin/env python3
"""Matched baselines (calendar, persistence) and optionally the model on one held-out partition.

Same locked split, same per-farm chunks, same hidden tokens and the same metric
function for every method (``radiant.matched_eval``). The calendar baseline
reads the training partition only; persistence reads the context only.

The proposal must be owner-authorized and locked. A scored checkpoint must
come from a real-data run whose run manifest records the same proposal, so a
model fitted under another split is not scored on this one. The test partition
can be scored once per output directory: a claim file is written before any
scoring and a later invocation on the same partition is refused.

  PYTHONPATH=scratch/experimental_wcfm:. python -X utf8 scratch/radiant_aux/run_matched_baselines.py \\
    --proposal <locked proposal.json> --partition validation --out-dir <dir> \\
    [--checkpoint <run_dir>/checkpoints/best.pt]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

AUX = Path(__file__).resolve().parent
sys.path.insert(0, str(AUX))
sys.path.insert(0, str(AUX.parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from local_tools.common import sha256_file  # noqa: E402
from radiant.config import RadiantConfig  # noqa: E402
from radiant.matched_eval import (hidden_token_table, hidden_token_view, matched_metrics,  # noqa: E402
                                  token_dates, training_calendar)
from radiant.model import RADIANTModel  # noqa: E402
from radiant.real_data import build_partition_source, load_scene_archive, locked_split_from_proposal, partition_farms  # noqa: E402
from radiant.tokens import HLS_BANDS, discover_scenes  # noqa: E402
from radiant.training import _git_provenance  # noqa: E402
from run_real_training import ANGLES, DECODER_DIR, SRF_DIR, WEATHER_DIR  # noqa: E402
from real_inputs import decoder_bank, farm_masks, load_proposal, load_weather  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--proposal", type=Path, required=True)
    p.add_argument("--partition", required=True, choices=("validation", "test"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="trained best.pt; omit to score the baselines alone")
    p.add_argument("--archive", type=Path, required=True, help="HLS scene archive directory")
    p.add_argument("--angles", type=Path, default=ANGLES)
    p.add_argument("--farms", type=Path, required=True, help="farm polygons GeoJSON (OGC_FID + geometry)")
    p.add_argument("--farms-crs", default="EPSG:4979")
    p.add_argument("--weather-dir", type=Path, default=WEATHER_DIR)
    p.add_argument("--decoder-dir", type=Path, default=DECODER_DIR)
    p.add_argument("--srf-dir", type=Path, default=SRF_DIR)
    p.add_argument("--mask-seed", type=int, default=20261212, help="fixes which tokens are hidden")
    p.add_argument("--n-boot", type=int, default=2000)
    return p.parse_args(argv)


def checkpoint_binding_problems(checkpoint, proposal_sha):
    """A scored checkpoint must come from a real run on the same locked proposal.

    The checkpoint itself carries weights only; the run manifest written next
    to its run directory is what names the split it was fitted under.
    """
    manifest_path = Path(checkpoint).parent.parent / "run_manifest.json"
    if not manifest_path.exists():
        return [f"no run manifest beside the checkpoint ({manifest_path}); the split it was fitted under is unknown"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"run manifest unreadable: {exc}"]
    if not isinstance(manifest, dict):
        return [f"run manifest {manifest_path} is not an object"]
    recorded = (manifest.get("split_manifest") or {}).get("sha256")
    problems = []
    if manifest.get("run_kind") != "real":
        problems.append(f"checkpoint comes from a {manifest.get('run_kind')!r} run, not a real-data run")
    if recorded != proposal_sha:
        problems.append("checkpoint was fitted under another split proposal (recorded sha256 "
                        f"{recorded!r}, locked proposal {proposal_sha!r})")
    return problems


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proposal, proposal_sha = load_proposal(args.proposal)
    provenance = _git_provenance()

    def blocked(reasons):
        payload = {"status": "BLOCKED", "partition": args.partition, "metrics_written": False,
                   "reasons": reasons, "git_sha": provenance["git_sha"],
                   "claim_boundary": "no real-data metric computed"}
        (out / f"{args.partition}_matched_status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 2

    reasons = []
    try:
        split = locked_split_from_proposal(proposal)
    except (PermissionError, RuntimeError, KeyError, ValueError) as exc:
        reasons.append(f"split not usable: {exc}")
    if not args.farms.exists() or sha256_file(args.farms) != proposal.get("geometry_sha256"):
        reasons.append("farms file is missing or differs from the proposal geometry hash")
    if provenance["working_tree_dirty"] or provenance["git_sha"] == "unknown":
        reasons.append("git tree is dirty or unidentified; commit the code first")
    if args.checkpoint:  # before the test claim is written, so a refusal does not use it up
        reasons.extend(checkpoint_binding_problems(args.checkpoint, proposal_sha))
    if reasons:
        return blocked(reasons)

    if args.partition == "test":
        claim = out / "test_evaluation_claim.json"
        if claim.exists():
            print(f"[matched] refused: {claim} exists; the test partition is scored exactly once")
            return 2
        claim.write_text(json.dumps({"claimed_utc": datetime.now(timezone.utc).isoformat(),
                                     "proposal_sha256": proposal_sha, "git_sha": provenance["git_sha"],
                                     "note": "written before any scoring; a later test run on this directory is refused"},
                                    indent=2) + "\n", encoding="utf-8")

    years = {name: partition_farms(proposal, name)[1] for name in ("train", args.partition)}
    scenes = {name: load_scene_archive(args.archive, args.angles, years=years[name]) for name in years}
    farm_ids = sorted({fid for name in years for fid in partition_farms(proposal, name)[0]})
    masks = farm_masks(args.farms, discover_scenes(args.archive)[0], farm_ids, args.farms_crs)
    weather, weather_provenance, weather_hashes = load_weather(args.weather_dir, farm_ids)
    sources = {name: build_partition_source(name, proposal, scenes=scenes[name], farm_masks=masks,
                                            weather_by_farm=weather, weather_provenance_by_farm=weather_provenance)
               for name in years}
    train_chunks, target_chunks = list(sources["train"]), list(sources[args.partition])
    target_dates = np.unique(np.concatenate([token_dates(c)[np.asarray(c.token_mask, bool)] for c in target_chunks]))
    calendar = training_calendar(train_chunks, target_dates)

    model, checkpoint_sha = None, None
    if args.checkpoint:
        bank, _ = decoder_bank(args.decoder_dir, args.srf_dir)
        model = RADIANTModel(len(HLS_BANDS), int(np.asarray(target_chunks[0].qa).shape[-1]),
                             config=RadiantConfig(), optical_decoder=bank)
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval()
        checkpoint_sha = sha256_file(args.checkpoint)

    tables = []
    for chunk in target_chunks:
        context, hidden = hidden_token_view(chunk, seed=args.mask_seed)
        prediction = None
        if model is not None:
            with torch.no_grad():
                prediction = model(context).optical_prediction.numpy()
        tables.append(hidden_token_table(chunk, context, hidden, prediction, target_dates, calendar))
    metrics = matched_metrics(tables, band_names=list(HLS_BANDS), n_boot=args.n_boot, seed=args.mask_seed)
    report = {"schema_version": "radiant-matched-eval-v1", "status": "SCORED", "partition": args.partition,
              "split_sha256": split.sha256(), "proposal": str(args.proposal), "proposal_sha256": proposal_sha,
              "checkpoint_sha256": checkpoint_sha, "git_sha": provenance["git_sha"],
              "weather_manifest_sha256": weather_hashes,
              "inventory": {name: sources[name].inventory() for name in years},
              "calendar": {"n_training_dates": int(len(calendar))}, "metrics": metrics}
    target = out / f"{args.partition}_matched_metrics.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    common = metrics["all_common_tokens"]
    print(f"[matched] partition={args.partition} hidden_tokens={metrics['n_hidden_tokens']} "
          f"common_tokens={metrics['n_common_tokens']} farms={common['n_farms']} -> {target}")
    for name, row in common["methods"].items():
        print(f"[matched] {name:12} MAE={row['pooled']['MAE']:.4f} RMSE={row['pooled']['RMSE']:.4f}")
    for name, row in common.get("paired_farm_bootstrap_MAE", {}).items():
        low, high = row["CI95"]
        print(f"[matched] MAE({name}) - MAE(model) = {row['delta_MAE_baseline_minus_model']:+.4f} "
              f"farm-bootstrap CI95 [{low:+.4f}, {high:+.4f}] ({row['n_groups']} farms)")
    print(f"[matched] claim: {metrics['claim']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
