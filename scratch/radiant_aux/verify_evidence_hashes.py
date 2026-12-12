#!/usr/bin/env python3
"""Hash and manifest consistency of the local RADIANT evidence on disk.

Checks that every recorded hash still describes the file it was recorded for:
R0 reports against their SRF files and checkpoints, the sign summary against
the reports, the NBAR check against the checkpoints, the weather and ET0
reports against the weather manifests, the Stage-1 tensor against its inputs,
and the split proposals against the farms file. Nothing is recomputed from
data and no threshold is touched: a mismatch means an artifact was replaced
after the report that cites it.

Exit status is 1 when any check fails. The report is meant to be committed next
to the registry dossiers; the artifacts it describes stay owner-local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

AUX = Path(__file__).resolve().parent
sys.path.insert(0, str(AUX.parent / "experimental_wcfm"))
sys.path.insert(0, str(AUX.parent))
sys.path.insert(0, str(AUX))
from local_tools.common import sha256_file  # noqa: E402
from run_optical_gates import SENSORS  # noqa: E402

R0_DIR = Path("scratch/results/radiant_r0_optical/v3")
WEATHER_DIR = Path("scratch/results/radiant_real_train/weather_stage1_u2_ms_v1")
REAL_DIR = Path("scratch/results/radiant_real_train")
SRF_DIR = AUX / "srf"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--farms", type=Path, required=True, help="farm polygons GeoJSON")
    p.add_argument("--proposals", type=Path, nargs="+", required=True)
    p.add_argument("--r0-dir", type=Path, default=R0_DIR)
    p.add_argument("--weather-dir", type=Path, default=WEATHER_DIR)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    checks = []

    def check(name, expected, path):
        path = Path(path)
        actual = sha256_file(path) if path.exists() else None
        checks.append({"check": name, "file": str(path), "recorded": expected, "actual": actual,
                       "ok": actual is not None and actual == expected})

    farms_sha = sha256_file(args.farms)
    proposals = {}
    for path in args.proposals:
        proposal = load(path)
        check(f"proposal {path.name}: geometry_sha256 == farms file", proposal.get("geometry_sha256"), args.farms)
        proposals[path.name] = {"sha256": sha256_file(path), "embargo_m": proposal.get("embargo_m"),
                                "embargo_compliant": proposal.get("embargo_compliant"),
                                "violating_pairs": (proposal.get("embargo_check") or {}).get("violating_pair_count"),
                                "owner_authorized": proposal.get("owner_authorized"), "locked": proposal.get("locked"),
                                "min_interpartition_polygon_distance_m": proposal.get("min_interpartition_polygon_distance_m"),
                                "buffer_farms": proposal.get("buffer_farms")}

    r0 = {}
    for sensor in sorted(SENSORS):
        report_path = args.r0_dir / f"r0_optical_{sensor.lower()}.json"
        checkpoint = args.r0_dir / f"r0_optical_{sensor.lower()}.pt"
        srf = SRF_DIR / SENSORS[sensor]
        if not report_path.exists():
            checks.append({"check": f"{sensor}: R0 report present", "file": str(report_path), "ok": False})
            continue
        report = load(report_path)
        gradient = report["gradient_gate"]
        r0[sensor] = {"status": report["status"], "radiant_gate_passed": report["radiant_gate_passed"],
                      "max_band_rmse": max(report["rmse_gate"]["rmse_by_band"]),
                      "gradient_correlation": gradient["gradient_correlation"],
                      "gradient_relative_mae": gradient["gradient_relative_mae"],
                      "sign_agreement": gradient["sign_agreement"],
                      "sign_eligible_of_finite": [gradient["sign_eligible_entries"], gradient["finite_entries"]],
                      "n_test": report["split_sizes"]["test"], "epochs": report["rmse_gate"]["epochs"],
                      "git_sha": report["reproducibility"]["git_sha"], "report_sha256": sha256_file(report_path),
                      "checkpoint_sha256": sha256_file(checkpoint) if checkpoint.exists() else None,
                      "nested_rmse_gate_flags": {k: report["rmse_gate"].get(k) for k in
                                                 ("gradient_gate_passed", "radiant_gate_passed")}}
        check(f"{sensor}: R0 report srf_sha256 == SRF file", report["reproducibility"]["srf_sha256"], srf)
        checks.append({"check": f"{sensor}: R0 report cites its checkpoint", "file": str(checkpoint),
                       "ok": report["reproducibility"].get("decoder_checkpoint") == str(checkpoint)})
    summary_path = args.r0_dir / "sign_summary.json"
    if summary_path.exists():
        summary = load(summary_path)
        for row in summary["sensors"]:
            check(f"{row['sensor']}: sign summary report_sha256 == R0 report", row["report_sha256"], row["report_path"])
        r0["sign_summary"] = {"status": summary["status"], "generated_utc": summary["generated_utc"],
                              "sha256": sha256_file(summary_path)}
    nbar_path = args.r0_dir / "nbar_submanifold.json"
    nbar = None
    if nbar_path.exists():
        nbar_report = load(nbar_path)
        nbar = {"status": nbar_report["status"], "generated_utc": nbar_report["generated_utc"],
                "eval_seed": nbar_report["disjointness_from_r0_train"]["eval_seed"],
                "overlapping_rows_with_r0_train": nbar_report["disjointness_from_r0_train"]["overlapping_rows"],
                "sha256": sha256_file(nbar_path), "sensors": {}}
        for row in nbar_report["sensors"]:
            check(f"{row['sensor']}: NBAR check checkpoint_sha256 == checkpoint", row["checkpoint_sha256"],
                  row["checkpoint"])
            nbar["sensors"][row["sensor"]] = {
                "submanifold_gate_passed": row["submanifold_gate_passed"],
                "max_band_rmse": max(row["rmse_by_band"]),
                "gradient_correlation": row["gradient_gate"]["gradient_correlation"],
                "gradient_relative_mae": row["gradient_gate"]["gradient_relative_mae"],
                "sign_agreement": row["gradient_gate"]["sign_agreement"],
                "sign_eligible_of_finite": [row["gradient_gate"]["sign_eligible_entries"],
                                           row["gradient_gate"]["finite_entries"]]}

    weather = {}
    for name, path in (("stage1_weather_verification", REAL_DIR / "stage1_weather_verification.json"),
                       ("et0_crosscheck", REAL_DIR / "et0_crosscheck.json")):
        if not path.exists():
            checks.append({"check": f"{name} report present", "file": str(path), "ok": False})
            continue
        report = load(path)
        weather[name] = {"status": report["status"], "sha256": sha256_file(path), "n_fields": report.get("n_fields")}
        if name == "stage1_weather_verification":
            weather[name]["distinct_series_across_fields"] = report.get("distinct_series_across_fields")
            weather[name]["max_u2_all_fields_ms"] = report.get("max_u2_all_fields_ms")
        else:
            weather[name]["acceptance_rule"] = report.get("acceptance_rule")
            first = report["fields"][sorted(report["fields"])[0]]["metrics"][report["primary_variant"]]
            weather[name]["primary_variant"] = report["primary_variant"]
            weather[name]["first_field_primary"] = {k: first[k] for k in ("relative_bias", "daily_correlation",
                                                                         "rmse_fraction_of_mean", "passed")}
        for pass_name, digest in report["batch_manifest_sha256"].items():
            check(f"{name}: {pass_name} manifest unchanged since the check", digest,
                  args.weather_dir / f"{pass_name}_batch_manifest.json")
    tensor_manifest = REAL_DIR / "stage1_tensor" / "tensor_manifest.json"
    if tensor_manifest.exists():
        manifest = load(tensor_manifest)
        check("Stage-1 tensor output_sha256 == tensor.npz", manifest["output_sha256"], manifest["output"])
        check("Stage-1 tensor observations_sha256 == field_timeseries.csv", manifest["observations_sha256"],
              manifest["observations_csv"])
        check("Stage-1 tensor run manifest of the observations", manifest["observations_run_manifest_sha256"],
              manifest["observations_run_manifest"])
    for name, path in (("identifiability", Path("scratch/results/radiant_identifiability.json")),
                       ("decoder_families", Path("scratch/results/radiant_decoder_families.json"))):
        if path.exists():
            report = load(path)
            weather[name] = {"sha256": sha256_file(path), "git_sha": report.get("git_sha")}
            for sensor, digest in (report.get("checkpoint_sha256") or {}).items():
                check(f"decoder families: {sensor} checkpoint unchanged", digest,
                      args.r0_dir / f"r0_optical_{sensor.lower()}.pt")

    failed = [c for c in checks if not c["ok"]]
    payload = {"schema_version": "radiant-evidence-hashes-v1", "status": "PASS" if not failed else "FAIL",
               "generated_utc": datetime.now(timezone.utc).isoformat(), "farms_file_sha256": farms_sha,
               "n_checks": len(checks), "n_failed": len(failed), "failed": failed,
               "proposals": proposals, "r0_optical": r0, "nbar_submanifold": nbar, "weather_and_diagnostics": weather,
               "checks": checks,
               "claim": ("recorded hashes still describe the files on disk; it says nothing about whether the "
                         "artifacts are correct")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[evidence] {payload['status']} checks={len(checks)} failed={len(failed)} -> {args.out}")
    for c in failed:
        print(f"[evidence] FAIL {c['check']} | recorded={str(c.get('recorded'))[:16]} actual={str(c.get('actual'))[:16]}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
