#!/usr/bin/env python3
"""Aggregate the persisted H1 sign-gate metrics from per-sensor R0 reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_GRADIENT_FIELDS = (
    "gradient_correlation", "gradient_relative_mae", "sign_agreement",
    "finite_entries", "sign_eligible_entries", "sign_excluded_entries",
    "sign_excluded_fraction", "sign_reference_magnitude_threshold", "passed",
)


def summarize_report(path: Path) -> dict:
    raw = path.read_bytes()
    report = json.loads(raw)
    gradient = report.get("gradient_gate")
    if not isinstance(gradient, dict):
        raise ValueError(f"{path}: missing gradient_gate report")
    missing = [key for key in REQUIRED_GRADIENT_FIELDS if key not in gradient]
    if missing:
        raise ValueError(f"{path}: missing gradient fields {missing}")
    threshold = float(gradient["sign_reference_magnitude_threshold"])
    if not math.isclose(threshold, 1e-3, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{path}: sign threshold {threshold} differs from approved 1e-3")
    eligible = int(gradient["sign_eligible_entries"])
    excluded = int(gradient["sign_excluded_entries"])
    finite = int(gradient["finite_entries"])
    if eligible < 1 or excluded < 0 or finite != eligible + excluded:
        raise ValueError(f"{path}: inconsistent finite/eligible/excluded entry counts")
    repro = report.get("reproducibility", {})
    sensor = repro.get("sensor")
    if not sensor:
        raise ValueError(f"{path}: missing reproducibility.sensor")
    return {
        "sensor": str(sensor),
        "status": report.get("status", "UNKNOWN"),
        "band_names": report.get("band_names", []),
        "srf_sha256": repro.get("srf_sha256"),
        "gradient_correlation": float(gradient["gradient_correlation"]),
        "gradient_relative_mae": float(gradient["gradient_relative_mae"]),
        "sign_agreement": float(gradient["sign_agreement"]),
        "sign_reference_magnitude_threshold": threshold,
        "finite_entries": finite,
        "sign_eligible_entries": eligible,
        "sign_excluded_entries": excluded,
        "sign_excluded_fraction": float(gradient["sign_excluded_fraction"]),
        "gradient_gate_passed": bool(gradient["passed"]),
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "report_path": str(path),
    }


def build_summary(paths) -> dict:
    rows = [summarize_report(Path(path)) for path in paths]
    sensors = [row["sensor"] for row in rows]
    if len(set(sensors)) != len(sensors):
        raise ValueError("duplicate sensor reports supplied")
    expected = {"L8_OLI", "L9_OLI", "S2A_MSI", "S2B_MSI", "S2C_MSI"}
    all_present = set(sensors) == expected
    all_passed = all_present and all(
        row["status"] == "R0_OPTICAL_GATES_PASSED" and row["gradient_gate_passed"]
        for row in rows
    )
    return {
        "schema_version": "r0-sign-summary-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ALL_FIVE_SENSOR_SIGN_GATES_PASSED" if all_passed else "BLOCKED",
        "expected_sensors": sorted(expected),
        "received_sensors": sorted(sensors),
        "all_five_present": all_present,
        "all_gradient_gates_passed": all_passed,
        "sensors": sorted(rows, key=lambda row: row["sensor"]),
        "claim_boundary": "R0 PROSAIL/SRF emulator gates only; not field validation or training authorization",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    summary = build_summary(args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[r0-sign-summary] {summary['status']} -> {args.out}")
    return 0 if summary["status"] == "ALL_FIVE_SENSOR_SIGN_GATES_PASSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
