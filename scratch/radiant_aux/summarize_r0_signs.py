#!/usr/bin/env python3
"""Aggregate the persisted H1 sign-gate metrics from per-sensor R0 reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_BANDS = {
    "L8_OLI": ["blue", "green", "red", "nir08", "swir16", "swir22"],
    "L9_OLI": ["blue", "green", "red", "nir08", "swir16", "swir22"],
    "S2A_MSI": ["blue", "green", "red", "nir08a", "swir16", "swir22"],
    "S2B_MSI": ["blue", "green", "red", "nir08a", "swir16", "swir22"],
    "S2C_MSI": ["blue", "green", "red", "nir08a", "swir16", "swir22"],
}


def _finite_or_none(value):
    number = float(value)
    return number if math.isfinite(number) else None


REQUIRED_GRADIENT_FIELDS = (
    "gradient_correlation", "gradient_relative_mae", "sign_agreement",
    "finite_entries", "sign_eligible_entries", "sign_excluded_entries",
    "sign_excluded_fraction", "sign_reference_magnitude_threshold", "passed",
)


def summarize_report(path: Path) -> dict:
    """Recompute every gate criterion from persisted numbers; never trust a flag.

    Auditor H3 (2026-12-12): the producer's ``passed`` boolean and ``status``
    string are evidence, not authority. A report whose numbers fail but whose
    flags say "passed" must be rejected here, otherwise the summary can
    certify a failed R0 gate.
    """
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
    excluded_fraction = _finite_or_none(gradient["sign_excluded_fraction"])
    if excluded_fraction is None or not math.isclose(
        excluded_fraction, excluded / finite, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(f"{path}: sign_excluded_fraction disagrees with counted entries")
    for flag in ("passed",):
        if not isinstance(gradient[flag], bool):
            raise ValueError(f"{path}: gradient_gate.{flag} must be a real bool, not {gradient[flag]!r}")

    repro = report.get("reproducibility", {})
    sensor = repro.get("sensor")
    if sensor not in EXPECTED_BANDS:
        raise ValueError(f"{path}: unknown reproducibility.sensor {sensor!r}")
    if report.get("band_names") != EXPECTED_BANDS[sensor]:
        raise ValueError(f"{path}: sensor shared-band order does not match canonical HLS order")

    corr = _finite_or_none(gradient["gradient_correlation"])
    rel_mae = _finite_or_none(gradient["gradient_relative_mae"])
    sign = _finite_or_none(gradient["sign_agreement"])
    gradient_pass = (corr is not None and rel_mae is not None and sign is not None
                     and corr >= 0.95 and rel_mae <= 0.20 and sign >= 0.95)
    if bool(gradient["passed"]) != gradient_pass:
        raise ValueError(f"{path}: gradient passed flag disagrees with recomputed criteria")

    rmse = report.get("rmse_gate")
    if not isinstance(rmse, dict):
        raise ValueError(f"{path}: missing rmse_gate report")
    bands = [_finite_or_none(v) for v in rmse.get("rmse_by_band", [])]
    if len(bands) != len(EXPECTED_BANDS[sensor]):
        raise ValueError(f"{path}: rmse_by_band must contain one value per sensor band")
    if any(v is None for v in bands):
        raise ValueError(f"{path}: non-finite rmse_by_band value")
    if any(v < 0 for v in bands):
        raise ValueError(f"{path}: rmse_by_band must be non-negative")
    if any(v > 0.01 for v in bands):
        rmse_pass = False
    else:
        rmse_pass = int(rmse.get("oracle_test_samples", 0)) >= 100000
    for flag in ("passed_rmse_gate",):
        if not isinstance(rmse.get(flag), bool):
            raise ValueError(f"{path}: rmse_gate.{flag} must be a real bool")
    if rmse["passed_rmse_gate"] != rmse_pass:
        raise ValueError(f"{path}: rmse passed flag disagrees with recomputed RMSE criteria")
    radiant_pass = rmse_pass and gradient_pass
    if not isinstance(report.get("radiant_gate_passed"), bool):
        raise ValueError(f"{path}: radiant_gate_passed must be a real bool")
    if report["radiant_gate_passed"] != radiant_pass:
        raise ValueError(f"{path}: radiant gate flag disagrees with recomputed criteria")
    expected_status = ("R0_OPTICAL_GATES_PASSED" if radiant_pass
                       else "R0_OPTICAL_GATES_BLOCKED")
    if report.get("status") != expected_status:
        raise ValueError(f"{path}: status disagrees with recomputed criteria")

    srf_hash = repro.get("srf_sha256")
    if not isinstance(srf_hash, str) or len(srf_hash) != 64 or any(
        ch not in "0123456789abcdefABCDEF" for ch in srf_hash
    ):
        raise ValueError(f"{path}: missing or invalid SRF SHA-256")
    return {
        "sensor": str(sensor),
        "status": str(report["status"]),
        "band_names": report.get("band_names", []),
        "srf_sha256": srf_hash,
        "gradient_correlation": corr,
        "gradient_relative_mae": rel_mae,
        "sign_agreement": sign,
        "sign_reference_magnitude_threshold": threshold,
        "finite_entries": finite,
        "sign_eligible_entries": eligible,
        "sign_excluded_entries": excluded,
        "sign_excluded_fraction": excluded_fraction,
        "rmse_gate_passed": rmse_pass,
        "gradient_gate_passed": gradient_pass,
        "radiant_gate_passed": radiant_pass,
        "criteria_recomputed": True,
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
        and row["rmse_gate_passed"] and row["radiant_gate_passed"]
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
