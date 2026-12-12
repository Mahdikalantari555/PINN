"""Tests for persisted H1 sign-analysis aggregation."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "radiant_aux" / "summarize_r0_signs.py"
SPEC = importlib.util.spec_from_file_location("summarize_r0_signs", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _report(path, sensor="L8_OLI", threshold=1e-3, status="R0_OPTICAL_GATES_PASSED"):
    report = {
        "status": status,
        "radiant_gate_passed": True,
        "band_names": ["blue", "green", "red", "nir08", "swir16", "swir22"],
        "reproducibility": {"sensor": sensor, "srf_sha256": "a" * 64},
        "rmse_gate": {
            "rmse_by_band": [0.001] * 6, "oracle_test_samples": 100000,
            "passed_rmse_gate": True,
        },
        "gradient_gate": {
            "gradient_correlation": 0.99, "gradient_relative_mae": 0.1,
            "sign_agreement": 0.97, "finite_entries": 100,
            "sign_eligible_entries": 80, "sign_excluded_entries": 20,
            "sign_excluded_fraction": 0.2,
            "sign_reference_magnitude_threshold": threshold, "passed": True,
        },
    }
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_sign_summary_persists_counts_and_hashes(tmp_path):
    p = _report(tmp_path / "r0.json")
    row = MODULE.summarize_report(p)
    assert row["sign_eligible_entries"] == 80
    assert row["sign_excluded_entries"] == 20
    assert row["sign_reference_magnitude_threshold"] == pytest.approx(1e-3)
    assert len(row["report_sha256"]) == 64


def test_sign_summary_rejects_threshold_drift_and_bad_counts(tmp_path):
    with pytest.raises(ValueError, match="approved 1e-3"):
        MODULE.summarize_report(_report(tmp_path / "bad-threshold.json", threshold=0.0))
    p = _report(tmp_path / "bad-counts.json")
    doc = json.loads(p.read_text())
    doc["gradient_gate"]["finite_entries"] = 99
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="inconsistent"):
        MODULE.summarize_report(p)


def test_five_sensor_summary_fails_closed_when_incomplete(tmp_path):
    paths = [_report(tmp_path / "one.json")]
    summary = MODULE.build_summary(paths)
    assert summary["status"] == "BLOCKED"
    assert not summary["all_five_present"]


def test_summary_rejects_fake_passed_flag_on_failing_numbers(tmp_path):
    """Auditor H3: a producer flag must never certify failing R0 numbers."""
    p = _report(tmp_path / "fake.json")
    doc = json.loads(p.read_text())
    doc["gradient_gate"]["gradient_correlation"] = 0.1
    doc["gradient_gate"]["gradient_relative_mae"] = 0.99
    doc["gradient_gate"]["sign_agreement"] = 0.01
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="disagrees with recomputed criteria"):
        MODULE.summarize_report(p)


def test_summary_rejects_fake_rmse_and_status_flags(tmp_path):
    p = _report(tmp_path / "fake-rmse.json")
    doc = json.loads(p.read_text())
    doc["rmse_gate"]["rmse_by_band"] = [0.5] * 6
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="rmse passed flag"):
        MODULE.summarize_report(p)
    p = _report(tmp_path / "fake-status.json")
    doc = json.loads(p.read_text())
    doc["status"] = "R0_OPTICAL_GATES_BLOCKED"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="status disagrees"):
        MODULE.summarize_report(p)


def test_summary_hardens_malformed_fields(tmp_path):
    """Auditor M6: string flags, negative RMSE, wrong band count, bad fraction."""
    p = _report(tmp_path / "string-flag.json")
    doc = json.loads(p.read_text())
    doc["gradient_gate"]["passed"] = "false"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="must be a real bool"):
        MODULE.summarize_report(p)

    p = _report(tmp_path / "negative-rmse.json")
    doc = json.loads(p.read_text())
    doc["rmse_gate"]["rmse_by_band"] = [-0.1] * 6
    doc["rmse_gate"]["passed_rmse_gate"] = False
    doc["radiant_gate_passed"] = False
    doc["status"] = "R0_OPTICAL_GATES_BLOCKED"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="must be non-negative"):
        MODULE.summarize_report(p)

    p = _report(tmp_path / "band-count.json")
    doc = json.loads(p.read_text())
    doc["rmse_gate"]["rmse_by_band"] = [0.001]
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="one value per sensor band"):
        MODULE.summarize_report(p)

    p = _report(tmp_path / "bad-fraction.json")
    doc = json.loads(p.read_text())
    doc["gradient_gate"]["sign_excluded_fraction"] = 9.9
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="sign_excluded_fraction"):
        MODULE.summarize_report(p)
