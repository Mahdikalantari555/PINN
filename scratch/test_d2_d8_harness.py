"""Fast synthetic tests for the D2–D8 harness and report generator."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2_d8_harness as h  # noqa: E402
import report_g2 as rg  # noqa: E402
import fast_integrator as fi  # noqa: E402


def test_jit_integrator_matches_reference():
    n = 260
    sp = np.zeros(n)
    sp[80:140] = 0.55
    ref = h.pf.integrate_B(n, 0.019, 1.07, sp, b0=0.05, gamma_sen=0.005, phi_sen=275.0)
    fast = fi.integrate_B(n, 0.019, 1.07, sp, b0=0.05, gamma_sen=0.005, phi_sen=275.0)
    assert np.max(np.abs(ref - fast)) <= 1e-12


def test_frozen_thresholds_are_unchanged():
    assert h.THRESHOLDS["FAR_max"] == 0.05
    assert h.THRESHOLDS["D2_abs_rho_max"] == 0.90
    assert h.THRESHOLDS["D3_bias_max"] == 0.15
    assert h.THRESHOLDS["D3_cov_min"] == 0.88
    assert h.THRESHOLDS["D3_cov_max"] == 0.98
    assert h.THRESHOLDS["D4_sat_max"] == 0.25
    assert h.THRESHOLDS["D6_r_min"] == 0.85
    assert h.THRESHOLDS["AC20_dAUPRC_min"] == 0.03
    assert h.THRESHOLDS["AC20_ddelay_max"] == -5.0
    assert h.THRESHOLDS["AC16_eps"] == 1e-6
    assert h.THRESHOLDS["MDM_levels"] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def test_safe_corr_guards_constant_input():
    assert np.isnan(h._safe_corr(np.ones(5), np.arange(5)))
    assert h._safe_corr(np.arange(5), 2 * np.arange(5)) == pytest.approx(1.0)


def test_auprc_perfect_and_random():
    assert h._auprc([0, 0, 1, 1], [0.0, 0.1, 0.9, 1.0]) == pytest.approx(1.0)
    assert np.isnan(h._auprc([0, 0], [0.1, 0.2]))


def test_zarr_cadence_gaps_include_tail():
    rng = np.random.default_rng(0)
    acq = h._zarr_cadence_acq(rng)
    assert len(acq) >= 8
    assert np.all(np.diff(acq) > 0)


def test_d3_recovery_structure_small():
    r = h.d3_parameter_recovery(n_trials=6, seed=0)
    assert r["n_trials"] == 6
    assert 0.0 <= r["ci_coverage"] <= 1.0
    assert np.isfinite(r["median_relative_bias"])
    assert "gate" in r


def test_injection_ladder_structure_small():
    r = h.d7_d8_injection_ladder(n_trials=2, seed=1)
    assert len(r["rows"]) == 6 * 4
    assert {"A2_reference", "A2_protocol_status", "AC20", "phenology_shift_negative_arm", "G5_thermal"} <= set(r)
    assert "NOT_INTEGRATED_IN_D7_D8" in r["A2_protocol_status"]
    assert "pre-onset mean" in r["A2_reference"]
    assert "pixel_a2_pipeline.py" in r["A2_protocol_status"]
    assert 0.0 <= r["phenology_shift_negative_arm"]["FAR"] <= 1.0


def test_report_has_pending_verdict(tmp_path):
    results = {
        "created_utc": "2026-12-07T00:00:00Z", "mode": "smoke", "git_sha": "x" * 40,
        "claim_level": "[Stage-1 diagnostics — L2 ceiling]",
        "command": "test", "env": {}, "python": "3.11", "wall_seconds": 1.0,
        "inputs": {"tensor": "t", "tensor_sha256": "a", "csv": "c", "csv_sha256": "b"},
        "threshold_source": "Research/15 §1", "thresholds": h.THRESHOLDS,
        "fields_used": [184],
        "split_manifest": {"lofo": [{}], "loyo": [{"buffer_days": 30}]},
        "D2": {"gate": "FAIL", "max_abs_rho_identifiable": 0.1, "finite_ci_count": 1,
               "n_fits": 2, "max_abs_rho_raw": 0.9},
        "D3": {"gate": "FAIL", "median_relative_bias": 0.1, "ci_coverage": 0.9,
               "n_trials": 30, "finite_ci_count": 30, "cadence": "x"},
        "D4": {"gate": "FAIL", "pooled_sat_frac": 0.1, "definition": "x",
               "n_fields_over_25pct": 0},
        "D6": {"gate": "FAIL", "pearson_r": 0.9, "n_pairs": 100,
               "n_dual_dates_summed_across_fields": 50,
               "pseudo_replication": "none", "caveat": "caveat"},
        "D5_G4": {"gate": "FAIL", "FAR": 0.01, "alerts_per_field_season": 0.5,
                  "n_confirmed_reset_controls": 10, "controls_with_alert": 0,
                  "far_definition": "window-level", "early_loss_suspect_rule": "flag"},
        "D7_D8": {"rows": [], "A2_reference": "legacy magnitude-only comparator",
                  "A2_protocol_status": "NOT_INTEGRATED_IN_D7_D8: standalone pixel A1/A2 runner exists but benchmark is not registered",
                  "AC20": {"gate": "FAIL", "dAUPRC": 0.0, "ddelay_pissm_minus_a2": 0.0},
                  "phenology_shift_negative_arm": {"gate": "FAIL", "FAR": 0.0},
                  "G5_thermal": {"gate": "FAIL", "TOA_BT_proxy_delay_gain_days": 0.0,
                                 "dAUPRC_thermal": 0.0, "relative_MDM_AUPRC_gain": 0.0,
                                 "calibration_threshold_positive_arms": 1.0, "caveat": "x"}},
        "AC16": {"gate": "PASS", "max_abs_delta": 1e-9},
    }
    out = tmp_path / "report.md"
    rg.write_report(results, out)
    txt = out.read_text()
    assert "G2: owner decision pending" in txt
    assert "G3 not authorized" in txt or "G3 remains forbidden" in txt
    assert "owner to ratify" in txt
    assert "A2 protocol status" in txt
    assert "not be cited as a comparison" in txt

def _write_contract_tensor(tmp_path, *, bad_obs_length=False):
    path = tmp_path / "tensor.npz"
    fields = np.array([184], dtype=int)
    arrays = {
        "fields": fields,
        "f184_obs_dates": np.array(["2020-01-01", "2020-01-17"]),
        "f184_SAVI": np.array([0.2, 0.3]),
        "f184_EVI2": np.array([0.25, 0.35]),
        "f184_NDMI": np.array([0.1, 0.2]),
        "f184_valid_frac": np.array([0.9, 0.8]),
        "f184_sources": np.array(["L30", "S30"]),
        "f184_sensor_count": np.array([1, 1]),
        "f184_BT_K": np.array([290.0, np.nan]),
        "f184_RENDVI": np.array([np.nan, 0.4]),
        "f184_daily_dates": np.array(["2020-01-01", "2020-01-02", "2020-01-03"]),
        "f184_et0": np.array([2.0, 2.1, 2.2]),
        "f184_precip": np.array([0.0, 1.0, 0.0]),
        "f184_tmean": np.array([20.0, 21.0, 22.0]),
        "f184_agdd": np.array([11.0, 23.0, 36.0]),
        "f184_label": np.array(["causal_nowcast_early"] * 3),
    }
    if bad_obs_length:
        arrays["f184_NDMI"] = np.array([0.1])
    np.savez_compressed(path, **arrays)
    manifest = {"fields": [184], "output_sha256": h.sha256_file(path)}
    (tmp_path / "tensor_manifest.json").write_text(__import__("json").dumps(manifest))
    return path


def test_load_tensor_checks_manifest_and_preserves_rededge(tmp_path):
    path = _write_contract_tensor(tmp_path)
    data = h.load_tensor(path)
    assert data["fields"] == [184]
    assert data[184]["rendvi"][1] == pytest.approx(0.4)
    assert len(data[184]["daily_dates"]) == 3


def test_load_tensor_rejects_hash_mismatch(tmp_path):
    path = _write_contract_tensor(tmp_path)
    (tmp_path / "tensor_manifest.json").write_text('{"fields":[184],"output_sha256":"wrong"}')
    with pytest.raises(ValueError, match="SHA256"):
        h.load_tensor(path)


def test_load_tensor_rejects_misaligned_observation_channels(tmp_path):
    path = _write_contract_tensor(tmp_path, bad_obs_length=True)
    with pytest.raises(ValueError, match="NDMI length differs"):
        h.load_tensor(path)



def test_observation_pair_requires_exact_stage1_csv_provenance(tmp_path):
    import json
    tensor_path = tmp_path / "tensor.npz"
    tensor_path.write_bytes(b"placeholder")
    csv_path = tmp_path / "field_timeseries.csv"
    csv_path.write_text("field,date\\n184,2020-01-01\\n")
    csv_manifest_path = tmp_path / "run_manifest.json"
    csv_hash = h.sha256_file(csv_path)
    csv_manifest_path.write_text(json.dumps({"csv_sha256": csv_hash, "n_rows": 1}))
    tensor_manifest_path = tmp_path / "tensor_manifest.json"
    tensor_manifest_path.write_text(json.dumps({
        "observations_sha256": csv_hash,
        "observations_run_manifest_sha256": h.sha256_file(csv_manifest_path),
    }))
    result = h.validate_observation_pair(tensor_path, csv_path)
    assert result["csv_sha256"] == csv_hash

    tensor_manifest_path.write_text(json.dumps({
        "observations_sha256": "stale",
        "observations_run_manifest_sha256": h.sha256_file(csv_manifest_path),
    }))
    with pytest.raises(ValueError, match="does not match the source hashed by Stage-1"):
        h.validate_observation_pair(tensor_path, csv_path)
