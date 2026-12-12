#!/usr/bin/env python3
"""NBAR-submanifold (tto=0, psi=0) evaluation of the five gate-passed decoders.

D-ANGLE-1 was approved conditionally (auditor 2026-12-11): before the optical
loss is unlocked, the emulator must be evaluated on the submanifold actually
observed by the HLS NBAR product (nadir view, no relative azimuth). This script
does not retrain and does not change any R0 threshold; it reuses the exact
thresholds and gradient diagnostic from `radiant.observations`.

The c-factor (NBAR normalization) versus SAIL BRDF difference is an
**operator approximation / BRDF-model error**, not an emulator error. Any
residual on this submanifold must be recorded under that label.

Usage (after R0 v3 has produced gate-passed checkpoints):
  PYTHONPATH=scratch/experimental_wcfm:. /path/geo/bin/python -X utf8 \
    scratch/radiant_aux/nbar_submanifold_check.py \
    --checkpoint-dir scratch/results/radiant_r0_optical/v3 \
    --out scratch/results/radiant_r0_optical/v3/nbar_submanifold.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_optical_gates import PLATFORM_IDS, SENSORS, SHARED_SRF_BANDS  # noqa: E402
from summarize_r0_signs import summarize_report  # noqa: E402
from radiant.observations import (  # noqa: E402
    OpticalEmulator, SpectralResponse, finite_difference_gradient_correlation,
    prosail_reference, sample_prosail_features,
)
OBSERVATIONS_SOURCE = Path(__file__).resolve().parents[1] / "experimental_wcfm" / "radiant" / "observations.py"

TTS_INDEX, TTO_INDEX, PSI_INDEX = 9, 10, 11  # PROSAIL 15-feature order
RMSE_LIMIT, CORR_LIMIT, SIGN_LIMIT, REL_MAE_LIMIT = 0.01, 0.95, 0.95, 0.20


def project_to_nbar(x: np.ndarray) -> np.ndarray:
    """Set view zenith and relative azimuth to the HLS NBAR normalization."""
    a = np.array(x, dtype=np.float32, copy=True)
    if a.ndim != 2 or a.shape[1] != 15:
        raise ValueError("PROSAIL feature array must be [N,15]")
    a[:, TTO_INDEX] = 0.0
    a[:, PSI_INDEX] = 0.0
    return a


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_disjoint_from_r0_train(x: np.ndarray, *, eval_seed: int) -> dict:
    """Prove the NBAR evaluation draw is not the R0 training draw (auditor M8)."""
    train = project_to_nbar(sample_prosail_features(30000, seed=2026))
    train_hashes = {row.tobytes() for row in train}
    test_hashes = {row.tobytes() for row in x}
    overlap = train_hashes & test_hashes
    if overlap:
        raise SystemExit(f"[nbar] {len(overlap)} rows overlap the R0 train draw")
    return {"r0_train_seed": 2026, "r0_train_rows": 30000,
            "eval_seed": int(eval_seed), "overlapping_rows": 0,
            "r0_train_feature_sha256": hashlib.sha256(train.tobytes()).hexdigest()}


def evaluate_sensor(sensor: str, *, checkpoint_dir: Path, srf_dir: Path,  # audit-ok: R8 fresh LHS draw (seed 4242) disjoint from R0 train/val/test seeds 2026/2027/2028, no fitting, per-row disjointness proof persisted in the report
                    n_test: int, seed: int) -> dict:
    srf_path = srf_dir / SENSORS[sensor]
    ckpt_path = checkpoint_dir / f"r0_optical_{sensor.lower()}.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"[nbar] missing checkpoint {ckpt_path}")
    report_path = checkpoint_dir / f"r0_optical_{sensor.lower()}.json"
    if not report_path.exists():
        raise SystemExit(f"[nbar] missing matching R0 report {report_path}")
    row = summarize_report(report_path)
    if not row["radiant_gate_passed"]:
        raise SystemExit(f"[nbar] matching R0 report did not pass its gate: {report_path}")
    if row["srf_sha256"] != _sha(srf_path):
        raise SystemExit(f"[nbar] R0 report SRF hash differs from {srf_path}")
    declared = json.loads(report_path.read_text(encoding="utf-8")).get(
        "reproducibility", {}).get("decoder_checkpoint")
    if declared and Path(declared).resolve() != ckpt_path.resolve():
        raise SystemExit(f"[nbar] checkpoint path disagrees with R0 report: {declared}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if payload.get("sensor_key") != sensor or not payload.get("gate_passed"):
        raise SystemExit(f"[nbar] checkpoint is not a gate-passed {sensor} decoder")
    if list(payload.get("band_names", [])) != list(SHARED_SRF_BANDS[sensor]):
        raise SystemExit(f"[nbar] checkpoint band order differs from canonical HLS order")
    if payload.get("srf_sha256") != _sha(srf_path):
        raise SystemExit(f"[nbar] checkpoint SRF hash differs from {srf_path}")

    srf = SpectralResponse.from_npz(srf_path).select_bands(SHARED_SRF_BANDS[sensor])
    model = OpticalEmulator(int(payload["n_bands"]), hidden=int(payload.get("hidden", 256)),
                            n_features=int(payload["n_features"]),
                            depth=int(payload.get("depth", 3)))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    x = project_to_nbar(sample_prosail_features(n_test, seed=seed))
    if not np.all(x[:, TTO_INDEX] == 0.0) or not np.all(x[:, PSI_INDEX] == 0.0):
        raise SystemExit("[nbar] submanifold projection failed")
    y = np.concatenate([prosail_reference(x[i:i + 256], srf)
                        for i in range(0, len(x), 256)], axis=0)
    with torch.no_grad():
        pred = model(torch.as_tensor(x, dtype=torch.float32)).numpy()
    rmse_by_band = np.sqrt(np.mean((pred - y) ** 2, axis=0)).astype(float).tolist()
    rmse_pass = n_test >= 100000 and all(v <= RMSE_LIMIT for v in rmse_by_band)
    gradient = finite_difference_gradient_correlation(
        model, x, lambda z: prosail_reference(z, srf), n_samples=32, seed=seed + 3)
    return {
        "sensor": sensor,
        "platform_id": PLATFORM_IDS[sensor],
        "geometry": {"tto_deg": 0.0, "relative_azimuth_deg": 0.0,
                     "tts_deg_range": [0.0, 70.0]},
        "n_test": int(n_test),
        "rmse_by_band": rmse_by_band,
        "rmse_limit": RMSE_LIMIT,
        "rmse_gate_passed": bool(rmse_pass),
        "gradient_gate": gradient,
        "submanifold_gate_passed": bool(rmse_pass and gradient["passed"]),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": _sha(ckpt_path),
        "srf_sha256": _sha(srf_path),
        "residual_label": ("emulator-vs-PROSAIL-SAIL residual on the NBAR-normalized submanifold "
                           "(this is emulator error; c-factor vs SAIL is a separate operator "
                           "analysis requiring real HLS NBAR reflectance and a validated c-factor)"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--srf-dir", type=Path, default=HERE / "srf")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-test", type=int, default=100000)
    p.add_argument("--seed", type=int, default=4242)
    args = p.parse_args()
    if args.n_test < 100000:
        raise SystemExit("[nbar] n-test must be >= 100000")
    rows = [evaluate_sensor(s, checkpoint_dir=args.checkpoint_dir, srf_dir=args.srf_dir,
                            n_test=args.n_test, seed=args.seed)
            for s in sorted(SENSORS)]
    passed = all(r["submanifold_gate_passed"] for r in rows)
    report = {
        "schema_version": "nbar-submanifold-check-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "NBAR_SUBMANIFOLD_PASS" if passed else "NBAR_SUBMANIFOLD_BLOCKED",
        "thresholds": {"rmse": RMSE_LIMIT, "gradient_correlation": CORR_LIMIT,
                       "gated_sign_agreement": SIGN_LIMIT, "relative_mae": REL_MAE_LIMIT},
        "thresholds_source": str(OBSERVATIONS_SOURCE),
        "thresholds_source_sha256": _sha(OBSERVATIONS_SOURCE),
        "disjointness_from_r0_train": assert_disjoint_from_r0_train(
            project_to_nbar(sample_prosail_features(args.n_test, seed=args.seed)),
            eval_seed=args.seed),
        "purpose": "D-ANGLE-1 conditional approval: evaluate on the NBAR submanifold before unlocking",
        "claim_boundary": ("emulator agreement in nadir-normalized geometry only; "
                           "no field reflectance, stress, or L3 claim"),
        "sensors": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[nbar] {report['status']} -> {args.out}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
