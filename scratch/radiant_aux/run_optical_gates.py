"""Run RADIANT's R0 optical gate (PROSAIL + sensor SRF -> differentiable emulator).

One invocation per sensor SRF.  Every number in the report comes from
``radiant.optical_validation.run_optical_validation``; this wrapper only adds
reproducibility metadata (git SHA, SRF hash, environment, timestamps) and never
edits a gate threshold.

Usage:
    PYTHONPATH=scratch/experimental_wcfm:. /path/geo/bin/python -X utf8 \
        scratch/radiant_aux/run_optical_gates.py --sensor L8_OLI
    (sensor in L8_OLI, L9_OLI, S2A_MSI, S2B_MSI, S2C_MSI)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SRF_DIR = Path("scratch/radiant_aux/srf")
OUT_DIR = Path("scratch/results/radiant_r0_optical")
SENSORS = {"L8_OLI": "srf_l8_oli.npz", "L9_OLI": "srf_l9_oli.npz",
           "S2A_MSI": "srf_s2a_msi.npz", "S2B_MSI": "srf_s2b_msi.npz",
           "S2C_MSI": "srf_s2c_msi.npz"}
PLATFORM_IDS = {"L8_OLI": 0, "L9_OLI": 1, "S2A_MSI": 2, "S2B_MSI": 3, "S2C_MSI": 4}
SHARED_SRF_BANDS = {
    "L8_OLI": ("blue", "green", "red", "nir08", "swir16", "swir22"),
    "L9_OLI": ("blue", "green", "red", "nir08", "swir16", "swir22"),
    "S2A_MSI": ("blue", "green", "red", "nir08a", "swir16", "swir22"),
    "S2B_MSI": ("blue", "green", "red", "nir08a", "swir16", "swir22"),
    "S2C_MSI": ("blue", "green", "red", "nir08a", "swir16", "swir22"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sensor", required=True, choices=sorted(SENSORS))
    parser.add_argument("--srf-dir", type=Path, default=SRF_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--test-samples", type=int, default=100000,
                        help="independent test draws; the gate floor is 100000")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    import torch
    from radiant.observations import SpectralResponse
    from radiant.optical_validation import run_optical_validation

    srf_path = args.srf_dir / SENSORS[args.sensor]
    if not srf_path.exists():
        print(f"[r0] missing SRF {srf_path}", file=sys.stderr)
        return 2
    full_srf = SpectralResponse.from_npz(srf_path)
    srf = full_srf.select_bands(SHARED_SRF_BANDS[args.sensor])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / f"r0_optical_{args.sensor.lower()}.pt"
    if checkpoint_path.exists():
        checkpoint_path.unlink()  # never leave a stale passing decoder after a failed rerun
    report_path = args.out_dir / f"r0_optical_{args.sensor.lower()}.json"

    started = datetime.now(timezone.utc)
    t0 = time.time()
    model, report = run_optical_validation(
        srf,
        n_test=args.test_samples,
        epochs=args.epochs,
        seed=args.seed,
        report_path=report_path,
    )
    wall = time.time() - t0

    report["reproducibility"] = {
        "sensor": args.sensor,
        "platform_id": PLATFORM_IDS[args.sensor],
        "srf_full_band_names": list(full_srf.band_names),
        "srf_selected_band_names": list(srf.band_names),
        "srf_path": str(srf_path),
        "srf_sha256": sha256_file(srf_path),
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "executable": sys.executable,
        "epochs": args.epochs,
        "seed": args.seed,
        "started_utc": started.isoformat(),
        "wall_seconds": round(wall, 1),
        "command": " ".join([sys.executable, "-X", "utf8",
                             "scratch/radiant_aux/run_optical_gates.py",
                             "--sensor", args.sensor]),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["status"] == "R0_OPTICAL_GATES_PASSED":
        torch.save({
            "state_dict": model.state_dict(), "sensor_key": args.sensor,
            "platform_id": PLATFORM_IDS[args.sensor], "band_names": list(srf.band_names),
            "n_bands": model.n_bands, "n_features": model.n_features,
            "hidden": 256, "depth": 3, "gate_passed": True,
            "srf_sha256": sha256_file(srf_path),
        }, checkpoint_path)
    print(f"[r0] {args.sensor} status={report['status']} "
          f"wall={wall/60:.1f} min -> {report_path}", flush=True)
    report.setdefault("reproducibility", {})["decoder_checkpoint"] = (
        str(checkpoint_path) if checkpoint_path.exists() else None
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if checkpoint_path.exists():
        print(f"[r0] gated decoder checkpoint -> {checkpoint_path}", flush=True)
    print(json.dumps({"rmse_gate": report.get("rmse_gate"),
                      "gradient_gate": report.get("gradient_gate")}, indent=2)[:2000],
          flush=True)
    return 0 if report["status"] == "R0_OPTICAL_GATES_PASSED" else 3


if __name__ == "__main__":
    raise SystemExit(main())
