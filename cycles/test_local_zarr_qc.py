#!/usr/bin/env python
"""
Pytest smoke test for local_zarr_qc.py — runs with --smoke 1 (limited scope).

Guard: smoke mode writes to .tmp/ and must never overwrite the committed
full report (Research/16_Local_Zarr_QC_Report.md).
"""
import os
import subprocess


SMOKE_REPORT = "/home/mahdi/RS/Thesis/PINN/.tmp/16_Local_Zarr_QC_Report.smoke.md"
FULL_REPORT = "/home/mahdi/RS/Thesis/PINN/Research/16_Local_Zarr_QC_Report.md"


def test_local_zarr_qc_smoke():
    """Run local_zarr_qc.py in smoke mode and verify it produces a smoke-only report."""
    cmd = [
        "/home/mahdi/micromamba/envs/geo/bin/python",
        "-X", "utf8",
        "/home/mahdi/RS/Thesis/PINN/cycles/local_zarr_qc.py",
        "--smoke", "1",
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                            cwd="/home/mahdi/RS/Thesis/PINN", env=env)

    assert result.returncode == 0, f"Script failed with return code {result.returncode}: {result.stderr}"

    # Smoke report must exist at the hidden temp path
    assert os.path.exists(SMOKE_REPORT), f"Smoke report not found at {SMOKE_REPORT}"
    with open(SMOKE_REPORT, "r") as f:
        smoke = f.read()
    assert "Local Zarr QC Report" in smoke
    assert "**Smoke Mode:** True" in smoke
    for section in ("A. HLS Fmask Bit Layout", "B. lwir11 Seasonal Thermal Cycle",
                    "C. 57 L30/S30 Same-Day Pair", "D. Per-Field Gap"):
        assert section in smoke, f"Missing smoke section: {section}"

    # The committed full report must exist and must NOT have been clobbered
    assert os.path.exists(FULL_REPORT), f"Full report not found at {FULL_REPORT}"
    with open(FULL_REPORT, "r") as f:
        full = f.read()
    assert "**Smoke Mode:** False" in full, "Smoke run overwrote the committed full QC report"


if __name__ == "__main__":
    test_local_zarr_qc_smoke()
