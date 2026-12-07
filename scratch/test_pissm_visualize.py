"""Fast smoke tests for scratch/pissm_visualize.py (synthetic mode only)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pissm_visualize as pv  # noqa: E402


def test_synthetic_outputs(tmp_path):
    out = tmp_path / "figs"
    rc = pv.main(["--synthetic", "--seed", "7", "--n-trials", "2", "--n-fields", "4",
                  "--out-dir", str(out)])
    assert rc == 0
    expected = [
        "fig1_timeline_control.png",
        "fig1_timeline_gradual.png",
        "fig1_timeline_shock.png",
        "fig2_gap_histogram.png",
        "fig3_recovery_diagnostics.png",
        "fig4_alert_burden.png",
        "synthetic_metrics.json",
    ]
    for name in expected:
        p = out / name
        assert p.exists() and p.stat().st_size > 0, name
    metrics = json.loads((out / "synthetic_metrics.json").read_text())
    assert metrics["claim_level"].startswith("[design-only]")
    assert metrics["n_fits"] >= 1
    assert 0.0 <= metrics["alert_burden_by_scenario"]["control"]["alert_rate"] <= 1.0


def test_local_mode_does_not_run_without_zarr(tmp_path):
    # Local mode must fail loudly on a nonexistent zarr rather than silently
    # fabricating output. Synthetic mode remains the default.
    with pytest.raises(Exception):
        pv.main(["--zarr", str(tmp_path / "missing.zarr"), "--roi", str(tmp_path / "missing.geojson"),
                 "--out-dir", str(tmp_path / "local")])
