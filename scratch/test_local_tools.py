"""Fast tests for scratch/local_tools (synthetic fixtures only — no real zarr/network)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from local_tools import common, pissm_fit, weather_fetch, weather_fetch_batch  # noqa: E402


def test_qa_invalid_bits():
    fm = np.array([[0, 255, 2, 4, 8, 16, 32, 1]], dtype=np.uint8)
    inv = common.qa_invalid(fm, include_water=True)
    # Bits 1-3 cloud/adjacency/shadow, bit 4 snow/ice, bit 5 water.
    # Bit 0 is reserved/cirrus and is not interpreted as fill.
    assert inv.tolist() == [[False, True, True, True, True, True, True, False]]
    inv_no_water = common.qa_invalid(fm, include_water=False)
    assert bool(inv_no_water[0, 5]) is True   # snow/ice is always invalid
    assert bool(inv_no_water[0, 6]) is False  # water is optional


def test_l30_bt_k_conversion():
    raw = np.array([0.0, 1.0])
    # formula is identical to cycles/local_zarr_qc.py: (raw/0.0001)*0.01 + 273.15
    assert common.l30_bt_k(raw)[0] == pytest.approx(273.15, abs=1e-6)
    assert common.l30_bt_k(raw)[1] == pytest.approx(373.15, abs=1e-6)


def test_safe_ratios_and_indices():
    red = np.array([0.05, 0.10])
    nir = np.array([0.30, 0.20])
    assert np.all(np.isfinite(common.savi(red, nir)))
    assert np.isfinite(common.evi2(red, nir)[0])
    assert np.isfinite(common.ndmi(nir, np.array([0.2, 0.1]))[0])
    assert np.isfinite(common.rendvi(red, np.array([0.08, 0.15]))[0])


def test_gap_stats():
    times = np.array(["2020-01-01", "2020-01-08", "2020-01-23"], dtype="datetime64[D]")
    st = common.gap_stats(times)
    assert st["dt_median"] == 11.0
    assert st["dt_max"] == 15
    assert st["dt_gt45_frac"] == 0.0


def test_weather_url_builders():
    url = weather_fetch.build_archive_url(31.3, 48.7, "2020-01-01", "2025-12-31",
                                          daily_vars="temperature_2m_max", models="era5_land")
    assert "archive-api.open-meteo.com" in url and "2020-01-01" in url and "era5_land" in url
    with pytest.raises(SystemExit):
        weather_fetch.build_previous_runs_url(31.3, 48.7, "2020-01-01", "2020-02-01")
    ok = weather_fetch.build_previous_runs_url(31.3, 48.7, "2024-03-01", "2024-03-31")
    assert "previous_day7" in ok and "ecmwf_ifs" in ok and "ecmwf_ifs_hres" not in ok
    assert "wind_speed_10m_previous_day1" in ok and "windspeed_10m" not in ok
    assert "wind_speed_10m_mean" in weather_fetch.DEFAULT_ARCHIVE_DAILY
    archive = weather_fetch.build_archive_url(31.3, 48.7, "2020-01-01", "2025-12-31")
    assert "wind_speed_unit=ms" in archive
    assert "wind_speed_unit=ms" in ok  # forecast wind follows the same m s-1 contract


def test_weather_previous_runs_rejects_pre_march_2024():
    with pytest.raises(SystemExit):
        weather_fetch.build_previous_runs_url(31.3, 48.7, "2023-12-01", "2024-04-01")


def test_weather_batch_splits_locations_and_writes_manifests(tmp_path):
    locs = [(184, 31.1, 48.2), (185, 31.2, 48.3)]
    payload = [{"daily": {"time": ["2020-01-01", "2020-01-02"],
                          "temperature_2m_mean": [10.0, 11.0]}} for _ in locs]
    recs = weather_fetch_batch.write_batch(payload, locs, "archive", "archive_test",
                                           str(tmp_path), "https://example.invalid/batch")
    assert len(recs) == 2 and [r["field"] for r in recs] == [184, 185]
    for fid in (184, 185):
        d = tmp_path / f"field_{fid}" / "archive_test"
        assert len(list(d.glob("archive_*.json"))) == 1
        m = json.loads((d / "provenance_manifest.json").read_text())
        assert m["records"][0]["batch_request"] is True
        assert len(m["records"][0]["sha256"]) == 64
    bm = json.loads((tmp_path / "archive_test_batch_manifest.json").read_text())
    assert bm["n_locations"] == 2 and len(bm["records"]) == 2


def test_pissm_fit_reduced_recovers_synthetic_logistic():
    t = np.arange(0, 250, 7, dtype=float)
    kappa_star, alpha_star = 0.02, 1.0
    odds0 = 19.0
    b = 1.0 / (1.0 + odds0 * np.exp(-kappa_star * alpha_star * t))
    res = pissm_fit.fit_reduced(t, b, t_max=250, n_kappa=28, n_alpha=13)
    # κ and α are only identifiable through their product here (D1 scale analysis)
    assert abs(res["kappa_hat"] * res["alpha_hat"] - kappa_star * alpha_star) <= 0.002
    assert res["kappa_ci95"][0] <= res["kappa_hat"] <= res["kappa_ci95"][1]


def test_figure_manifest_index(tmp_path):
    (tmp_path / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    (tmp_path / "notes.md").write_text("# hi\n")
    from local_tools import figure_manifest
    assert figure_manifest.main(["--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "gallery.html").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["items"]) == 2


def test_shared_hls_nir_maps_s30_to_b8a():
    assert common.shared_source_band("L30", "nir08") == "nir08"
    assert common.shared_source_band("S30", "nir08") == "nir08a"
    assert common.shared_source_band("S30", "lwir11") == "lwir11"
    with pytest.raises(ValueError):
        common.shared_source_band("S1", "nir08")
