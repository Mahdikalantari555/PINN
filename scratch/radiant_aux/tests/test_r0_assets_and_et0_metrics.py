"""SRF band selection follows the canonical six-band mapping, and the ET0 rule is the pre-specified one.

The sensor SRF files are owner-local and gitignored (``scratch/radiant_aux/srf/*.npz``);
only ``srf_manifest.json``, which carries their SHA-256, is committed. The selection
logic is therefore exercised on a synthetic asset in every checkout. The real assets
are compared with the committed manifest only where they exist and are reported as
skipped elsewhere, so a checkout without them never shows them as passed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

AUX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUX.parent / "experimental_wcfm"))
sys.path.insert(0, str(AUX))
from radiant.observations import PLATFORM_DECODER_KEYS, PLATFORM_SRF_BANDS, SpectralResponse  # noqa: E402
from radiant.tokens import HLS_BANDS, SOURCE_BANDS  # noqa: E402
from et0_crosscheck import consistency_metrics  # noqa: E402
from run_optical_gates import PLATFORM_IDS, SENSORS, SHARED_SRF_BANDS, sha256_file  # noqa: E402

SRF_DIR = AUX / "srf"
SRF_MANIFEST = SRF_DIR / "srf_manifest.json"
SHARED = ("blue", "green", "red", "nir08", "swir16", "swir22")
# Distinct centres, so that selecting the wrong band returns a recognisably wrong row.
CENTRES_NM = {"coastal": 440.0, "blue": 480.0, "green": 560.0, "red": 660.0, "rededge05": 705.0,
              "nir08": 835.0, "nir08a": 865.0, "swir16": 1615.0, "swir22": 2215.0}
WAVELENGTHS = np.arange(400.0, 2500.0, 1.0)


def write_synthetic_srf(path, band_names):
    """Write an asset with the on-disk layout of the real SRF files."""
    response = np.stack([np.exp(-0.5 * ((WAVELENGTHS - CENTRES_NM[name]) / 12.0) ** 2) for name in band_names])
    np.savez(path, wavelengths_nm=WAVELENGTHS, band_names=np.array(band_names), response=response,
             source=np.array("synthetic test asset"))
    return path


def test_registered_band_order_agrees_across_gate_emulator_and_tokens():
    assert SHARED_SRF_BANDS == PLATFORM_SRF_BANDS
    assert set(SHARED_SRF_BANDS) == set(SENSORS) == set(PLATFORM_IDS) == set(PLATFORM_DECODER_KEYS.values())
    for sensor, bands in SHARED_SRF_BANDS.items():
        # Position 3 is the NIR that pairs with HLS L30 B05: narrow B8A for MSI, not broad B08.
        assert bands[:3] + bands[4:] == SHARED[:3] + SHARED[4:]
        assert bands[3] == ("nir08a" if sensor.startswith("S2") else "nir08")
        assert PLATFORM_DECODER_KEYS[PLATFORM_IDS[sensor]] == sensor
    assert SOURCE_BANDS["S30"]["nir08"] == "nir08a"
    assert tuple(SOURCE_BANDS["L30"]) == tuple(SOURCE_BANDS["S30"]) == HLS_BANDS


@pytest.mark.parametrize("sensor", sorted(SENSORS))
def test_select_bands_returns_the_registered_subset_from_a_synthetic_asset(sensor, tmp_path):
    stored = ("swir22", "nir08", "rededge05", "nir08a", "blue", "swir16", "red", "green")
    full = SpectralResponse.from_npz(write_synthetic_srf(tmp_path / "srf.npz", stored))
    selected = full.select_bands(SHARED_SRF_BANDS[sensor])
    assert selected.band_names == SHARED_SRF_BANDS[sensor]
    nir, other_nir = ("nir08a", "nir08") if sensor.startswith("S2") else ("nir08", "nir08a")
    # Re-normalised on selection, so equal to rounding, not bit for bit.
    assert np.allclose(selected.response[3], full.response[stored.index(nir)], rtol=1e-12, atol=0.0)
    assert not np.allclose(selected.response[3], full.response[stored.index(other_nir)])
    assert [int(np.argmax(row)) + 400 for row in selected.response] == [CENTRES_NM[name] for name in selected.band_names]
    assert np.allclose(selected.response.sum(axis=1), 1.0)
    assert selected.wavelengths_nm[0] == 400.0 and selected.wavelengths_nm[-1] < 2500.0


def test_select_bands_refuses_missing_or_duplicate_bands(tmp_path):
    full = SpectralResponse.from_npz(write_synthetic_srf(tmp_path / "srf.npz", ("blue", "green", "nir08")))
    with pytest.raises(ValueError, match="missing required shared HLS band"):
        full.select_bands(("blue", "red"))
    with pytest.raises(ValueError, match="unique"):
        full.select_bands(("blue", "blue"))
    with pytest.raises(ValueError, match="unique"):
        full.select_bands(())


@pytest.mark.parametrize("sensor", sorted(SENSORS))
def test_local_srf_assets_match_the_committed_manifest(sensor):
    path = SRF_DIR / SENSORS[sensor]
    if not path.exists():
        pytest.skip(f"owner-local SRF asset {SENSORS[sensor]} is not in the repository; only its hash is")
    entry = json.loads(SRF_MANIFEST.read_text(encoding="utf-8"))["sensors"][sensor]
    assert entry["status"] == "written" and entry["path"] == f"scratch/radiant_aux/srf/{SENSORS[sensor]}"
    assert sha256_file(path) == entry["sha256"]
    full = SpectralResponse.from_npz(path)
    assert list(full.band_names) == entry["hls_bands"]
    selected = full.select_bands(SHARED_SRF_BANDS[sensor])
    assert selected.band_names == SHARED_SRF_BANDS[sensor]
    assert 400 <= selected.wavelengths_nm[0] and selected.wavelengths_nm[-1] <= 2500
    assert np.allclose(selected.response.sum(axis=1), 1.0)


def test_consistency_metrics_apply_the_prespecified_acceptance_rule():
    dates = np.array(["2020-01-01", "2020-01-02", "2021-01-01", "2021-01-02"])
    delivered = np.array([4.0, 4.0, 2.0, 2.0])
    passing = consistency_metrics(delivered * 1.05, delivered, dates)
    assert passing["passed"] and passing["relative_bias"] == pytest.approx(.05)
    assert passing["daily_correlation"] == pytest.approx(1.0)
    assert passing["rmse_fraction_of_mean"] == pytest.approx(np.sqrt(0.025) / 3.0)   # 5 % of 4, 4, 2, 2
    assert passing["yearly_relative_bias"] == {"2020": pytest.approx(.05), "2021": pytest.approx(.05)}
    assert not consistency_metrics(delivered * 1.2, delivered, dates)["passed"]          # overall bias above 0.10
    drift = delivered * np.array([1.0, 1.0, 1.2, 1.2])                                   # +10 % overall, +20 % in 2021
    assert not consistency_metrics(drift, delivered, dates)["passed"]
    assert not consistency_metrics(np.array([2.0, 4.0, 2.0, 4.0]), delivered, dates)["passed"]   # uncorrelated
    noisy = delivered + np.array([1.0, -1.0, 1.0, -1.0])                                 # unbiased, RMSE 0.25 of the mean
    assert not consistency_metrics(noisy, delivered, dates)["passed"]
    with pytest.raises(ValueError):
        consistency_metrics(delivered[:3], delivered, dates)
