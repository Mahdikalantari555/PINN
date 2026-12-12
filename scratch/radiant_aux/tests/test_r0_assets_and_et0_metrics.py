"""Committed SRF assets follow the canonical six-band mapping, and the ET0 rule is the pre-specified one."""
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
from run_optical_gates import PLATFORM_IDS, SENSORS, SHARED_SRF_BANDS  # noqa: E402

SRF_DIR = AUX / "srf"
SHARED = ("blue", "green", "red", "nir08", "swir16", "swir22")


@pytest.mark.parametrize("sensor", sorted(SENSORS))
def test_srf_asset_selects_the_registered_shared_bands_in_canonical_order(sensor):
    full = SpectralResponse.from_npz(SRF_DIR / SENSORS[sensor])
    selected = full.select_bands(SHARED_SRF_BANDS[sensor])
    assert selected.band_names == SHARED_SRF_BANDS[sensor] == PLATFORM_SRF_BANDS[sensor]
    # Position 4 is the NIR that pairs with HLS L30 B05: narrow B8A for MSI, not broad B08.
    assert selected.band_names[3] == ("nir08a" if sensor.startswith("S2") else "nir08")
    assert selected.band_names[:3] + selected.band_names[4:] == SHARED[:3] + SHARED[4:]
    assert PLATFORM_DECODER_KEYS[PLATFORM_IDS[sensor]] == sensor
    assert 400 <= selected.wavelengths_nm[0] and selected.wavelengths_nm[-1] <= 2500
    assert np.allclose(selected.response.sum(axis=1), 1.0)


def test_s30_tokens_carry_b8a_as_the_canonical_nir():
    assert SOURCE_BANDS["S30"]["nir08"] == "nir08a"
    assert tuple(SOURCE_BANDS["L30"]) == tuple(SOURCE_BANDS["S30"]) == HLS_BANDS
    assert "nir08a" in tuple(SpectralResponse.from_npz(SRF_DIR / SENSORS["S2A_MSI"]).band_names)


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
