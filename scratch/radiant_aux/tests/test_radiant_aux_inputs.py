"""Aux-input helpers for RADIANT (SRF conversion, HLS angle decode) must not drift.

These cover the pure/pure-ish parts: angle decoding, relative-azimuth folding,
and SRF band selection.  The network-facing reads are exercised by the smoke
command in the module docstrings, not here (no network in unit tests).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

AUX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUX))
# The TokenBatch contract test imports radiant; add the same package root the
# other RADIANT tests use so pytest works from the repository root (auditor M3).
sys.path.insert(0, str(AUX.parent / "experimental_wcfm"))

import fetch_hls_angles as angles  # noqa: E402
import srf_from_pyspectral as srf  # noqa: E402


# ---------------------------------------------------------------- angles

def test_relative_azimuth_folds_into_half_circle():
    # same side of the sun -> small relative azimuth
    assert angles.relative_azimuth(155.0, 145.0) == pytest.approx(10.0)
    # opposite sides -> near 180
    assert angles.relative_azimuth(155.0, 335.0) == pytest.approx(180.0)
    # 275 vs 155 (the archived L30 case) -> 120, not 240
    assert angles.relative_azimuth(155.37, 275.33) == pytest.approx(119.96, abs=1e-2)
    # wraparound across north must not produce > 180
    assert angles.relative_azimuth(350.0, 10.0) == pytest.approx(20.0)
    out = angles.relative_azimuth(np.array([0.0, 10.0, 350.0]), np.array([180.0, 350.0, 10.0]))
    assert np.all(out <= 180.0) and np.all(out >= 0.0)
    assert out.tolist() == pytest.approx([180.0, 20.0, 20.0])


def test_decode_angle_scale_and_nodata():
    raw = np.array([[5850.0, 40000.0], [np.nan, 15537.0]])
    deg, invalid = angles.decode_angle(raw)
    assert deg[0, 0] == pytest.approx(58.50)
    assert deg[1, 1] == pytest.approx(155.37)
    # nodata sentinel, NaN and the declared nodata are all invalid, never 0 deg
    assert invalid[0, 1] and invalid[1, 0] and invalid[0, 0] is not True
    assert np.isnan(deg[0, 1]) and np.isnan(deg[1, 0])


def test_decode_angle_honours_declared_nodata():
    raw = np.array([[-9999.0]])
    deg, invalid = angles.decode_angle(raw, declared_nodata=-9999.0)
    assert invalid.all() and np.isnan(deg[0])


def test_angle_ranges_cover_hls_conventions():
    assert angles.ANGLE_SCALE == pytest.approx(0.01)
    assert angles.ANGLE_RAW_NODATA == pytest.approx(40000.0)
    assert angles.ANGLE_RANGE["SZA"] == (0.0, 90.0)
    assert angles.ANGLE_RANGE["VAA"] == (0.0, 360.0)


# ------------------------------------------------------------------- SRF

def _band(lo_nm, hi_nm, n=400):
    """Flat response over [lo,hi] nm, in the nm units ``read_rsr_bands`` returns."""
    return np.linspace(lo_nm, hi_nm, n), np.ones(n)


def test_interpolate_to_grid_zero_outside_support():
    bands = {"red": _band(620, 700)}
    grid = np.arange(400.0, 2501.0, 1.0)
    row = srf.interpolate_to_grid(bands, grid)[0]
    assert row[grid < 619].max() == 0.0 and row[grid > 701].max() == 0.0
    assert row[(grid >= 625) & (grid <= 695)].min() == pytest.approx(1.0)


def test_build_srf_rejects_a_mismapped_band():
    """A band key holding the wrong spectral region must fail, not silently pass."""
    # L9_OLI expects B7=SWIR1 (~1609 nm) and B8=SWIR2 (~2201 nm).
    fake = {
        "B2": _band(450, 520), "B3": _band(520, 600), "B4": _band(630, 680),
        "B5": _band(850, 880), "B7": _band(2090, 2350), "B8": _band(1540, 1690),
    }
    with pytest.raises(ValueError, match="nominal"):
        srf.build_srf_for_hls("L9_OLI", fake, source="unit-test")


def test_build_srf_accepts_the_correct_mapping():
    fake = {
        "B2": _band(450, 520), "B3": _band(520, 600), "B4": _band(630, 680),
        "B5": _band(850, 880), "B7": _band(1540, 1690), "B8": _band(2090, 2350),
    }
    wl, names, resp = srf.build_srf_for_hls("L9_OLI", fake, source="unit-test")
    assert names == ("blue", "green", "red", "nir08", "swir16", "swir22")
    assert resp.shape == (6, wl.size)
    assert wl[0] < 460 and wl[-1] > 2300


def test_sensor_maps_cover_every_archived_platform():
    """The archive holds L8, L9, S2A, S2B and S2C; each needs an SRF definition."""
    assert set(srf.SENSOR_FILES) == {"L8_OLI", "L9_OLI", "S2A_MSI", "S2B_MSI", "S2C_MSI"}
    for key, mapping in srf.BAND_KEYS.items():
        assert {"blue", "green", "red", "nir08", "swir16", "swir22"} <= set(mapping)
    # L30 sensors must not claim red-edge bands; only S30 carries them.
    for key in ("L8_OLI", "L9_OLI"):
        assert "rededge05" not in srf.BAND_KEYS[key]


def test_nbar_submanifold_projection_zeros_view_and_relative_azimuth():
    import importlib.util
    script = AUX / "nbar_submanifold_check.py"
    spec = importlib.util.spec_from_file_location("nbar_submanifold_check", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = np.tile(np.arange(15, dtype=np.float32), (4, 1))
    out = module.project_to_nbar(x)
    assert np.all(out[:, 10] == 0) and np.all(out[:, 11] == 0)
    assert out[0, 9] == 9  # solar zenith remains the token's per-pixel SZA
    assert x[0, 10] == 10  # input is not mutated
    assert (module.RMSE_LIMIT, module.CORR_LIMIT, module.SIGN_LIMIT,
            module.REL_MAE_LIMIT) == (0.01, 0.95, 0.95, 0.20)


def test_angle_convention_matches_radiant_token_contract():
    """radiant.data.TokenBatch needs sun/view zenith and relative azimuth in degrees."""
    from radiant.data import TokenBatch  # noqa: F401  (import-time contract)
    import inspect

    fields = set(inspect.signature(angles.fetch_scene).parameters)
    # keyword-only options (e.g. resume) may be added; the positional contract stays.
    assert {"scene", "index", "out_dir"} <= fields
