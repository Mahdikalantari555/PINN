import numpy as np
import pytest

from synthetic_piml_lab.hls_observation import adapt_hls_scene


def _l30_raw(shape=(2, 3)):
    return {
        "B01": np.full(shape, 1000, dtype=np.int16),
        "B02": np.full(shape, 1200, dtype=np.int16),
        "B03": np.full(shape, 1500, dtype=np.int16),
        "B04": np.full(shape, 2000, dtype=np.int16),
        "B05": np.full(shape, 5000, dtype=np.int16),
        "B06": np.full(shape, 3000, dtype=np.int16),
        "B07": np.full(shape, 2500, dtype=np.int16),
    }


def _s30_scaled(shape=(2, 3)):
    return {
        "B01": np.full(shape, 0.10, dtype=np.float32),
        "B02": np.full(shape, 0.12, dtype=np.float32),
        "B03": np.full(shape, 0.15, dtype=np.float32),
        "B04": np.full(shape, 0.20, dtype=np.float32),
        "B8A": np.full(shape, 0.50, dtype=np.float32),
        "B11": np.full(shape, 0.30, dtype=np.float32),
        "B12": np.full(shape, 0.25, dtype=np.float32),
    }


def test_l30_raw_int16_maps_semantic_bands_and_scales_once():
    result = adapt_hls_scene("L30", _l30_raw(), input_encoding="raw_int16")
    assert result["band_codes"] == ("B01", "B02", "B03", "B04", "B05", "B06", "B07")
    assert result["band_roles"] == (
        "coastal_aerosol", "blue", "green", "red",
        "nir_narrow", "swir1", "swir2",
    )
    assert result["reflectance"].shape == (2, 3, 7)
    np.testing.assert_allclose(result["reflectance"][0, 0], [0.10, 0.12, 0.15, 0.20, 0.50, 0.30, 0.25])
    assert result["clear_observation_mask"].all()
    assert result["diagnostics"]["valid_fraction"] == 1.0


def test_s30_scaled_uses_sentinel_narrow_nir_and_never_rescales():
    result = adapt_hls_scene("S30", _s30_scaled(), input_encoding="scaled")
    assert result["band_codes"] == ("B01", "B02", "B03", "B04", "B8A", "B11", "B12")
    np.testing.assert_allclose(result["reflectance"][0, 0, 4], 0.50)
    assert result["input_encoding"] == "scaled"


def test_fill_values_and_nonfinite_values_are_masked_not_clipped():
    arrays = _l30_raw()
    arrays["B04"][0, 0] = -9999
    arrays["B05"][0, 1] = 15000
    result = adapt_hls_scene("L30", arrays, input_encoding="raw_int16")
    assert not result["radiometric_valid_mask"][0, 0]
    assert np.isnan(result["reflectance"][0, 0, 3])
    assert result["reflectance"][0, 1, 4] == pytest.approx(1.5)
    assert result["diagnostics"]["reflectance_out_of_unit_interval_fraction"] > 0


def test_fmask_combines_with_radiometric_validity():
    arrays = _l30_raw()
    qa = np.zeros((2, 3), dtype=np.uint8)
    qa[0, 0] = 2  # cloud
    qa[0, 1] = 32  # water, retained by default
    qa[1, 0] = 255  # nodata
    result = adapt_hls_scene("L30", arrays, input_encoding="raw_int16", fmask=qa)
    assert result["qa_available"]
    assert not result["clear_observation_mask"][0, 0]
    assert result["clear_observation_mask"][0, 1]
    assert not result["clear_observation_mask"][1, 0]
    assert not result["qa_valid_mask"][1, 0]


def test_l30_thermal_is_separate_and_scaled_to_celsius_not_labeled_lst():
    arrays = _l30_raw()
    arrays["B10"] = np.full((2, 3), 2500, dtype=np.int16)
    arrays["B11"] = np.full((2, 3), 2600, dtype=np.int16)
    result = adapt_hls_scene("L30", arrays, input_encoding="raw_int16")
    assert set(result["thermal"]) == {"B10", "B11"}
    assert result["thermal"]["B10"]["brightness_temperature_c"][0, 0] == pytest.approx(25.0)
    assert "not LST" in result["thermal"]["B10"]["measurement"]
    assert result["reflectance"].shape[-1] == 7


@pytest.mark.parametrize("kwargs,match", [
    ({"input_encoding": "guess"}, "explicitly"),
    ({"input_encoding": "raw_int16"}, "dtype int16"),
])
def test_encoding_must_be_explicit_and_dtype_checked(kwargs, match):
    arrays = _l30_raw()
    if kwargs["input_encoding"] == "raw_int16":
        arrays["B02"] = arrays["B02"].astype(np.float32) / 10000
    with pytest.raises(ValueError, match=match):
        adapt_hls_scene("L30", arrays, **kwargs)


def test_missing_semantic_bands_unknown_codes_and_shape_mismatch_fail_closed():
    arrays = _l30_raw()
    arrays.pop("B05")
    with pytest.raises(ValueError, match="missing required"):
        adapt_hls_scene("L30", arrays, input_encoding="raw_int16")
    arrays = _l30_raw()
    arrays["B99"] = arrays["B02"]
    with pytest.raises(ValueError, match="not a documented"):
        adapt_hls_scene("L30", arrays, input_encoding="raw_int16")
    arrays = _l30_raw()
    arrays["B02"] = np.zeros((3, 2), dtype=np.int16)
    with pytest.raises(ValueError, match="identical shape"):
        adapt_hls_scene("L30", arrays, input_encoding="raw_int16")


def test_s30_product_specific_collision_is_not_misread_as_nir():
    arrays = _s30_scaled()
    arrays["B05"] = np.full((2, 3), 0.70, dtype=np.float32)  # red edge
    result = adapt_hls_scene("S30", arrays, input_encoding="scaled")
    assert "B05" not in result["band_codes"]
    assert "B8A" in result["band_codes"]


def test_hls_adapter_output_feeds_fvc_with_clear_mask_without_nan_leakage():
    from synthetic_piml_lab.soil_unmixing import estimate_soil_specific_fvc

    shape = (1, 2, 12)  # [field, pixel, time]
    progress = np.linspace(0.0, 1.0, shape[-1], dtype=np.float32)
    arrays = {
        "B01": np.broadcast_to(np.full(shape, 0.08, np.float32), shape).copy(),
        "B02": np.full(shape, 0.09, np.float32),
        "B03": np.full(shape, 0.12, np.float32),
        "B04": np.broadcast_to((0.16 - 0.11 * progress)[None, None, :], shape).copy(),
        "B05": np.broadcast_to((0.13 + 0.42 * progress)[None, None, :], shape).copy(),
        "B06": np.full(shape, 0.22, np.float32),
        "B07": np.full(shape, 0.18, np.float32),
    }
    qa = np.zeros(shape, dtype=np.uint8)
    qa[0, 0, 0] = 2  # cloud
    qa[0, 1, 11] = 255  # QA nodata
    adapted = adapt_hls_scene(
        "L30", arrays, input_encoding="scaled", fmask=qa)
    role_index = {role: i for i, role in enumerate(adapted["band_roles"])}
    fvc_bands = adapted["reflectance"][..., [
        role_index["blue"], role_index["red"], role_index["nir_narrow"]
    ]]
    fvc = estimate_soil_specific_fvc(
        fvc_bands, adapted["clear_observation_mask"], min_observations=6)
    assert fvc["fvc"].shape == shape
    assert np.isnan(fvc["fvc"][0, 0, 0])
    assert np.isnan(fvc["fvc"][0, 1, 11])
    assert np.isfinite(fvc["fvc"][0, 0, 1:]).all()
