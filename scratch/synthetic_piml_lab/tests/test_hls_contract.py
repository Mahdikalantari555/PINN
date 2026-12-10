import pytest

from synthetic_piml_lab.hls_contract import (
    classify_hls_band,
    resolve_common_optical_bands,
    validate_reflectance_band_selection,
)


def test_common_optical_semantics_resolve_to_product_specific_codes():
    assert resolve_common_optical_bands("L30") == {
        "coastal_aerosol": "B01", "blue": "B02", "green": "B03",
        "red": "B04", "nir_narrow": "B05", "swir1": "B06", "swir2": "B07",
    }
    assert resolve_common_optical_bands("S30") == {
        "coastal_aerosol": "B01", "blue": "B02", "green": "B03",
        "red": "B04", "nir_narrow": "B8A", "swir1": "B11", "swir2": "B12",
    }


def test_identical_band_codes_have_product_specific_roles():
    assert classify_hls_band("L30", "B05")["role"] == "nir_narrow"
    assert classify_hls_band("S30", "B05")["role"] == "red_edge_1"
    assert classify_hls_band("L30", "B11")["role"] == "thermal_ir_2"
    assert classify_hls_band("S30", "B11")["role"] == "swir1"
    thermal = classify_hls_band("L30", "B10")
    assert thermal["is_thermal"]
    assert thermal["source_scale_factor"] == 0.01
    assert thermal["source_units"] == "degree_Celsius"
    optical = classify_hls_band("S30", "B02")
    assert not optical["is_thermal"]
    assert optical["source_scale_factor"] == 0.0001
    assert optical["source_fill_value"] == -9999
    assert classify_hls_band("L30", "B09")["measurement"] == "toa_reflectance"
    assert classify_hls_band("S30", "B10")["measurement"] == "toa_reflectance"
    assert classify_hls_band("S30", "B11")["is_nbar"]
    assert classify_hls_band("S30", "B02")["brdf_adjusted"]
    assert classify_hls_band("S30", "B02")["bandpass_adjustment_applied"]
    assert not classify_hls_band("S30", "B05")["bandpass_adjustment_applied"]
    assert classify_hls_band("S30", "B05")["brdf_adjusted"]
    assert not classify_hls_band("L30", "B09")["brdf_adjusted"]
    assert classify_hls_band("L30", "B02")["harmonization_reference"] == "OLI"


def test_thermal_brightness_temperature_cannot_enter_reflectance_stack():
    assert validate_reflectance_band_selection(
        "L30", ["B02", "B03", "B04", "B05", "B06", "B07"]
    ) == ("B02", "B03", "B04", "B05", "B06", "B07")
    with pytest.raises(ValueError, match="brightness-temperature"):
        validate_reflectance_band_selection("L30", ["B02", "B10"])
    with pytest.raises(ValueError, match="brightness-temperature"):
        validate_reflectance_band_selection("L30", ["B11"])
    with pytest.raises(ValueError, match="TOA-only"):
        validate_reflectance_band_selection("L30", ["B02", "B09"])
    with pytest.raises(ValueError, match="TOA-only"):
        validate_reflectance_band_selection("S30", ["B02", "B10"])
    assert validate_reflectance_band_selection(
        "S30", ["B10"], require_nbar=False
    ) == ("B10",)


def test_band_selection_rejects_unknown_duplicate_and_empty_codes():
    with pytest.raises(ValueError, match="at least one"):
        validate_reflectance_band_selection("S30", [])
    with pytest.raises(ValueError, match="duplicate"):
        validate_reflectance_band_selection("S30", ["B02", "B02"])
    with pytest.raises(ValueError, match="unknown"):
        validate_reflectance_band_selection("S30", ["B99"])
    with pytest.raises(ValueError, match="L30"):
        resolve_common_optical_bands("S1")
