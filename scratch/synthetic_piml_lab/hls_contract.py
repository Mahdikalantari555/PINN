"""HLS v2.0 L30/S30 band-role contract.

Band codes are product-specific. In particular, B05/B06/B07, B09/B10/B11
do NOT have identical roles in L30 and S30. This metadata-only module does
not load data, apply scale factors, or perform radiometric harmonization.
"""
from __future__ import annotations

_PRODUCTS = {
    "L30": {
        "B01": ("coastal_aerosol", 0.43, 0.45, "reflectance"),
        "B02": ("blue", 0.45, 0.51, "reflectance"),
        "B03": ("green", 0.53, 0.59, "reflectance"),
        "B04": ("red", 0.64, 0.67, "reflectance"),
        "B05": ("nir_narrow", 0.85, 0.88, "reflectance"),
        "B06": ("swir1", 1.57, 1.65, "reflectance"),
        "B07": ("swir2", 2.11, 2.29, "reflectance"),
        "B09": ("cirrus", 1.36, 1.38, "reflectance"),
        "B10": ("thermal_ir_1", 10.60, 11.19, "apparent_brightness_temperature"),
        "B11": ("thermal_ir_2", 11.50, 12.51, "apparent_brightness_temperature"),
    },
    "S30": {
        "B01": ("coastal_aerosol", 0.433, 0.453, "reflectance"),
        "B02": ("blue", 0.460, 0.524, "reflectance"),
        "B03": ("green", 0.543, 0.578, "reflectance"),
        "B04": ("red", 0.650, 0.680, "reflectance"),
        "B05": ("red_edge_1", 0.698, 0.712, "reflectance"),
        "B06": ("red_edge_2", 0.734, 0.748, "reflectance"),
        "B07": ("red_edge_3", 0.774, 0.794, "reflectance"),
        "B08": ("nir_broad", 0.783, 0.901, "reflectance"),
        "B8A": ("nir_narrow", 0.855, 0.875, "reflectance"),
        "B09": ("water_vapor", 0.936, 0.956, "reflectance"),
        "B10": ("cirrus", 1.359, 1.389, "reflectance"),
        "B11": ("swir1", 1.570, 1.658, "reflectance"),
        "B12": ("swir2", 2.108, 2.287, "reflectance"),
    },
}

_COMMON = ("blue", "green", "red", "nir_narrow", "swir1", "swir2")


def _product(product: str) -> dict:
    key = str(product).upper()
    if key not in _PRODUCTS:
        raise ValueError("product must be 'L30' or 'S30'")
    return _PRODUCTS[key]


def resolve_common_optical_bands(product: str) -> dict[str, str]:
    """Return semantic common-band -> product-specific HLS code mapping."""
    bands = _product(product)
    by_role = {meta[0]: code for code, meta in bands.items()}
    return {role: by_role[role] for role in _COMMON}


def classify_hls_band(product: str, band_code: str) -> dict:
    """Return the documented role/range/type for one product-specific band."""
    bands = _product(product)
    code = str(band_code).upper()
    if code not in bands:
        raise ValueError(f"{code!r} is not a documented band code for {product}")
    role, low, high, measurement = bands[code]
    return {
        "product": str(product).upper(),
        "band_code": code,
        "role": role,
        "wavelength_um": (low, high),
        "measurement": measurement,
        "is_thermal": measurement == "apparent_brightness_temperature",
    }


def validate_reflectance_band_selection(product: str, band_codes) -> tuple[str, ...]:
    """Validate a selected reflectance stack and reject thermal channels."""
    bands = _product(product)
    codes = tuple(str(code).upper() for code in band_codes)
    if not codes:
        raise ValueError("at least one band must be selected")
    if len(set(codes)) != len(codes):
        raise ValueError("duplicate HLS band codes are not allowed")
    unknown = [code for code in codes if code not in bands]
    if unknown:
        raise ValueError(f"unknown {str(product).upper()} band code(s): {unknown}")
    thermal = [
        code for code in codes
        if bands[code][3] == "apparent_brightness_temperature"
    ]
    if thermal:
        raise ValueError(
            f"thermal brightness-temperature band(s) are not reflectance: {thermal}"
        )
    return codes
