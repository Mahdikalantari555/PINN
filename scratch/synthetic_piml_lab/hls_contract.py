"""HLS v2.0 L30/S30 band-role contract.

Band codes are product-specific. In particular, B05/B06/B07, B09/B10/B11
do NOT have identical roles in L30 and S30. This metadata-only module does
not load data, apply scale factors, or perform radiometric harmonization.
"""
from __future__ import annotations

_PRODUCTS = {
    "L30": {
        "B01": ("coastal_aerosol", 0.43, 0.45, "nbar_surface_reflectance"),
        "B02": ("blue", 0.45, 0.51, "nbar_surface_reflectance"),
        "B03": ("green", 0.53, 0.59, "nbar_surface_reflectance"),
        "B04": ("red", 0.64, 0.67, "nbar_surface_reflectance"),
        "B05": ("nir_narrow", 0.85, 0.88, "nbar_surface_reflectance"),
        "B06": ("swir1", 1.57, 1.65, "nbar_surface_reflectance"),
        "B07": ("swir2", 2.11, 2.29, "nbar_surface_reflectance"),
        "B09": ("cirrus", 1.36, 1.38, "toa_reflectance"),
        "B10": ("thermal_ir_1", 10.60, 11.19, "apparent_brightness_temperature"),
        "B11": ("thermal_ir_2", 11.50, 12.51, "apparent_brightness_temperature"),
    },
    "S30": {
        "B01": ("coastal_aerosol", 0.433, 0.453, "nbar_surface_reflectance"),
        "B02": ("blue", 0.460, 0.524, "nbar_surface_reflectance"),
        "B03": ("green", 0.543, 0.578, "nbar_surface_reflectance"),
        "B04": ("red", 0.650, 0.680, "nbar_surface_reflectance"),
        "B05": ("red_edge_1", 0.698, 0.712, "nbar_surface_reflectance"),
        "B06": ("red_edge_2", 0.734, 0.748, "nbar_surface_reflectance"),
        "B07": ("red_edge_3", 0.774, 0.794, "nbar_surface_reflectance"),
        "B08": ("nir_broad", 0.783, 0.901, "nbar_surface_reflectance"),
        "B8A": ("nir_narrow", 0.855, 0.875, "nbar_surface_reflectance"),
        "B09": ("water_vapor", 0.936, 0.956, "toa_reflectance"),
        "B10": ("cirrus", 1.359, 1.389, "toa_reflectance"),
        "B11": ("swir1", 1.570, 1.658, "nbar_surface_reflectance"),
        "B12": ("swir2", 2.108, 2.287, "nbar_surface_reflectance"),
    },
}

_COMMON = ("coastal_aerosol", "blue", "green", "red", "nir_narrow", "swir1", "swir2")

# Product-guide exceptions: L30 is the OLI reference; S30 is adjusted to OLI
# except red-edge, water-vapor and cirrus bands. Thermal/TOA layers are not NBAR.
_BRDF_ADJUSTED = {
    "L30": {"B01", "B02", "B03", "B04", "B05", "B06", "B07"},
    "S30": {"B01", "B02", "B03", "B04", "B05", "B06", "B07",
            "B08", "B8A", "B11", "B12"},
}
_BANDPASS_ADJUSTED = {
    "L30": set(),
    "S30": {"B01", "B02", "B03", "B04", "B08", "B8A", "B11", "B12"},
}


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
        "is_nbar": measurement == "nbar_surface_reflectance",
        "brdf_adjusted": code in _BRDF_ADJUSTED[str(product).upper()],
        "bandpass_adjustment_applied": code in _BANDPASS_ADJUSTED[str(product).upper()],
        "harmonization_reference": (
            "OLI" if str(product).upper() == "L30"
            or code in _BANDPASS_ADJUSTED[str(product).upper()]
            else "native"
        ),
        "source_data_type": "int16",
        "source_scale_factor": (
            0.01 if measurement == "apparent_brightness_temperature" else 0.0001
        ),
        "source_fill_value": -9999,
        "source_units": (
            "degree_Celsius" if measurement == "apparent_brightness_temperature"
            else "reflectance"
        ),
    }


def validate_reflectance_band_selection(
    product: str, band_codes, *, require_nbar: bool = True
) -> tuple[str, ...]:
    """Validate a reflectance stack; NBAR is required by default."""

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
    toa = [code for code in codes if bands[code][3] == "toa_reflectance"]
    if require_nbar and toa:
        raise ValueError(f"TOA-only band(s) are not NBAR surface reflectance: {toa}")
    return codes
