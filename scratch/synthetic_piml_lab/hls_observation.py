"""Explicit HLS L30/S30 scene adapter.

This module converts one scene's band arrays into a semantic common-NBAR
reflectance stack. It never guesses whether values have already been scaled.
It does not perform atmospheric correction, BRDF correction, resampling,
bandpass correction, or thermal-to-LST conversion.
"""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from .hls_contract import (
    classify_hls_band,
    resolve_common_optical_bands,
    validate_reflectance_band_selection,
)
from .hls_qa import decode_hls_fmask


def adapt_hls_scene(
    product: str,
    band_arrays: Mapping[str, np.ndarray],
    *,
    input_encoding: str,
    fmask: np.ndarray | None = None,
    reflectance_fill_value: int = -9999,
    thermal_fill_value: int = -9999,
    qa_options: dict | None = None,
) -> dict:
    """Adapt one HLS scene to semantic channels and explicit validity masks.

    Parameters
    ----------
    product:
        HLS product identifier: L30 or S30.
    band_arrays:
        Mapping from official HLS band code (e.g. B02, B8A) to same-grid arrays.
        Array shape can be [y, x] or [pixel, time]; all supplied arrays must
        have exactly the same shape.
    input_encoding:
        Required explicit declaration:
        - "raw_int16": official stored integer values; apply product scale.
        - "scaled": values are already physical reflectance / degrees Celsius;
          do not apply scale again.
    fmask:
        Optional same-shape HLS v2.0 Fmask array. If absent, QA is unavailable
        and clear_observation_mask equals the radiometric-validity mask.
    reflectance_fill_value / thermal_fill_value:
        Fill values for the selected source representation. For raw HLS COG
        values the documented fill is -9999. For scaled arrays, pass a fill
        value only if the archive actually preserves one; NaN is always invalid.
    qa_options:
        Optional keyword options forwarded to decode_hls_fmask.

    Notes
    -----
    Reflectance is not clipped to [0, 1]: valid surface-reflectance products
    can contain small negative or >1 values. Such values should be diagnosed,
    not silently altered. L30 thermal brightness temperature remains separate
    from the reflectance tensor and is not labelled LST.
    """
    product = str(product).upper()
    if product not in ("L30", "S30"):
        raise ValueError("product must be 'L30' or 'S30'")
    if input_encoding not in ("raw_int16", "scaled"):
        raise ValueError("input_encoding must explicitly be 'raw_int16' or 'scaled'")
    if not isinstance(band_arrays, Mapping) or not band_arrays:
        raise ValueError("band_arrays must be a non-empty mapping")

    normalized = {}
    shapes = set()
    for raw_code, values in band_arrays.items():
        code = str(raw_code).upper()
        info = classify_hls_band(product, code)
        arr = np.asarray(values)
        if arr.ndim < 1 or arr.size == 0:
            raise ValueError(f"{code} must be a non-empty array")
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{code} must be numeric")
        if input_encoding == "raw_int16":
            if arr.dtype != np.dtype("int16"):
                raise ValueError(f"{code} raw_int16 input must have dtype int16")
        else:
            if not np.issubdtype(arr.dtype, np.floating):
                raise ValueError(f"{code} scaled input must have a floating dtype")
        shapes.add(arr.shape)
        normalized[code] = (arr, info)

    if len(shapes) != 1:
        raise ValueError("all band arrays must have identical shapes")
    shape = next(iter(shapes))

    mapping = resolve_common_optical_bands(product)
    required = tuple(mapping.values())
    missing = [code for code in required if code not in normalized]
    if missing:
        raise ValueError(f"missing required common NBAR band(s): {missing}")
    validate_reflectance_band_selection(product, required, require_nbar=True)

    reflectance_layers = []
    band_valid_layers = []
    for role in mapping:
        code = mapping[role]
        arr, info = normalized[code]
        fill = reflectance_fill_value
        valid = np.isfinite(arr) & (arr != fill)
        scale = info["source_scale_factor"] if input_encoding == "raw_int16" else 1.0
        physical = arr.astype(np.float32) * np.float32(scale)
        physical = np.where(valid, physical, np.nan).astype(np.float32)
        reflectance_layers.append(physical)
        band_valid_layers.append(valid)

    reflectance = np.stack(reflectance_layers, axis=-1)
    radiometric_valid = np.logical_and.reduce(band_valid_layers)

    thermal = {}
    for code, (arr, info) in normalized.items():
        if not info["is_thermal"]:
            continue
        valid = np.isfinite(arr) & (arr != thermal_fill_value)
        scale = info["source_scale_factor"] if input_encoding == "raw_int16" else 1.0
        values = arr.astype(np.float32) * np.float32(scale)
        thermal[code] = {
            "brightness_temperature_c": np.where(valid, values, np.nan).astype(np.float32),
            "valid": valid,
            "measurement": "TOA apparent brightness temperature; not LST",
        }

    qa = None
    if fmask is not None:
        qa_arr = np.asarray(fmask)
        if qa_arr.shape != shape:
            raise ValueError("fmask shape must match optical band arrays")
        qa = decode_hls_fmask(fmask, **(qa_options or {}))
        clear = radiometric_valid & qa["clear"]
        qa_valid = qa["valid"]
    else:
        clear = radiometric_valid.copy()
        qa_valid = None

    return {
        "product": product,
        "input_encoding": input_encoding,
        "reflectance": reflectance,
        "band_roles": tuple(mapping.keys()),
        "band_codes": required,
        "radiometric_valid_mask": radiometric_valid,
        "clear_observation_mask": clear,
        "qa_available": fmask is not None,
        "qa_valid_mask": qa_valid,
        "qa": qa,
        "thermal": thermal,
        "diagnostics": {
            "valid_fraction": float(np.mean(radiometric_valid)),
            "clear_fraction": float(np.mean(clear)),
            "reflectance_out_of_unit_interval_fraction": float(
                np.mean(
                    np.any(
                        np.isfinite(reflectance)
                        & ((reflectance < 0.0) | (reflectance > 1.0)),
                        axis=-1,
                    )
                )
            ),
            "claim_boundary": (
                "HLS array adapter only; no real-scene metadata validation, "
                "resampling, atmospheric correction, BRDF correction, "
                "bandpass correction, or LST retrieval"
            ),
        },
    }
