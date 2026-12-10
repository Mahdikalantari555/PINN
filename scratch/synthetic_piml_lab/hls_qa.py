"""HLS v2.0 Fmask QA decoder.

Decodes the uint8 bit-packed QA layer used by both HLS L30 and S30.
Accepts float arrays only to support the repository's float32-stored Zarr QA;
values are validated as exact integers before conversion. This module does
not read real data or perform any sensor/radiometric processing.
"""
from __future__ import annotations

import numpy as np


def decode_hls_fmask(
    fmask,
    *,
    nodata_value: int = 255,
    mask_adjacent: bool = True,
    mask_snow: bool = True,
    mask_water: bool = False,
    max_aerosol_level: int | None = 2,
) -> dict:
    """Decode HLS v2.0 Fmask and produce an explicit clear-observation mask.

    Bit layout (least-significant bit first):
      bit 0: reserved/unused cirrus flag
      bit 1: cloud
      bit 2: adjacent to cloud/shadow
      bit 3: cloud shadow
      bit 4: snow/ice
      bit 5: water
      bits 6-7: AOT code (00 climatology, 10 low, 01 medium, 11 high)

    Water is reported but not masked by default, so potentially meaningful
    agricultural surface-water observations are not silently discarded.
    Adjacent cloud/shadow is masked by default because it is a contamination
    buffer. AOT levels above max_aerosol_level are masked when not None.
    """
    raw = np.asarray(fmask)
    if raw.size == 0:
        raise ValueError("fmask must be a non-empty array")
    if not np.issubdtype(raw.dtype, np.number):
        raise ValueError("fmask must be numeric")
    if np.any(~np.isfinite(raw)):
        raise ValueError("fmask contains non-finite values")
    if np.any(raw < 0) or np.any(raw > 255):
        raise ValueError("fmask values must be in [0, 255]")
    if np.any(raw != np.floor(raw)):
        raise ValueError("fmask values must be exact integers")
    if not isinstance(nodata_value, (int, np.integer)) or not 0 <= nodata_value <= 255:
        raise ValueError("nodata_value must be an integer in [0, 255]")
    if max_aerosol_level is not None and (
        not isinstance(max_aerosol_level, (int, np.integer))
        or not 0 <= max_aerosol_level <= 3
    ):
        raise ValueError("max_aerosol_level must be None or an integer in [0, 3]")

    qa = raw.astype(np.uint8, copy=False)
    nodata = qa == np.uint8(nodata_value)
    valid = ~nodata

    def bit(mask: int) -> np.ndarray:
        return valid & ((qa & np.uint8(mask)) != 0)

    cirrus_reserved = bit(1 << 0)
    cloud = bit(1 << 1)
    adjacent = bit(1 << 2)
    shadow = bit(1 << 3)
    snow = bit(1 << 4)
    water = bit(1 << 5)
    # HLS v2.0 encodes AOT as a categorical two-bit field, not an
    # ordinal binary integer: 00=climatology, 10=low, 01=medium, 11=high.
    aerosol_code = ((qa >> np.uint8(6)) & np.uint8(3)).astype(np.int8)
    aerosol_rank = np.choose(
        aerosol_code, np.asarray([0, 2, 1, 3], dtype=np.int8)
    )
    aerosol_rank = np.where(valid, aerosol_rank, -1).astype(np.int8)
    aerosol_code = np.where(valid, aerosol_code, -1).astype(np.int8)

    contaminated = cloud | shadow
    if mask_adjacent:
        contaminated |= adjacent
    if mask_snow:
        contaminated |= snow
    if mask_water:
        contaminated |= water
    if max_aerosol_level is not None:
        contaminated |= valid & (aerosol_rank > max_aerosol_level)

    clear = valid & ~contaminated
    aerosol_label = np.full(qa.shape, None, dtype=object)
    aerosol_names = ("climatology", "medium", "low", "high")
    for code, name in enumerate(aerosol_names):
        aerosol_label[valid & (aerosol_code == code)] = name

    return {
        "valid": valid,
        "nodata": nodata,
        "clear": clear,
        "cirrus_reserved": cirrus_reserved,
        "cloud": cloud,
        "adjacent_cloud_shadow": adjacent,
        "cloud_shadow": shadow,
        "snow_ice": snow,
        "water": water,
        "aerosol_level": aerosol_rank,
        "aerosol_code": aerosol_code,
        "aerosol_label": aerosol_label,
        "claim_boundary": (
            "HLS v2.0 QA bit decoder only; not a cloud-detection algorithm, "
            "not atmospheric correction, and not validation of the input product"
        ),
    }
