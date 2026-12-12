"""Per-pixel TokenBatch construction from the MPC HLS archive.

Fail-closed by design. This module builds the observation side of a
``radiant.data.TokenBatch`` from
``Data/mpc_clear_farms_subset_2020_2025`` (HLS L30/S30, 6 shared NBAR bands,
``fmask`` QA) plus the angle assets written by
``scratch/radiant_aux/fetch_hls_angles.py``. Weather is supplied by the caller
and must satisfy the declared unit contract; nothing is imputed, interpolated in
time, or defaulted.

Two conventions that matter scientifically and are asserted in tests:

1. **Band set.** Only the six bands shared by L30 and S30 are used
   (``blue green red nir08 swir16 swir22``). S30 red-edge bands exist for a
   subset of dates and are deliberately excluded so a single token width is
   valid for both sensors.
2. **Geometry (D-ANGLE-1).** HLS L30/S30 are NBAR: normalized to a *nadir* view
   direction. The batch therefore carries the NBAR normalization geometry
   (``view_zenith_deg = 0``, ``relative_azimuth_deg = 0``, ``sun_zenith_deg``
   from the SZA layer) so the optical operator is evaluated in the same geometry
   the product reports. The *observed* VZA/VAA/SAA are preserved in ``metadata``
   for audit and are never silently substituted. See
   ``Research/physics_registry/radiant_hls_observation_v1.md`` (open defect
   D-ANGLE-1) — this convention is a proposal awaiting the independent auditor.

No training decision, loss weight, or metric lives here; this module only builds
and validates inputs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .data import TokenBatch, validate_token_batch

#: Internal band names, in the fixed order used by ``reflectance[..., k]``.
HLS_BANDS = ("blue", "green", "red", "nir08", "swir16", "swir22")
#: HLS Fmask bits that make an optical observation unusable.
FMASK_BAD_BITS = (1, 2, 3, 4)  # cloud, adjacent-to-cloud, cloud-shadow, snow/ice; bit 0 is reserved/cirrus
FMASK_NODATA = 255
#: Sensor ids expected by ``validate_token_batch``.
SENSOR_ID = {"L30": 0, "S30": 1, "S1": 2}
PLATFORM_ID = {"landsat-8": 0, "landsat-9": 1, "sentinel-2a": 2,
               "sentinel-2b": 3, "sentinel-2c": 4}
# Canonical six-band HLS order. HLS L30 B05 is spectrally paired with
# Sentinel-2 B8A (narrow NIR), not B08 (broad NIR).
SOURCE_BANDS = {
    "L30": {name: name for name in HLS_BANDS},
    "S30": {"blue": "blue", "green": "green", "red": "red",
            "nir08": "nir08a", "swir16": "swir16", "swir22": "swir22"},
}
#: Admissible scaled surface reflectance. The lower bound is slightly negative
#: because HLS NBAR legitimately goes a little below zero over dark targets
#: (observed min -0.0023 on an S30 scene). A value outside this range is an
#: unusable observation and is masked per pixel. The range is not used to
#: reject a scene: clear-flagged SWIR values up to 1.91 occur on 7 of the 632
#: archived scenes (1-53 pixels of 19,250 each, 17 pixels inside a farm). A
#: wrong scale factor is caught separately, from the bulk of each band.
REFLECTANCE_RANGE = (-0.2, 1.5)
#: Exact weather contract required by ``validate_token_batch``.
WEATHER_KEYS = ("Rs", "Tmin", "Tmax", "Tmean", "P", "ET0", "u2")
WEATHER_UNITS = {"Rs": "MJ m-2 d-1", "Tmin": "degC", "Tmax": "degC",
                 "Tmean": "degC", "P": "mm d-1", "ET0": "mm d-1", "u2": "m s-1"}


class TokenBuildError(RuntimeError):
    """Raised when an input cannot be turned into a valid token without inventing data."""


@dataclass(frozen=True)
class SceneObservation:
    """One HLS scene on the archive grid, already QA-masked."""

    item_id: str
    date: str
    product: str
    platform_id: int
    reflectance: np.ndarray      # [H,W,6] float32, NaN where invalid
    fmask: np.ndarray            # [H,W] uint8 raw bits
    sun_zenith_deg: np.ndarray   # [H,W] float64, NaN where invalid
    observed_view_zenith_deg: np.ndarray
    observed_view_azimuth_deg: np.ndarray
    observed_sun_azimuth_deg: np.ndarray
    valid: np.ndarray            # [H,W] bool: clear AND finite reflectance AND finite SZA
    source_band_names: tuple[str, ...]


def _grid_signature(path: Path) -> tuple:
    """Return the exact raster grid contract used to reject silent resampling."""
    import rasterio

    with rasterio.open(path) as src:
        return (src.crs.to_wkt() if src.crs else None, src.transform,
                src.width, src.height)


def _read_band(path: Path) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        data = src.read(1).astype("float32")
        nodata = src.nodata
    if nodata is not None and np.isfinite(nodata):
        data = np.where(data == float(nodata), np.nan, data)
    data[~np.isfinite(data)] = np.nan
    return data


def fmask_is_clear(fmask: np.ndarray) -> np.ndarray:
    """True where cloud, adjacency, shadow or snow/ice bits are all unset."""
    raw = np.asarray(fmask).astype("uint8", copy=True)
    bad = raw == FMASK_NODATA
    for bit in FMASK_BAD_BITS:
        bad |= ((raw >> bit) & 1).astype(bool)
    return ~bad


def load_scene(scene_dir: Path, angles_dir: Path | None = None) -> SceneObservation:
    """Read one archived scene; refuse if any required input is missing."""
    scene_dir = Path(scene_dir)
    meta = json.loads((scene_dir / "MTL.json").read_text(encoding="utf-8"))
    product = str(meta["product"])
    if product not in ("L30", "S30"):
        raise TokenBuildError(f"{scene_dir.name}: unsupported product {product!r}")

    platform_name = str(meta.get("platform", "")).strip().lower().replace("_", "-")
    if platform_name not in PLATFORM_ID:
        raise TokenBuildError(f"{scene_dir.name}: unsupported/missing platform {platform_name!r}")
    if (product == "L30" and platform_name not in ("landsat-8", "landsat-9")) or (
        product == "S30" and platform_name not in ("sentinel-2a", "sentinel-2b", "sentinel-2c")
    ):
        raise TokenBuildError(f"{scene_dir.name}: product/platform mismatch {product}/{platform_name}")

    source_band_names = tuple(SOURCE_BANDS[product][name] for name in HLS_BANDS)
    bands = []
    band_paths = []
    for name in source_band_names:
        path = scene_dir / f"{name}.tif"
        if not path.exists():
            raise TokenBuildError(f"{scene_dir.name}: missing band {name}.tif")
        band_paths.append(path)
        bands.append(_read_band(path))
    reference_grid = _grid_signature(band_paths[0])
    for path in band_paths[1:]:
        if _grid_signature(path) != reference_grid:
            raise TokenBuildError(f"{scene_dir.name}: band CRS/transform/dimensions disagree at {path.name}")
    shapes = {b.shape for b in bands}
    if len(shapes) != 1:
        raise TokenBuildError(f"{scene_dir.name}: band grids disagree {shapes}")
    reflectance = np.stack(bands, axis=-1)
    lo, hi = REFLECTANCE_RANGE
    finite = np.isfinite(reflectance)
    # A wrong scale factor moves the bulk of a band, so the median of each
    # band's finite values must be a plausible surface reflectance.
    medians = [np.median(reflectance[..., k][finite[..., k]]) if finite[..., k].any() else np.nan
               for k in range(reflectance.shape[-1])]
    if any(not np.isfinite(m) or not 0 < m < 1 for m in medians):
        raise TokenBuildError(
            f"{scene_dir.name}: band median reflectance outside (0,1) "
            f"{[round(float(m), 4) for m in medians]} — check the sr_scale applied upstream")
    # Sparse out-of-range values are masked where they occur, never imputed.
    in_range = (reflectance >= lo) & (reflectance <= hi)

    fmask_path = scene_dir / "fmask.tif"
    if not fmask_path.exists():
        raise TokenBuildError(f"{scene_dir.name}: missing fmask.tif")
    import rasterio

    if _grid_signature(fmask_path) != reference_grid:
        raise TokenBuildError(f"{scene_dir.name}: fmask CRS/transform/dimensions disagree with optical bands")
    with rasterio.open(fmask_path) as src:
        fmask = src.read(1).astype("uint8")
    clear = fmask_is_clear(fmask)

    zeros = np.full(reflectance.shape[:2], np.nan)
    sza = observed_vza = observed_vaa = observed_saa = zeros
    if angles_dir is not None:
        path = Path(angles_dir) / f"{scene_dir.name}.npz"
        if not path.exists():
            raise TokenBuildError(f"{scene_dir.name}: angle asset {path} absent")
        z = np.load(path)
        sza = np.asarray(z["sun_zenith_deg"], dtype="float64")
        observed_vza = np.asarray(z["view_zenith_deg"], dtype="float64")
        observed_vaa = np.asarray(z["view_azimuth_deg"], dtype="float64")
        observed_saa = np.asarray(z["sun_azimuth_deg"], dtype="float64")
        for arr, label in ((sza, "sun_zenith"), (observed_vza, "view_zenith"),
                           (observed_vaa, "view_azimuth"), (observed_saa, "sun_azimuth")):
            if arr.shape != reflectance.shape[:2]:
                raise TokenBuildError(f"{scene_dir.name}: {label} grid mismatch")

    # Geometry is required for the optical operator; both L30 and S30 are NBAR.
    if not np.isfinite(sza).any():
        raise TokenBuildError(f"{scene_dir.name}: no finite SZA; geometry absent")
    valid = clear & finite.all(axis=-1) & in_range.all(axis=-1) & np.isfinite(sza)
    return SceneObservation(
        item_id=str(meta["item_id"]), date=str(meta["datetime"]),
        product=product, platform_id=PLATFORM_ID[platform_name],
        reflectance=reflectance, fmask=fmask,
        sun_zenith_deg=sza, observed_view_zenith_deg=observed_vza,
        observed_view_azimuth_deg=observed_vaa, observed_sun_azimuth_deg=observed_saa,
        valid=valid, source_band_names=source_band_names,
    )


def discover_scenes(archive: Path, *, products: Sequence[str] = ("L30", "S30")) -> list[Path]:
    """Scene directories in chronological order, filtered to the given products."""
    archive = Path(archive)
    wanted = {p.upper() for p in products}
    found = []
    for meta_path in archive.glob("*/[0-9]*__*/MTL.json"):
        scene = meta_path.parent
        if scene.parent.name.upper() in wanted:
            found.append(scene)
    # Chronological by the scene directory's date prefix, then by path for ties.
    return sorted(found, key=lambda p: (p.name[:10], str(p)))


def build_token_batch(
    scenes: Sequence[SceneObservation],
    *,
    weather: np.ndarray,
    weather_units: Mapping[str, str],
    start_date: str,
    pixel_rows: Sequence[int] | None = None,
    pixel_cols: Sequence[int] | None = None,
    group_ids: Sequence[str] | None = None,
    weather_provenance: Mapping[str, str] | None = None,
    day_index_offset: int = 0,
    pixels: Sequence[tuple[int, int]] | None = None,
) -> TokenBatch:
    """Assemble and validate a TokenBatch from scene observations.

    One token per scene per pixel, in the order given by ``scenes``. Weather is
    ``[D,7]`` (shared by every pixel in the batch) or ``[B,D,7]``; it is never
    imputed and its units must match ``WEATHER_UNITS`` exactly.

    Pixels are the rectangle ``pixel_rows`` x ``pixel_cols`` (or the whole
    scene), or the explicit ``(row, col)`` pairs given as ``pixels`` for an
    irregular set such as one farm. A pair without a single valid acquisition
    still raises: the caller selects pixels that have one and records how many
    were dropped.
    """
    if not scenes:
        raise TokenBuildError("no scenes supplied")
    if group_ids is None:
        raise TokenBuildError("explicit farm/block group_ids are required; pixel coordinates are not leakage groups")
    required_provenance = {"source", "manifest_sha256", "fetched_utc", "coverage_start", "coverage_end"}
    if not isinstance(weather_provenance, Mapping) or not required_provenance.issubset(weather_provenance):
        raise TokenBuildError(f"weather_provenance must include {sorted(required_provenance)}")
    digest = str(weather_provenance["manifest_sha256"])
    if len(digest) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in digest):
        raise TokenBuildError("weather_provenance manifest_sha256 must be a 64-character hex digest")
    if not all(str(weather_provenance[key]).strip() for key in ("source", "fetched_utc")):
        raise TokenBuildError("weather_provenance source and fetched_utc must be non-empty")
    weather_shape = np.asarray(weather).shape
    if len(weather_shape) not in (2, 3):
        raise TokenBuildError("weather must be [D,7] or [B,D,7]")
    try:
        coverage_start = np.datetime64(str(weather_provenance["coverage_start"]), "D")
        coverage_end = np.datetime64(str(weather_provenance["coverage_end"]), "D")
        required_start = np.datetime64(start_date, "D")
        required_end = required_start + np.timedelta64(weather_shape[-2] - 1, "D")
    except (TypeError, ValueError) as exc:
        raise TokenBuildError("weather_provenance coverage dates must be ISO dates") from exc
    if np.isnat(coverage_start) or np.isnat(coverage_end) or coverage_start > coverage_end:
        raise TokenBuildError("weather_provenance coverage interval is invalid")
    if coverage_start > required_start or coverage_end < required_end:
        raise TokenBuildError("weather_provenance does not cover the supplied daily weather grid")
    shape = scenes[0].reflectance.shape[:2]
    seen_platform_days = set()
    for scene in scenes:
        key = (int(scene.platform_id), str(scene.date)[:10])
        if key in seen_platform_days:
            raise TokenBuildError(f"duplicate same-platform same-day scene {key}; deduplicate before tokenization")
        seen_platform_days.add(key)
    for scene in scenes:
        if scene.reflectance.shape[:2] != shape:
            raise TokenBuildError("all scenes must share one raster grid")

    if pixels is not None:
        if pixel_rows is not None or pixel_cols is not None:
            raise TokenBuildError("pass either explicit pixels or pixel_rows/pixel_cols, not both")
        pairs = np.asarray(pixels, dtype=int)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.shape[0] == 0:
            raise TokenBuildError("pixels must be a non-empty [(row, col), ...] sequence")
        if len({(int(r), int(c)) for r, c in pairs}) != len(pairs):
            raise TokenBuildError("pixels contains duplicates")
        if (pairs[:, 0] < 0).any() or (pairs[:, 0] >= shape[0]).any() \
                or (pairs[:, 1] < 0).any() or (pairs[:, 1] >= shape[1]).any():
            raise TokenBuildError("pixel outside the scene grid")
        rows, cols = pairs[:, 0], pairs[:, 1]
        n_pix, pick, pixel_xy = len(pairs), lambda a: a[rows, cols], list(zip(rows.tolist(), cols.tolist()))
    else:
        rows = np.arange(shape[0]) if pixel_rows is None else np.asarray(pixel_rows)
        cols = np.arange(shape[1]) if pixel_cols is None else np.asarray(pixel_cols)
        n_pix = len(rows) * len(cols)
        pick = lambda a: a[rows][:, cols].reshape(n_pix, *a.shape[2:])  # noqa: E731
        pixel_xy = [(int(r), int(c)) for r in rows for c in cols]
    n_obs = len(scenes)

    w = np.asarray(weather, dtype="float32")
    if w.ndim == 2:
        if w.shape[1] != 7:
            raise TokenBuildError("weather must be [D,7] or [B,D,7]")
        w = np.broadcast_to(w, (n_pix,) + w.shape).copy()
    elif w.ndim == 3:
        if w.shape[0] != n_pix or w.shape[2] != 7:
            raise TokenBuildError("weather [B,D,7] does not match the pixel count")
    else:
        raise TokenBuildError("weather must be [D,7] or [B,D,7]")

    reflectance = np.empty((n_pix, n_obs, len(HLS_BANDS)), dtype="float32")
    band_mask = np.zeros_like(reflectance, dtype=bool)
    token_mask = np.zeros((n_pix, n_obs), dtype=bool)
    qa = np.empty((n_pix, n_obs, 8), dtype="uint8")
    sza_out = np.zeros((n_pix, n_obs), dtype="float32")
    obs_vza = np.zeros((n_pix, n_obs), dtype="float32")
    obs_vaa = np.zeros((n_pix, n_obs), dtype="float32")
    obs_saa = np.zeros((n_pix, n_obs), dtype="float32")
    sensor = np.zeros((n_pix, n_obs), dtype="int16")
    platform = np.zeros((n_pix, n_obs), dtype="int16")
    day = np.zeros((n_pix, n_obs), dtype="int32")
    scene_ids = np.empty((n_pix, n_obs), dtype="<U64")

    for j, scene in enumerate(scenes):
        sub = pick(scene.reflectance).reshape(n_pix, len(HLS_BANDS))
        val = pick(scene.valid).reshape(n_pix)
        reflectance[:, j, :] = np.where(val[:, None], sub, np.nan)
        band_mask[:, j, :] = val[:, None] & np.isfinite(sub)
        token_mask[:, j] = val
        bits = pick(scene.fmask).reshape(n_pix)
        for bit in range(8):
            qa[:, j, bit] = ((bits >> bit) & 1).astype("uint8")
        sza_out[:, j] = pick(scene.sun_zenith_deg).reshape(n_pix)
        obs_vza[:, j] = pick(scene.observed_view_zenith_deg).reshape(n_pix)
        obs_vaa[:, j] = pick(scene.observed_view_azimuth_deg).reshape(n_pix)
        obs_saa[:, j] = pick(scene.observed_sun_azimuth_deg).reshape(n_pix)
        sensor[:, j] = SENSOR_ID[scene.product]
        platform[:, j] = scene.platform_id
        day[:, j] = day_index_offset + np.datetime64(scene.date).astype("datetime64[D]").astype(int)

    # day_index must be an index into the weather time axis, not an epoch day.
    epoch = np.datetime64(start_date).astype("datetime64[D]").astype(int)
    day = day - epoch
    if np.any(day[token_mask] >= w.shape[1]):
        raise TokenBuildError("acquisition falls outside the supplied weather window")

    for j, scene in enumerate(scenes):
        scene_ids[:, j] = scene.item_id

    groups = list(group_ids)
    if len(groups) != n_pix:
        raise TokenBuildError("group_ids must have one entry per pixel")

    batch = TokenBatch(
        reflectance=reflectance,
        sensor_id=sensor,
        platform_id=platform,
        day_index=day,
        qa=qa,
        reflectance_mask=band_mask,
        token_mask=token_mask,
        weather=w,
        weather_mask=np.ones(w.shape, dtype=bool),
        weather_units=dict(weather_units),
        pixel_id=np.asarray([f"r{r}c{c}" for r, c in pixel_xy]),
        scene_id=scene_ids,
        # NBAR normalization geometry (D-ANGLE-1): nadir view, no relative azimuth.
        sun_zenith_deg=np.where(token_mask, sza_out, np.nan),
        view_zenith_deg=np.zeros((n_pix, n_obs), dtype="float32"),
        relative_azimuth_deg=np.zeros((n_pix, n_obs), dtype="float32"),
        group_id=np.asarray(groups),
        metadata={
            "reflectance_unit": "1",
            "geometry_convention": "nbar_nadir_normalized",
            "geometry_note": ("view_zenith_deg/relative_azimuth_deg carry the NBAR "
                              "normalization geometry, not the sensor viewing geometry; "
                              "observed angles are in observed_* below (D-ANGLE-1)"),
            "observed_view_zenith_deg": obs_vza,
            "observed_view_azimuth_deg": obs_vaa,
            "observed_sun_azimuth_deg": obs_saa,
            "bands": list(HLS_BANDS),
            "column_names": list(HLS_BANDS),
            "start_date": str(start_date),
            "product_mix": sorted({s.product for s in scenes}),
            "platform_ids": sorted({int(s.platform_id) for s in scenes}),
            "source_band_names_by_product": {
                product: list(SOURCE_BANDS[product].values()) for product in sorted({s.product for s in scenes})
            },
            "same_day_sensor_policy": "preserve cross-platform observations separately; reject duplicate same-platform/day scenes",
            "weather_provenance": dict(weather_provenance),
        },
    )
    return validate_token_batch(batch)
