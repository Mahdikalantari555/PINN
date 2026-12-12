"""
Shared helpers for scratch/local_tools — read-only, local-machine utilities.

Claim boundary: these tools are diagnostic/QC code. They never modify the zarr,
never touch production artifacts, and never write into Stage data. Generated
outputs belong under git-ignored `scratch/results/` paths.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import os
import tempfile
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Spatial reference contract verified in Research/16_Local_Zarr_QC_Report.md.
# The Zarr arrays expose only _ARRAY_DIMENSIONS (no CRS/transform), so the affine
# cannot be inferred from Zarr. Keep this explicit and fail closed on shape drift.
LOCAL_GRID_SHAPE = (100, 164)
LOCAL_TRANSFORM_AFFINE = (30.0, 0.0, 237678.54041693156, 0.0, -30.0, 3435895.7293585395)
LOCAL_GRID_CRS = "EPSG:32639"


def validate_zarr_grid(z):
    """Validate HLS array dimensions against the only available geospatial contract.

    Returns the spatial shape used by field masks. This is deliberately not an
    auto-reprojection: the local Zarr has no CRS/transform metadata to derive a
    replacement affine from.
    """
    observed = {}
    for sensor in ("L30", "S30"):
        if sensor not in z or "data" not in z[sensor] or "fmask" not in z[sensor]:
            raise ValueError(f"Zarr is missing {sensor}/data or {sensor}/fmask")
        data_shape = tuple(z[sensor]["data"].shape)
        mask_shape = tuple(z[sensor]["fmask"].shape)
        if len(data_shape) != 4:
            raise ValueError(f"{sensor}/data must have (time, band, y, x) dimensions; got {data_shape}")
        expected_mask = (data_shape[0], data_shape[2], data_shape[3])
        if mask_shape != expected_mask:
            raise ValueError(f"{sensor}/fmask shape {mask_shape} does not match {expected_mask}")
        if "time" in z[sensor]:
            time_array = z[sensor]["time"]
            # zarr 3.x Array has .shape but no __len__; plain sequences have the reverse.
            time_len = time_array.shape[0] if hasattr(time_array, "shape") else len(time_array)
            if time_len != data_shape[0]:
                raise ValueError(f"{sensor}/time length does not match data time axis")
        observed[sensor] = data_shape[-2:]
    if observed["L30"] != observed["S30"]:
        raise ValueError(f"L30/S30 spatial grid mismatch: {observed}")
    if observed["L30"] != LOCAL_GRID_SHAPE:
        raise ValueError(
            f"Zarr spatial shape {observed['L30']} differs from the audited grid "
            f"{LOCAL_GRID_SHAPE}; the Zarr has no georeferencing metadata, so refusing "
            "to apply the fixed EPSG:32639 affine"
        )
    return observed["L30"]

DEFAULT_ZARR = "/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr"
DEFAULT_ROI = "/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson"
DEFAULT_OUT = Path("scratch/results/local_run")

L30_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22", "lwir11"]
S30_BANDS = ["blue", "green", "red", "nir08", "nir08a", "rededge05", "rededge06", "rededge07", "swir16", "swir22"]
# Canonical HLS shared band names; S30 NIR maps to B8A (nir08a), not B08.
SHARED_OPTICAL = ["blue", "green", "red", "nir08", "swir16", "swir22"]


def shared_source_band(sensor, canonical_band):
    if sensor not in ("L30", "S30"):
        raise ValueError(f"unknown HLS sensor {sensor!r}")
    if not isinstance(canonical_band, str) or not canonical_band:
        raise ValueError("canonical band name must be non-empty")
    return "nir08a" if sensor == "S30" and canonical_band == "nir08" else canonical_band


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def git_sha(repo="."):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except Exception:
        return "unknown"


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def open_zarr(path):
    # Central guard for every local_tools reader that uses this shared opener.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from synthetic_piml_lab.make_stage0_fixture import reject_fixture_path
    reject_fixture_path(path)
    import zarr
    return zarr.open(str(path), mode="r")


def load_roi(path=DEFAULT_ROI):
    import geopandas as gpd
    roi = gpd.read_file(path).to_crs("EPSG:32639").sort_values("OGC_FID").reset_index(drop=True)
    return roi


def field_mask(geom, erode_m=60.0, shape=LOCAL_GRID_SHAPE, transform=LOCAL_TRANSFORM_AFFINE):
    from rasterio.features import geometry_mask
    from rasterio.transform import Affine
    return geometry_mask([geom.buffer(-float(erode_m))], transform=Affine(*transform),
                         invert=True, out_shape=shape)


def qa_invalid(fmask, include_water=True):
    inv = (
        (fmask == 255)
        | (((fmask >> 1) & 1) != 0)   # cloud
        | (((fmask >> 2) & 1) != 0)   # cloud adjacent
        | (((fmask >> 3) & 1) != 0)   # cloud shadow
        | (((fmask >> 4) & 1) != 0)   # snow/ice
    )
    if include_water:
        # Water is bit 5 in the HLS Fmask contract; snow/ice (bit 4) is always masked.
        inv |= (((fmask >> 5) & 1) != 0)
    return inv


def l30_bt_k(raw):
    # Identical conversion to cycles/local_zarr_qc.py / Research/16_
    return (raw.astype(float) / 0.0001) * 0.01 + 273.15


def safe_ratio(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(np.broadcast_shapes(num.shape, den.shape), np.nan, dtype=float)
    ok = np.abs(den) > 1e-9
    out[ok] = num[ok] / den[ok]
    return out


def savi(red, nir):
    return safe_ratio(nir - red, nir + red + 0.5) * 1.5


def evi2(red, nir):
    return 2.5 * safe_ratio(nir - red, nir + 2.4 * red + 1.0)


def ndmi(nir, swir16):
    return safe_ratio(nir - swir16, nir + swir16)


def rendvi(red, rededge06):
    return safe_ratio(rededge06 - red, rededge06 + red)


def b_from_savi(savi_v):
    return np.clip((np.asarray(savi_v, dtype=float) - 0.10) / 0.60, 0.01, 0.99)


def dt_days(times):
    times = np.asarray(times)
    return np.diff(times).astype("timedelta64[D]").astype(int)


def gap_stats(times):
    dt = dt_days(times)
    if len(dt) == 0:
        return {"n_intervals": 0, "dt_median": None, "dt_max": None, "dt_gt45_frac": None}
    return {"n_intervals": int(len(dt)), "dt_median": float(np.median(dt)),
            "dt_max": int(dt.max()), "dt_gt45_frac": float(np.mean(dt > 45))}


def atomic_write_bytes(path, writer):
    """Write a binary artifact to a sibling temporary file, then atomically replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path, text):
    payload = str(text).encode("utf-8")
    atomic_write_bytes(path, lambda stream: stream.write(payload))


def atomic_savez_compressed(path, **arrays):
    # Passing an open handle prevents NumPy from appending '.npz' to the temp name.
    import numpy as np
    atomic_write_bytes(path, lambda stream: np.savez_compressed(stream, **arrays))


def atomic_write_csv(frame, path, **kwargs):
    atomic_write_bytes(path, lambda stream: frame.to_csv(stream, **kwargs))


def write_json(path, obj):
    path = Path(path)
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    print(f"[json] {path}")


def write_text(path, text):
    path = Path(path)
    atomic_write_text(path, text)
    print(f"[md] {path}")
