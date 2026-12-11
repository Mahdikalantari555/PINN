#!/usr/bin/env python
"""Read-only preflight for the MPC local A1/A2 pipeline."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make the sibling scratch packages importable when invoked as a script from any cwd.
SCRATCH_ROOT = Path(__file__).resolve().parents[1]
if str(SCRATCH_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRATCH_ROOT))

PRODUCTS = ("L30", "S30", "S1")
WEATHER_PASSES = ("archive_era5", "archive_era5_land", "archive_ecmwf_ifs", "previous_runs_ecmwf_ifs")


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _scene_inventory(root):
    result = {}
    for product in PRODUCTS:
        folder = root / product
        if not folder.is_dir():
            raise ValueError(f"ARCHIVE_PRODUCT_MISSING: required directory not found: {folder}")
        scenes = sorted(p for p in folder.iterdir() if p.is_dir())
        dates = []
        for scene in scenes:
            token = scene.name[:10]
            try:
                datetime.strptime(token, "%Y-%m-%d")
            except ValueError as exc:
                raise ValueError(f"ARCHIVE_SCENE_DATE_INVALID: {scene.name}") from exc
            dates.append(token)
        result[product] = {
            "scene_count": len(scenes), "date_min": min(dates) if dates else None,
            "date_max": max(dates) if dates else None, "unique_dates": len(set(dates)),
        }
        if not scenes:
            raise ValueError(f"ARCHIVE_PRODUCT_EMPTY: no scene directories under {folder}")
    return result


def _validate_roi(path, expected_fields):
    import geopandas as gpd
    roi = gpd.read_file(path)
    if roi.empty:
        raise ValueError("ROI_EMPTY: GeoJSON contains no features")
    if roi.crs is None:
        raise ValueError("ROI_CRS_MISSING: ROI has no declared CRS")
    if "OGC_FID" not in roi.columns:
        raise ValueError("ROI_FIELD_ID_MISSING: expected OGC_FID column")
    ids = roi["OGC_FID"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("ROI_FIELD_ID_INVALID: OGC_FID contains null or duplicate IDs")
    if len(roi) != expected_fields:
        raise ValueError(f"ROI_FIELD_COUNT_MISMATCH: expected {expected_fields}, found {len(roi)}")
    if roi.geometry.isna().any() or roi.geometry.is_empty.any() or (~roi.geometry.is_valid).any():
        raise ValueError("ROI_GEOMETRY_INVALID: null, empty or invalid geometry found")
    return {
        "feature_count": int(len(roi)), "crs": str(roi.crs),
        "field_ids": [int(v) for v in ids.tolist()],
        "geometry_types": sorted({str(v) for v in roi.geometry.geom_type.unique()}),
        "field_area_m2": [float(v) for v in roi.to_crs("EPSG:32639").geometry.area.tolist()],
    }


def _available_memory_bytes():
    try:
        return int(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
    except (ValueError, OSError, AttributeError):
        try:
            import psutil
            return int(psutil.virtual_memory().available)
        except ImportError:
            return None


def _resource_estimate(roi_info, zarr_info, output_root):
    max_field_pixels = max(int(area / 900.0) for area in roi_info['field_area_m2'])
    max_dates = sum(zarr_info[sensor]['time_count'] for sensor in ('L30', 'S30'))
    estimated_peak_ram = int(max_field_pixels * max_dates * 64 * 2)
    total_pixels = sum(int(area / 900.0) for area in roi_info['field_area_m2'])
    estimated_output = int(total_pixels * max_dates * 40 * 1.5)
    usage = shutil.disk_usage(output_root)
    available_ram = _available_memory_bytes()
    warnings = []
    if available_ram is not None and estimated_peak_ram > available_ram * 0.70:
        warnings.append('ESTIMATED_PEAK_RAM_EXCEEDS_70_PERCENT_AVAILABLE')
    if usage.free < estimated_output * 1.5 + (2 << 30):
        warnings.append('FREE_DISK_BELOW_ESTIMATED_OUTPUT_PLUS_2_GB_MARGIN')
    return {'output_root': str(output_root.resolve()), 'free_disk_bytes': int(usage.free),
            'available_ram_bytes': available_ram, 'max_field_pixels_estimate': max_field_pixels,
            'max_sensor_dates': max_dates, 'estimated_peak_ram_bytes': estimated_peak_ram,
            'estimated_output_bytes': estimated_output, 'warnings': warnings}

def run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields, output_root=Path('scratch/results')):
    from local_tools.common import open_zarr, validate_zarr_grid, sha256_file, git_sha
    from local_tools.stage1_tensor import verify_fetch_manifests
    from local_tools.run_local_pipeline import validate_stage0_report
    from synthetic_piml_lab.stage0_pixel_audit import audit

    for label, path in (("archive", archive), ("zarr", zarr_path), ("ROI", roi_path), ("weather", weather_dir)):
        if not path.exists():
            raise FileNotFoundError(f"INPUT_MISSING: {label}: {path}")
    if not archive.is_dir() or not zarr_path.is_dir() or not weather_dir.is_dir():
        raise ValueError("INPUT_TYPE_INVALID: archive, Zarr and weather must be directories")
    if not roi_path.is_file():
        raise ValueError(f"ROI_FILE_MISSING: {roi_path}")

    inventory = _scene_inventory(archive)
    roi_info = _validate_roi(roi_path, expected_fields)
    z = open_zarr(zarr_path)
    grid_shape = validate_zarr_grid(z)
    zarr_info = {}
    for sensor in ("L30", "S30"):
        group = z[sensor]
        for key in ("data", "fmask", "time"):
            if key not in group:
                raise ValueError(f"ZARR_ARRAY_MISSING: {sensor}/{key}")
        data_shape = tuple(int(v) for v in group["data"].shape)
        fmask_shape = tuple(int(v) for v in group["fmask"].shape)
        time_values = group["time"][:]
        try:
            time_axis = __import__("numpy").asarray(time_values).astype("datetime64[D]")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ZARR_TIME_INVALID: {sensor} time axis is not parseable") from exc
        if len(time_axis) == 0 or __import__("numpy").isnat(time_axis).any():
            raise ValueError(f"ZARR_TIME_INVALID: {sensor} time axis is empty or contains NaT")
        if __import__("numpy").any(__import__("numpy").diff(time_axis).astype("timedelta64[D]").astype(int) <= 0):
            raise ValueError(f"ZARR_TIME_ORDER_INVALID: {sensor} time axis must be strictly increasing and unique")
        minimum_bands = 7 if sensor == "L30" else 10
        if len(data_shape) != 4 or data_shape[1] < minimum_bands:
            raise ValueError(f"ZARR_DATA_SHAPE_INVALID: {sensor} expected [time,band,y,x] with >= {minimum_bands} bands")
        if len(fmask_shape) != 3 or data_shape[0] != len(time_axis) or fmask_shape[0] != len(time_axis):
            raise ValueError(f"ZARR_TIME_SHAPE_MISMATCH: {sensor} data/Fmask/time axes disagree")
        if data_shape[-2:] != fmask_shape[-2:]:
            raise ValueError(f"ZARR_FMASK_GRID_MISMATCH: {sensor} data and Fmask grids differ")
        zarr_info[sensor] = {
            "data_shape": list(data_shape), "fmask_shape": list(fmask_shape),
            "time_count": int(len(time_axis)), "date_min": str(time_axis[0]),
            "date_max": str(time_axis[-1]),
        }

    stage0 = audit(archive, zarr_path)
    validate_stage0_report(stage0)
    try:
        weather = verify_fetch_manifests(weather_dir, expected_fields=expected_fields)
    except SystemExit as exc:
        raise ValueError(f"STAGE1_MANIFEST_INVALID: {exc}") from exc
    if set(weather) != set(roi_info["field_ids"]):
        raise ValueError("WEATHER_ROI_FIELD_MISMATCH: weather and ROI field IDs differ")

    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    resources = _resource_estimate(roi_info, zarr_info, output_root)
    return {
        "status": "preflight_passed", "read_only": True,
        "created_utc": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(),
        "python": sys.version,
        "packages": {name: _version(name) for name in
                     ("numpy", "zarr", "rasterio", "geopandas", "shapely", "pandas", "scipy")},
        "inputs": {
            "archive": str(archive.resolve()), "zarr": str(zarr_path.resolve()),
            "roi": str(roi_path.resolve()), "roi_sha256": sha256_file(roi_path),
            "weather_dir": str(weather_dir.resolve()),
            "weather_manifest_sha256": {
                name: sha256_file(weather_dir / f"{name}_batch_manifest.json") for name in WEATHER_PASSES
            },
        },
        "expected_fields": expected_fields, "roi": roi_info, "archive": inventory,
        "zarr": {"grid_shape": list(grid_shape), "sensors": zarr_info},
        "stage0": {
            "read_only": stage0.get("read_only"), "products": stage0.get("products", {}),
            "zarr_verbatim_check": stage0.get("zarr_verbatim_check", {}),
        },
        "stage1_fields_verified": len(weather), "resources": resources,
        "warnings": [
            "Preflight success is an input-contract result, not A2 scientific acceptance.",
            "WISE/AGDD anchor and held-out score coverage are assessed only after the pipeline run.",
            *resources["warnings"],
        ],
    }


def _write_report_atomic(report_path, payload):
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_name(report_path.name + ".tmp")
    try:
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(report_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_report_destination(report_path, inputs):
    resolved = report_path.expanduser().resolve()
    for source in inputs:
        source = source.expanduser().resolve()
        if source == resolved or source in resolved.parents:
            raise ValueError(f"REPORT_PATH_OVERLAPS_INPUT: report must be outside source inputs: {source}")
    return resolved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--zarr", required=True)
    parser.add_argument("--roi", required=True)
    parser.add_argument("--weather-dir", required=True)
    parser.add_argument("--expected-fields", type=int, default=32)
    parser.add_argument("--report", help="Optional JSON report path outside all source input roots.")
    parser.add_argument("--output-root", default="scratch/results",
                        help="Filesystem location for the upcoming run; used for free-disk diagnostics.")
    args = parser.parse_args(argv)

    archive = Path(args.archive).expanduser().resolve()
    zarr_path = Path(args.zarr).expanduser().resolve()
    roi_path = Path(args.roi).expanduser().resolve()
    weather_dir = Path(args.weather_dir).expanduser().resolve()
    report_path = None
    try:
        if args.expected_fields < 1:
            raise ValueError("EXPECTED_FIELDS_INVALID: must be >= 1")
        if args.report:
            report_path = _validate_report_destination(
                Path(args.report), (archive, zarr_path, roi_path, weather_dir)
            )
        output_root = Path(args.output_root).expanduser().resolve()
        if any(source == output_root or source in output_root.parents or output_root in source.parents
               for source in (archive, zarr_path, roi_path, weather_dir)):
            raise ValueError("OUTPUT_ROOT_OVERLAPS_INPUT: choose a separate output filesystem path")
        result = run_preflight(archive, zarr_path, roi_path, weather_dir, args.expected_fields, output_root)
        payload = json.dumps(result, indent=2, ensure_ascii=False, default=str)
        if report_path:
            _write_report_atomic(report_path, payload)
        print(payload)
        return 0
    except Exception as exc:
        blocked = {
            "status": "preflight_blocked",
            "read_only": True,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "inputs": {
                "archive": str(archive), "zarr": str(zarr_path),
                "roi": str(roi_path), "weather_dir": str(weather_dir),
            },
        }
        payload = json.dumps(blocked, indent=2, ensure_ascii=False)
        if report_path:
            try:
                _write_report_atomic(report_path, payload)
            except Exception as report_exc:
                print(f"[PREFLIGHT_REPORT_WRITE_FAILED] {type(report_exc).__name__}: {report_exc}", file=sys.stderr)
        print(payload, file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
