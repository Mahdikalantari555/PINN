"""Read-only Stage-0 inventory for MPC/HLS/Sentinel-1 archives.

This module inventories metadata only. It never opens raster pixels, modifies files,
infers product identity from directory names, or treats unknown encodings as valid.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


KNOWN_HLS = {"hls2-l30", "hls2-s30"}
KNOWN_S1 = {"sentinel-1-rtc", "sentinel-1-grd"}


def _safe_href(value: str) -> str:
    """Remove credentials and query strings (including MPC SAS tokens)."""
    parts = urlsplit(value)
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _stac_record(path: Path, doc: dict) -> dict:
    props = doc.get("properties") or {}
    collection = doc.get("collection")
    assets = {}
    for key, asset in (doc.get("assets") or {}).items():
        href = asset.get("href")
        assets[key] = {
            "href": _safe_href(href) if isinstance(href, str) else None,
            "type": asset.get("type"),
            "roles": asset.get("roles"),
            "eo_bands": asset.get("eo:bands"),
            "raster_bands": asset.get("raster:bands"),
        }
    product_kind = (
        "HLS" if collection in KNOWN_HLS else
        "S1_RTC" if collection == "sentinel-1-rtc" else
        "S1_GRD" if collection == "sentinel-1-grd" else "UNKNOWN"
    )
    blockers = []
    if product_kind == "UNKNOWN":
        blockers.append("unrecognized_or_missing_stac_collection")
    if not doc.get("id"):
        blockers.append("missing_stac_item_id")
    if not props.get("datetime") and not (props.get("start_datetime") and props.get("end_datetime")):
        blockers.append("missing_acquisition_datetime")
    if product_kind.startswith("S1") and not any(
        key in props for key in ("sat:orbit_state", "sat:relative_orbit")
    ):
        blockers.append("sentinel1_orbit_metadata_incomplete")
    return {
        "path": str(path),
        "collection": collection,
        "product_kind": product_kind,
        "item_id": doc.get("id"),
        "datetime": props.get("datetime"),
        "platform": props.get("platform"),
        "mgrs_tile": props.get("grid:code") or props.get("s2:mgrs_tile"),
        "orbit_state": props.get("sat:orbit_state"),
        "relative_orbit": props.get("sat:relative_orbit"),
        "assets": assets,
        "blockers": blockers,
    }


def _zarr_metadata(root: Path) -> list[dict]:
    records = []
    for marker in sorted(root.rglob(".zarray")):
        meta = _read_json(marker)
        if not isinstance(meta, dict):
            records.append({"path": str(marker), "error": "invalid_zarray_json"})
            continue
        records.append({
            "path": str(marker.parent),
            "format": "zarr_v2",
            "shape": meta.get("shape"),
            "chunks": meta.get("chunks"),
            "dtype": meta.get("dtype"),
            "compressor": meta.get("compressor"),
            "filters": meta.get("filters"),
            "fill_value": meta.get("fill_value"),
            "order": meta.get("order"),
        })
    for marker in sorted(root.rglob("zarr.json")):
        meta = _read_json(marker)
        if not isinstance(meta, dict) or meta.get("node_type") != "array":
            continue
        codecs = meta.get("codecs")
        records.append({
            "path": str(marker.parent),
            "format": "zarr_v3",
            "shape": meta.get("shape"),
            "chunk_grid": meta.get("chunk_grid"),
            "data_type": meta.get("data_type"),
            "codecs": codecs,
            "fill_value": meta.get("fill_value"),
        })
    return records


def audit_archive(root: str | Path) -> dict:
    """Inventory STAC JSON and Zarr metadata; no pixel reads or writes."""
    base = Path(root).expanduser().resolve()
    if not base.exists() or not base.is_dir():
        raise ValueError(f"archive root is not an existing directory: {base}")

    stac = []
    for path in sorted(base.rglob("*.json")):
        doc = _read_json(path)
        if isinstance(doc, dict) and doc.get("type") == "Feature" and (
            "stac_version" in doc or "stac_extensions" in doc
        ):
            stac.append(_stac_record(path, doc))

    arrays = _zarr_metadata(base)
    collections = sorted({r["collection"] for r in stac if r["collection"]})
    unknown_items = sum(r["product_kind"] == "UNKNOWN" for r in stac)
    missing_assets = sum(not r["assets"] for r in stac)
    blockers = []
    if not stac:
        blockers.append("no_stac_item_json_found_product_identity_unverified")
    if unknown_items:
        blockers.append("one_or_more_unknown_stac_collections")
    if missing_assets:
        blockers.append("one_or_more_items_have_no_assets")
    if not arrays:
        blockers.append("no_zarr_array_metadata_found")
    return {
        "schema_version": "1.0",
        "archive_root": str(base),
        "read_only": True,
        "pixel_values_read": False,
        "stac_item_count": len(stac),
        "collections": collections,
        "zarr_array_count": len(arrays),
        "stac_items": stac,
        "zarr_arrays": arrays,
        "blockers": blockers,
        "status": "metadata_inventory_only" if not blockers else "incomplete_blocked",
        "limitations": [
            "No raster pixels or Zarr chunks were read; finite fractions, min/max and QA histograms are unavailable.",
            "No product identity or scale/offset is inferred from folder names.",
            "No CRS/grid alignment or 10 m to 30 m resampling validation is performed.",
            "STAC asset href query strings are removed to prevent leaking signed MPC URLs.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Stage-0 MPC archive metadata inventory")
    parser.add_argument("archive", type=Path, help="local archive directory")
    parser.add_argument("--output", type=Path, default=None, help="optional JSON report path")
    args = parser.parse_args()
    report = audit_archive(args.archive)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
