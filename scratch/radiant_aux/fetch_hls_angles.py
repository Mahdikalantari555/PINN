"""Fetch HLS solar/view angle assets (SZA/SAA/VZA/VAA) for the MPC-archived scenes.

Why this exists: each scene directory in
``Data/mpc_clear_farms_subset_2020_2025`` holds the 6 shared NBAR bands and
``fmask.tif`` only.  Its ``MTL.json`` *lists* ``SZA``/``SAA``/``VZA``/``VAA`` in
``assets`` but the angles were never downloaded, and ``SUN_ELEVATION`` is
``null``.  RADIANT's optical operator refuses to run without
``sun_zenith_deg``/``view_zenith_deg``/``relative_azimuth_deg``
(``radiant/model.py:130-131``), so the geometry has to come from the official
HLS angle rasters rather than from a reconstruction.

Provenance and honesty rules enforced here:
  * the angle values come only from the signed MPC STAC asset of the *same*
    item id as the archived scene -- no interpolation, no climatology, no
    substitute;
  * the archive is read-only: outputs go to ``--out-dir`` (default
    ``scratch/radiant_aux/angles``);
  * every output records item id, collection, acquisition time, asset href,
    grid shape/transform, per-angle min/max/mean, and the source SHA-256;
  * a missing item in STAC, a missing angle asset, a nodata-only window, or an
    angle outside its physical range aborts that scene, and the manifest
    records it as ``failed`` (never silently filled).

HLS angle conventions (as documented for HLSL30/HLSS30 v2.0): integer-degree
angles with a 0.01 scale factor and 40000 as nodata.  ``SZA``/``VZA`` are
zenith angles from the local vertical; ``SAA``/``VAA`` are azimuths clockwise
from north.  ``relative_azimuth_deg = |SAA - VAA|`` folded into [0, 180].

Usage (smoke):
    PYTHONPATH=scratch/experimental_wcfm:. /path/geo/bin/python -X utf8 \
        scratch/radiant_aux/fetch_hls_angles.py --limit 3

Full run is the same command without ``--limit`` (996 scenes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ARCHIVE_DEFAULT = Path("/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025")
OUT_DEFAULT = Path("scratch/radiant_aux/angles")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
ANGLE_KEYS = ("SZA", "SAA", "VZA", "VAA")
#: (min, max) degrees accepted for each angle; outside this the scene is rejected.
ANGLE_RANGE = {"SZA": (0.0, 90.0), "VZA": (0.0, 90.0), "SAA": (0.0, 360.0), "VAA": (0.0, 360.0)}
#: HLS angle nodata, in raw integer units.
ANGLE_RAW_NODATA = 40000.0
ANGLE_SCALE = 0.01


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scene_dirs(archive: Path) -> list[Path]:
    return sorted(p.parent for p in archive.glob("*/[0-9]*__*/MTL.json"))


def item_index(item_ids, collections, bbox, *, cache_path: Path | None = None) -> dict[str, object]:
    """Build one {item_id: STAC item} map for exactly the archived item ids.

    Querying by id keeps this to a handful of requests instead of paging every
    HLS item whose tile overlaps the ROI.
    """
    if cache_path is not None and cache_path.exists():
        import pickle

        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if set(item_ids) <= set(cached):
            return cached

    from pystac_client import Client

    catalog = Client.open(STAC_URL)
    index: dict[str, object] = {}
    ids = sorted(set(item_ids))
    chunk = 50
    for start in range(0, len(ids), chunk):
        batch = ids[start:start + chunk]
        search = catalog.search(collections=list(collections), ids=batch,
                               datetime="2020-01-01T00:00:00Z/2026-01-01T00:00:00Z")
        for item in search.items():
            index[item.id] = item
        print(f"[angles]   stac ids {start + len(batch)}/{len(ids)} -> {len(index)} matched",
              flush=True)
    if cache_path is not None:
        import pickle

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as handle:
            pickle.dump(index, handle)
    return index


def decode_angle(raw, declared_nodata=None):
    """Convert HLS raw integer angle units to degrees, returning (deg, invalid)."""
    raw = np.asarray(raw, dtype="float64")
    invalid = ~np.isfinite(raw) | (raw >= ANGLE_RAW_NODATA)
    if declared_nodata is not None and np.isfinite(declared_nodata):
        invalid |= raw == float(declared_nodata)
    values = np.where(invalid, np.nan, raw * ANGLE_SCALE)
    return values, invalid


def relative_azimuth(sun_azimuth_deg, view_azimuth_deg):
    """Absolute sun-view azimuth difference folded into [0, 180] degrees."""
    saa = np.asarray(sun_azimuth_deg, dtype="float64")
    vaa = np.asarray(view_azimuth_deg, dtype="float64")
    diff = np.abs(saa - vaa) % 360.0
    return np.where(diff > 180.0, 360.0 - diff, diff)


def read_angle_on_grid(item, key, dest_shape, dest_transform, dest_crs):
    """Window-read one angle asset and resample it onto the band grid."""
    import planetary_computer
    import rasterio
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import from_bounds

    signed = planetary_computer.sign(item)
    href = signed.assets[key].href
    with rasterio.open(href) as src:
        # Destination bounds in the source CRS (identical HLS UTM grid).
        win = from_bounds(*_bounds_of(dest_transform, dest_shape), transform=src.transform)
        win = win.round_offsets(op="floor").round_lengths(op="ceil")
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if win.width <= 0 or win.height <= 0:
            raise ValueError(f"{item.id}: angle window outside the asset extent")
        band = src.read(1, window=win)
        src_transform = src.window_transform(win)
        default_nodata = src.nodata
        src_crs = src.crs
    raw = band.astype("float64")
    values, invalid = decode_angle(raw, default_nodata)
    if invalid.all():
        raise ValueError(f"{item.id}:{key} has no valid pixels in the requested window")
    # Resample onto the exact band grid, carrying a validity mask through the
    # same operation so a nodata edge cannot turn into a plausible angle.
    dest = np.full(dest_shape, np.nan, dtype="float64")
    filled = np.where(invalid, 0.0, values)
    reproject(
        source=filled, destination=dest,
        src_transform=src_transform, src_crs=src_crs,
        dst_transform=dest_transform, dst_crs=dest_crs,
        resampling=Resampling.bilinear, src_nodata=None, dst_nodata=np.nan,
    )
    mask_src = np.where(invalid, 0.0, 1.0).astype("float64")
    mask_dst = np.zeros(dest_shape, dtype="float64")
    reproject(
        source=mask_src, destination=mask_dst,
        src_transform=src_transform, src_crs=src_crs,
        dst_transform=dest_transform, dst_crs=dest_crs,
        resampling=Resampling.nearest, src_nodata=None, dst_nodata=0.0,
    )
    dest = np.where(mask_dst > 0.5, dest, np.nan)
    lo, hi = ANGLE_RANGE[key]
    if np.nanmin(dest) < lo or np.nanmax(dest) > hi:
        raise ValueError(f"{item.id}:{key} outside [{lo},{hi}]: "
                         f"{np.nanmin(dest):.3f}..{np.nanmax(dest):.3f}")
    return dest, href


def _bounds_of(transform, shape):
    from rasterio.transform import array_bounds

    return array_bounds(shape[0], shape[1], transform)


def dest_grid(scene: Path):
    """Grid of the already-archived bands (the angles must match it exactly)."""
    import rasterio

    candidates = sorted(scene.glob("*.tif"))
    candidates = [p for p in candidates if p.name.lower() != "fmask.tif"]
    if not candidates:
        raise FileNotFoundError(f"{scene}: no band tif to define the destination grid")
    with rasterio.open(candidates[0]) as src:
        return src.shape, src.transform, src.crs, candidates[0].name


def fetch_scene(scene: Path, index, out_dir: Path, *, resume: bool = False) -> dict:
    meta = json.loads((scene / "MTL.json").read_text(encoding="utf-8"))
    item_id = meta["item_id"]
    collection = meta.get("collection") or ""
    record = {"scene": str(scene), "item_id": item_id, "collection": collection,
              "datetime": meta.get("datetime"), "platform": meta.get("platform")}
    out_path = out_dir / f"{scene.name}.npz"
    if resume and out_path.exists():
        record.update(status="written", path=str(out_path),
                      sha256=sha256_file(out_path), existing=True)
        return record
    item = index.get(item_id)
    if item is None:
        record.update(status="failed", reason="item_not_found_in_stac")
        return record
    if not all(key in item.assets for key in ANGLE_KEYS):
        missing = [k for k in ANGLE_KEYS if k not in item.assets]
        record.update(status="failed", reason=f"angle_assets_absent:{missing}")
        return record
    try:
        shape, transform, crs, band_name = dest_grid(scene)
        arrays = {}
        hrefs = {}
        for key in ANGLE_KEYS:
            arr, href = read_angle_on_grid(item, key, shape, transform, crs)
            arrays[key] = arr
            hrefs[key] = href
    except Exception as exc:  # fail closed; record the reason
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        return record

    saa = arrays["SAA"]
    vaa = arrays["VAA"]
    rel = relative_azimuth(saa, vaa)
    np.savez_compressed(
        out_path,
        sun_zenith_deg=arrays["SZA"],
        view_zenith_deg=arrays["VZA"],
        relative_azimuth_deg=rel,
        sun_azimuth_deg=saa,
        view_azimuth_deg=vaa,
        valid=np.isfinite(arrays["SZA"]) & np.isfinite(arrays["VZA"]) & np.isfinite(rel),
        item_id=np.asarray(item_id),
        shape=np.asarray(shape),
        transform=np.asarray(transform, dtype="float64"),
        crs=np.asarray(str(crs)),
        band_grid=np.asarray(band_name),
        source_hrefs=np.asarray(json.dumps(hrefs)),
    )
    stats = {}
    for key in ANGLE_KEYS:
        arr = arrays[key]
        stats[key] = {"min": float(np.nanmin(arr)), "max": float(np.nanmax(arr)),
                      "mean": float(np.nanmean(arr)),
                      "valid_frac": float(np.isfinite(arr).mean())}
    record.update(
        status="written",
        path=str(out_path),
        sha256=sha256_file(out_path),
        band_grid={"file": band_name, "shape": list(shape)},
        angle_stats=stats,
        relative_azimuth={"min": float(np.nanmin(rel)), "max": float(np.nanmax(rel)),
                          "mean": float(np.nanmean(rel))},
        valid_frac_shared=float((np.isfinite(arrays["SZA"]) & np.isfinite(arrays["VZA"])
                                 & np.isfinite(rel)).mean()),
    )
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=ARCHIVE_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--limit", type=int, default=0, help="process only N scenes (smoke)")
    parser.add_argument("--products", default="L30,S30", help="comma separated L30/S30")
    parser.add_argument("--resume", action="store_true",
                        help="skip scenes whose angle NPZ already exists in --out-dir")
    args = parser.parse_args(argv)

    scenes = scene_dirs(args.archive)
    wanted = {p.strip().upper() for p in args.products.split(",") if p.strip()}
    scenes = [s for s in scenes if s.parent.name.upper() in wanted]
    if args.limit:
        scenes = scenes[: args.limit]
    if not scenes:
        print("[angles] no scenes selected", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sample = json.loads((scenes[0] / "MTL.json").read_text(encoding="utf-8"))
    metas = [json.loads((s / "MTL.json").read_text(encoding="utf-8")) for s in scenes]
    index = item_index(
        [m["item_id"] for m in metas],
        sorted({m.get("collection", "") for m in metas if m.get("collection")}),
        sample["bbox"],
        cache_path=args.out_dir / ".stac_index.pkl",
    )
    print(f"[angles] stac index size={len(index)} scenes={len(scenes)}", flush=True)

    records = []
    for i, scene in enumerate(scenes, 1):
        record = fetch_scene(scene, index, args.out_dir, resume=args.resume)
        records.append(record)
        flag = "ok " if record["status"] == "written" else "FAIL"
        print(f"[angles] {i}/{len(scenes)} {flag} {record['item_id']} "
              f"{record.get('reason', '')}", flush=True)

    written = [r for r in records if r["status"] == "written"]
    manifest = {
        "archive": str(args.archive),
        "out_dir": str(args.out_dir),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stac_collections": ["hls2-l30", "hls2-s30"],
        "angle_convention": {
            "units": "degrees",
            "raw_scale": ANGLE_SCALE,
            "raw_nodata": ANGLE_RAW_NODATA,
            "sza_vza": "zenith from local vertical",
            "saa_vaa": "azimuth clockwise from north",
            "relative_azimuth_deg": "abs(SAA-VAA) folded into [0,180]",
        },
        "n_scenes": len(records),
        "n_written": len(written),
        "n_failed": len(records) - len(written),
        "records": records,
    }
    manifest_path = args.out_dir / "angles_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[angles] written={len(written)} failed={len(records) - len(written)} "
          f"manifest={manifest_path}", flush=True)
    return 0 if written else 2


if __name__ == "__main__":
    raise SystemExit(main())
