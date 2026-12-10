"""Read-only pixel-level Stage-0 audit for the local MPC HLS / Sentinel-1 archive.

Complements ``archive_audit.py`` (metadata only) by opening raster pixels: grid,
nodata, physical ranges, Fmask decoding and the thermal-band unit chain. It never
writes into the archive and never infers a product contract from folder names.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio

# HLS v2.0 Fmask / QA bit layout (NASA/USGS HLS Product User Guide v2.0, §QA).
# bit 0 reserved, 1 cloud, 2 cloud/shadow adjacency, 3 shadow, 4 snow/ice,
# 5 water, 6-7 AOT code. AOT codes are NOT ordinal: 01 = medium, 10 = low.
FMASK_FLAGS = {1: "cloud", 2: "adj_cloud_shadow", 3: "shadow", 4: "snow_ice", 5: "water"}
AOT_CODE = {0: "00_climatology", 2: "10_low", 1: "01_medium", 3: "11_high"}
AOT_SEVERITY = {0: 0, 2: 1, 1: 2, 3: 3}

HLS_THERMAL_SCALE_C = 0.01  # L30 B10: DN * 0.01 = TOA brightness temperature [degC]
HLS_REFLECTANCE_SCALE = 1e-4


def decode_fmask(values: np.ndarray, nodata: int = 255) -> dict:
    """Return flag/AOT occupancy fractions for an Fmask array."""
    v = np.asarray(values)
    valid = v[v != nodata].astype("uint8")
    if valid.size == 0:
        return {"n_valid": 0, "values": [], "flags_pct": {}, "aot_code_pct": {}}
    flags = {name: 100.0 * float(((valid >> bit) & 1).sum()) / valid.size
             for bit, name in FMASK_FLAGS.items()}
    codes = collections.Counter(((valid >> 6) & 3).tolist())
    return {
        "n_valid": int(valid.size),
        "values": sorted({int(x) for x in np.unique(valid)}),
        "n_distinct_values": int(np.unique(valid).size),
        "flags_pct": flags,
        "aot_code_pct": {AOT_CODE[c]: 100.0 * n / valid.size for c, n in sorted(codes.items())},
        "aot_severity_pct": {
            name: 100.0 * sum(n for c, n in codes.items() if AOT_SEVERITY[c] == sev) / valid.size
            for sev, name in ((0, "climatology"), (1, "low"), (2, "medium"), (3, "high"))
        },
    }


def thermal_celsius(stored: np.ndarray) -> np.ndarray:
    """Archive stores every band as DN*1e-4; L30 lwir11 DN*0.01 is degC."""
    return np.asarray(stored, dtype="float64") / HLS_REFLECTANCE_SCALE * HLS_THERMAL_SCALE_C


def _scene_dirs(root: Path, product: str) -> list[Path]:
    return sorted(p for p in (root / product).glob("*") if p.is_dir())


def audit_product(root: Path, product: str) -> dict:
    dirs = _scene_dirs(root, product)
    tifs: collections.Counter = collections.Counter()
    shapes: collections.Counter = collections.Counter()
    pixels: collections.Counter = collections.Counter()
    origins: collections.Counter = collections.Counter()
    scene_grid_mismatches = 0
    scene_crs_mismatches = 0
    band_grid_signatures: collections.Counter = collections.Counter()
    dtypes: collections.Counter = collections.Counter()
    nodatas: collections.Counter = collections.Counter()
    ranges: dict[str, dict] = {}
    fmask_acc = collections.Counter()
    fmask_values: set[int] = set()
    fmask_valid = 0
    aot_acc = collections.Counter()
    nan_px = 0
    inf_px = 0
    zero_px = 0
    thermal_store: dict[str, float] = {}
    has_fmask = False

    for d in dirs:
        bands = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".tif"))
        tifs[tuple(b for b in bands if b != "fmask")] += 1
        scene_grid = None
        for b in bands:
            path = d / f"{b}.tif"
            with rasterio.open(path) as ds:
                a = ds.read(1)
                valid_mask = ds.read_masks(1) > 0
                signature = (ds.crs.to_string() if ds.crs else None, tuple(round(v, 6) for v in ds.transform[:6]), ds.width, ds.height)
                band_grid_signatures[signature] += 1
                if scene_grid is None:
                    scene_grid = signature
                    origins[signature[1]] += 1
                else:
                    if signature[1:] != scene_grid[1:]:
                        scene_grid_mismatches += 1
                    if signature[0] != scene_grid[0]:
                        scene_crs_mismatches += 1
                shapes[ds.shape] += 1
                dtypes[str(a.dtype)] += 1
                nodatas[str(ds.nodata)] += 1
            finite_mask = np.isfinite(a) if a.dtype.kind in "fc" else np.ones(a.shape, dtype=bool)
            valid_mask &= finite_mask
            nan_px += int(np.isnan(a).sum()) if a.dtype.kind == "f" else 0
            inf_px += int(np.isinf(a).sum()) if a.dtype.kind == "f" else 0
            zero_px += int(((a == 0) & valid_mask).sum())
            if b == "fmask":
                has_fmask = True
                valid_mask &= a != 255
                v = a[valid_mask].astype("uint8")
                fmask_valid += v.size
                fmask_values.update(int(x) for x in np.unique(v))
                for bit in FMASK_FLAGS:
                    fmask_acc[bit] += int(((v >> bit) & 1).sum())
                aot_acc.update(((v >> 6) & 3).tolist())
                continue
            ac = a[valid_mask].astype("float64")
            if ac.size == 0:
                continue
            r = ranges.setdefault(b, {"min": float("inf"), "max": -float("inf"),
                                      "sum": 0.0, "n": 0, "neg_px": 0, "gt1_px": 0})
            r["min"] = min(r["min"], float(ac.min()))
            r["max"] = max(r["max"], float(ac.max()))
            r["sum"] += float(ac.sum())
            r["n"] += int(ac.size)
            r["neg_px"] += int((ac < 0).sum())
            r["gt1_px"] += int((ac > 1).sum())
            if b == "lwir11":
                c = thermal_celsius(ac)
                t = thermal_store.setdefault(
                    "celsius", {"min": float("inf"), "max": -float("inf"), "sum": 0.0, "n": 0})
                t["min"] = min(t["min"], float(c.min()))
                t["max"] = max(t["max"], float(c.max()))
                t["sum"] += float(c.sum())
                t["n"] += int(c.size)
                t.setdefault("dn_roundtrip_max_abs_err", 0.0)
                dn = ac / HLS_REFLECTANCE_SCALE
                t["dn_roundtrip_max_abs_err"] = max(
                    t["dn_roundtrip_max_abs_err"], float(np.abs(dn - np.round(dn)).max()))
                t.setdefault("monthly", collections.defaultdict(lambda: [0.0, 0]))
                mon = t["monthly"][d.name[5:7]]
                mon[0] += float(c.mean())
                mon[1] += 1

    out = {
        "product": product,
        "n_scene_dirs": len(dirs),
        "date_range": [dirs[0].name[:10], dirs[-1].name[:10]] if dirs else None,        "band_sets": [{"bands": list(k), "n_scenes": v} for k, v in tifs.items()],
        "shapes": {str(k): v for k, v in shapes.items()},
        "dtypes": dict(dtypes),
        "nodata": dict(nodatas),
        "n_distinct_transforms": len(origins),
        "transforms": [{"transform": list(k), "pixel_m": k[0], "n_scenes": v}
                       for k, v in origins.most_common()],
        "grid_contract": {
            "n_distinct_band_grid_signatures": len(band_grid_signatures),
            "n_scene_band_grid_mismatches": scene_grid_mismatches,
            "n_scene_band_crs_mismatches": scene_crs_mismatches,
            "band_grid_signatures": [{"crs": k[0], "transform": list(k[1]), "width": k[2], "height": k[3], "n_bands": v} for k, v in band_grid_signatures.most_common()],
        },
        "nan_px_total": nan_px,
        "inf_px_total": inf_px,
        "zero_px_total": zero_px,
        "valid_pixel_policy": "Rasterio dataset mask/nodata plus finite-value mask; Fmask fill 255 excluded.",
        "band_ranges": {
            b: {**{k: r[k] for k in ("min", "max", "neg_px", "gt1_px")},
                "mean": r["sum"] / r["n"], "n_px": r["n"]}
            for b, r in sorted(ranges.items())
        },
    }
    if has_fmask:
        out["fmask"] = {
            "n_valid_px": fmask_valid,
            "values": sorted(fmask_values),
            "flags_pct": {name: 100.0 * fmask_acc[bit] / fmask_valid
                          for bit, name in FMASK_FLAGS.items()} if fmask_valid else {},
            "aot_code_pct": {AOT_CODE[c]: 100.0 * n / fmask_valid for c, n in sorted(aot_acc.items())},
        }
    if "celsius" in thermal_store:
        t = thermal_store["celsius"]
        out["lwir11"] = {
            "stored_mean": out["band_ranges"]["lwir11"]["mean"],
            "celsius_min": t["min"],
            "celsius_max": t["max"],
            "celsius_mean": t["sum"] / t["n"],
            "kelvin_min": t["min"] + 273.15,
            "kelvin_max": t["max"] + 273.15,
            "dn_roundtrip_max_abs_err": t["dn_roundtrip_max_abs_err"],
            "monthly_mean_celsius": {m: {"mean": s / n, "n_scenes": n}
                                     for m, (s, n) in sorted(t["monthly"].items())},
        }
        r = ranges["lwir11"]
        out["lwir11"]["dn_min"] = r["min"] / HLS_REFLECTANCE_SCALE
        out["lwir11"]["dn_max"] = r["max"] / HLS_REFLECTANCE_SCALE
    if product == "S1" and dirs:
        passes = collections.Counter()
        for d in dirs:
            meta = d / "MTL.json"
            if not meta.is_file():
                continue
            try:
                doc = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            passes[(doc.get("orbit_state"), doc.get("relative_orbit"))] += 1
        out["orbit_pass"] = {f"{k[0]}_rel{k[1]}": v for k, v in sorted(passes.items(), key=str)}
        radiometry = collections.Counter()
        radiometry_complete = 0
        radiometry_missing = 0
        for d in dirs:
            try:
                doc = json.loads((d / "MTL.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                radiometry_missing += 1
                continue
            contract = doc.get("radiometry")
            if not isinstance(contract, dict):
                radiometry_missing += 1
                continue
            measure, scale = contract.get("measure"), contract.get("scale")
            nodata, output_nodata = contract.get("provider_nodata"), contract.get("output_nodata")
            if measure is None or scale is None:
                radiometry_missing += 1
            else:
                radiometry_complete += 1
            radiometry[(str(measure), str(scale), str(nodata), str(output_nodata))] += 1
        out["radiometry_metadata"] = {
            "n_scenes_with_complete_measure_and_scale": radiometry_complete,
            "n_scenes_missing_measure_or_scale": radiometry_missing,
            "declared_contracts": [
                {"measure": k[0], "scale": k[1], "provider_nodata": k[2],
                 "output_nodata": k[3], "n_scenes": v}
                for k, v in radiometry.most_common()
            ],
            "interpretation": "metadata declarations only; pixel values are not converted or used to infer units",
        }
        days = sorted({d.name[:10] for d in dirs})
        gaps = np.diff(np.array(days, dtype="datetime64[D]").astype(int))
        out["revisit_days"] = {"median": int(np.median(gaps)), "min": int(gaps.min()),
                               "max": int(gaps.max())} if gaps.size else None
    return out


def audit_manifest(root: Path) -> dict:
    import csv
    path = root / "manifest.csv"
    if not path.is_file():
        return {"present": False}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by_product = collections.Counter(r["product"] for r in rows)
    unresolved = 0
    for row in rows:
        raw = str(row.get("scene_dir", "")).strip()
        candidates = []
        if raw:
            raw_path = Path(raw).expanduser()
            candidates.append(raw_path if raw_path.is_absolute() else root / raw_path)
            normalized = raw.replace(chr(92), "/")
            marker = "Data/Processed/satellite/"
            if marker in normalized:
                candidates.append(root / normalized.split(marker, 1)[1])
            if row.get("product"):
                candidates.append(root / row["product"] / Path(raw).name)
        if not any(candidate.resolve(strict=False).is_dir() for candidate in candidates):
            unresolved += 1
    dup = sum(1 for _, n in collections.Counter((r["product"], r["date"]) for r in rows).items() if n > 1)
    return {
        "present": True,
        "n_rows": len(rows),
        "by_product": dict(by_product),
        "n_duplicate_product_date": dup,
        "n_unresolved_scene_dir": unresolved,
        "skipped_flag": dict(collections.Counter(r["skipped"] for r in rows)),
        "cloud_limit_values": sorted({r.get("cloud_limit", "") for r in rows}),
        "date_range": ([min(r["date"] for r in rows), max(r["date"] for r in rows)] if rows else None),
    }


def _boolean_scene_flag(values: np.ndarray) -> np.ndarray:
    """Interpret bool or 0/1 flags correctly; NaN means unavailable/false."""
    raw = np.asarray(values)
    if raw.dtype.kind == "b":
        return raw.astype(bool, copy=False)
    if raw.dtype.kind in "iuf":
        return np.isfinite(raw) & (raw != 0)
    raise ValueError(f"unsupported scene-flag dtype: {raw.dtype}")


def audit_zarr_verbatim(root: Path, zarr_path: Path) -> dict:
    """Compare every Stage-0 HLS time slice with its uniquely matched source raster."""
    import xarray as xr

    result: dict = {"zarr": str(zarr_path), "comparison_scope": "all_time_slices_and_all_declared_bands"}
    for group in ("L30", "S30"):
        try:
            ds = xr.open_zarr(str(zarr_path), group=group, consolidated=False)
        except Exception as exc:  # noqa: BLE001
            result[group] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        try:
            win = ds.attrs.get("grid", {}).get("window", {})
            sl = (
                slice(win.get("row0", 0), win.get("row1")),
                slice(win.get("col0", 0), win.get("col1")),
            )
            if "resampled_to_grid" in ds:
                resampled_flag = _boolean_scene_flag(ds["resampled_to_grid"].values)
            else:
                resampled_flag = np.zeros(int(ds.sizes["time"]), dtype=bool)
            source_dirs = _scene_dirs(root, group)
            checks = []
            for i in range(int(ds.sizes["time"])):
                day = str(ds.time.values[i])[:10]
                candidates = [d for d in source_dirs if d.name.startswith(day)]
                if len(candidates) != 1:
                    checks.append({
                        "date": day,
                        "status": "missing_source" if not candidates else "ambiguous_source",
                        "n_source_candidates": len(candidates),
                    })
                    continue
                source_dir = candidates[0]
                diffs = total = 0
                dmax = 0.0
                band_checks = []
                for j, band_value in enumerate(ds.bands.values):
                    band = str(band_value)
                    source_path = source_dir / f"{band}.tif"
                    if not source_path.is_file():
                        band_checks.append({"band": band, "status": "missing_source_band"})
                        continue
                    with rasterio.open(source_path) as source:
                        source_array = source.read(1, window=None)[sl]
                    zarr_array = np.asarray(ds["data"].isel(time=i, band=j).values)
                    if source_array.shape != zarr_array.shape:
                        band_checks.append({
                            "band": band, "status": "shape_mismatch",
                            "source_shape": list(source_array.shape),
                            "zarr_shape": list(zarr_array.shape),
                        })
                        continue
                    equal = (source_array == zarr_array) | (
                        np.isnan(source_array) & np.isnan(zarr_array)
                    ) if source_array.dtype.kind in "fc" and zarr_array.dtype.kind in "fc" else (
                        source_array == zarr_array
                    )
                    n_diff = int((~equal).sum())
                    n_total = int(equal.size)
                    diffs += n_diff
                    total += n_total
                    if n_total:
                        delta = np.abs(source_array.astype("float64") - zarr_array.astype("float64"))
                        finite_delta = delta[np.isfinite(delta)]
                        if finite_delta.size:
                            dmax = max(dmax, float(finite_delta.max()))
                    band_checks.append({
                        "band": band, "status": "compared",
                        "n_diff_px": n_diff, "n_total_px": n_total,
                        "diff_pct": 100.0 * n_diff / n_total if n_total else None,
                    })
                checks.append({
                    "date": day,
                    "source_scene": source_dir.name,
                    "pixel_m": round(float(ds["scene_res"].values[i]), 4) if "scene_res" in ds else None,
                    "resampled": bool(resampled_flag[i]),
                    "n_diff_px": diffs, "n_total_px": total,
                    "diff_pct": 100.0 * diffs / total if total else None,
                    "max_abs_diff": dmax,
                    "bands": band_checks,
                })
            result[group] = {
                "n_time_slices": int(ds.sizes["time"]),
                "n_compared": sum(x.get("n_total_px", 0) > 0 for x in checks),
                "n_missing_or_ambiguous_source": sum(x.get("status") in {"missing_source", "ambiguous_source"} for x in checks),
                "checks": checks,
            }
        finally:
            ds.close()
    return result

def audit(root: str | Path, zarr_path: str | Path | None = None) -> dict:
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise ValueError(f"archive root is not an existing directory: {base}")
    products = {p: audit_product(base, p) for p in ("L30", "S30", "S1")
                if (base / p).is_dir()}
    cross: dict = {}
    hls_days = {p: {d.name[:10] for d in _scene_dirs(base, p)} for p in ("L30", "S30") if p in products}
    if len(hls_days) == 2:
        union = sorted(hls_days["L30"] | hls_days["S30"])
        gaps = np.diff(np.array(union, dtype="datetime64[D]").astype(int))
        cross["hls"] = {
            "n_L30_dates": len(hls_days["L30"]),
            "n_S30_dates": len(hls_days["S30"]),
            "n_dual_sensor_dates": len(hls_days["L30"] & hls_days["S30"]),
            "n_union_dates": len(union),
            "median_revisit_days": int(np.median(gaps)) if gaps.size else None,
        }
    report = {
        "schema_version": "1.0",
        "archive_root": str(base),
        "read_only": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rasterio_version": rasterio.__version__,
        "products": products,
        "cross_product": cross,
        "manifest": audit_manifest(base),
        "limitations": [
            "Read-only pixel scan; no QA of upstream HLS/S1 processing beyond the archive values.",
            "No ground truth, no L2/L3 evidence: this audit fixes the data contract only.",
            "lwir11 is TOA brightness temperature in degC, never land-surface temperature.",
            "Radar shadow/layover flags are absent from the archive and were not audited.",
        ],
    }
    if zarr_path:
        report["zarr_verbatim_check"] = audit_zarr_verbatim(base, Path(zarr_path).expanduser())
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-only pixel-level Stage-0 archive audit")
    parser.add_argument("archive", type=Path, help="local archive directory")
    parser.add_argument("--zarr", type=Path, default=None,
                        help="optional Stage-0 zarr for the verbatim-crop check")
    parser.add_argument("--output", type=Path, default=None, help="optional JSON report path")
    args = parser.parse_args(argv)
    report = audit(args.archive, args.zarr)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    sys.exit(main())
