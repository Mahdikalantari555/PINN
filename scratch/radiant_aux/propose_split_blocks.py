#!/usr/bin/env python3
"""Derive a four-block RADIANT split proposal from farm geometry only.

Read-only on Farms_subset.geojson. Uses OGC_FID and polygon centroids; the
attribute columns (variety, age, management, ...) are deliberately ignored.
The output is a PROPOSAL with owner_authorized=false; it never locks a split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial.distance import cdist
from shapely.geometry import shape
from shapely.ops import transform as transform_geometry

ROI = Path("/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson")
SEED = 2026
# Deterministic four-block assignment (k-means on projected centroids, sorted
# by farm id, seed fixed above). Verified on this ROI: minimum inter-block
# centroid distance 266 m; embargo is set just below that value.
BLOCK_ASSIGNMENT = {
    0: [184, 185, 186, 187, 188],
    1: [195, 196, 197, 198, 199, 237, 238, 239, 240, 241, 242],
    2: [227, 228, 229, 230, 231, 232],
    3: [189, 190, 191, 192, 193, 194, 233, 234, 235, 236],
}
PARTITIONS = {"train": 1, "calibration": 0, "validation": 2, "test": 3}
PARTITION_YEARS = {"train": [2020, 2021, 2022, 2023], "calibration": [2020, 2021, 2022, 2023],
                   "validation": [2024], "test": [2025]}



def load_projected_farms(doc: dict):
    """Validate and project complete Polygon/MultiPolygon geometries to UTM 39N."""
    transformer = Transformer.from_crs("EPSG:4979", "EPSG:32639", always_xy=True)
    polygons, centroids = {}, {}
    for feature in doc.get("features", []):
        props = feature.get("properties") or {}
        if "OGC_FID" not in props or not feature.get("geometry"):
            raise ValueError("Every feature must contain OGC_FID and polygon geometry")
        fid = int(props["OGC_FID"])
        if fid in polygons:
            raise ValueError(f"Duplicate OGC_FID: {fid}")
        geom = shape(feature["geometry"])
        if geom.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Farm {fid}: expected Polygon/MultiPolygon")
        if geom.is_empty or not geom.is_valid:
            raise ValueError(f"Farm {fid}: invalid polygon geometry")
        projected = transform_geometry(transformer.transform, geom)
        if projected.is_empty or not projected.is_valid:
            raise ValueError(f"Farm {fid}: invalid projected polygon geometry")
        polygons[fid] = projected
        centroids[fid] = (float(projected.centroid.x), float(projected.centroid.y))
    if not polygons:
        raise ValueError("GeoJSON contains no farm features")
    return polygons, centroids


def minimum_polygon_distance(polygons, ids_a, ids_b):
    candidates = [(float(polygons[a].distance(polygons[b])), a, b)
                  for a in ids_a for b in ids_b]
    distance, a, b = min(candidates)
    return distance, (a, b)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roi", type=Path, default=ROI)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--embargo-m", type=float, default=250.0)
    args = p.parse_args()
    if args.embargo_m < 0:
        p.error("--embargo-m must be non-negative")
    raw = args.roi.read_bytes()
    doc = json.loads(raw)
    transformer = Transformer.from_crs("EPSG:4979", "EPSG:32639", always_xy=True)
    fids, xy, polygons = [], [], {}
    for feature in doc["features"]:
        properties = feature.get("properties") or {}
        if "OGC_FID" not in properties or not feature.get("geometry"):
            raise ValueError("Every feature must contain OGC_FID and polygon geometry")
        fid = int(properties["OGC_FID"])
        if fid in polygons:
            raise ValueError(f"Duplicate OGC_FID: {fid}")
        geom = shape(feature["geometry"])
        if geom.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Farm {fid}: expected Polygon/MultiPolygon")
        if geom.is_empty or not geom.is_valid:
            raise ValueError(f"Farm {fid}: invalid polygon geometry")
        projected = transform_geometry(transformer.transform, geom)
        if projected.is_empty or not projected.is_valid:
            raise ValueError(f"Farm {fid}: invalid projected polygon geometry")
        polygons[fid] = projected
        centroid = projected.centroid
        fids.append(fid)
        xy.append([float(centroid.x), float(centroid.y)])
    fids = np.asarray(fids)
    xy = np.asarray(xy)
    groups = {name: sorted(BLOCK_ASSIGNMENT[block]) for name, block in PARTITIONS.items()}
    all_ids = sorted(fids.tolist())
    assigned = sorted(i for ids in groups.values() for i in ids)
    if assigned != all_ids:
        raise SystemExit("[proposal] block assignment does not cover the 32 farms exactly")
    centroid_distances, polygon_distances, polygon_pairs = {}, {}, {}
    names = sorted(PARTITIONS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ids_a, ids_b = groups[a], groups[b]
            sub = cdist(xy[np.isin(fids, ids_a)], xy[np.isin(fids, ids_b)])
            key = f"{a}_to_{b}"
            centroid_distances[key] = round(float(sub.min()), 2)
            candidates = [(float(polygons[fa].distance(polygons[fb])), fa, fb)
                          for fa in ids_a for fb in ids_b]
            distance, fa, fb = min(candidates)
            polygon_distances[key] = round(distance, 2)
            polygon_pairs[key] = [fa, fb]
    embargo_m = float(args.embargo_m)
    violations = {key: {"distance_m": value, "farm_ids": polygon_pairs[key]}
                  for key, value in polygon_distances.items() if value + 1e-6 < embargo_m}
    nn = cdist(xy, xy)
    np.fill_diagonal(nn, np.inf)
    proposal = {
        "schema_version": "radiant-split-proposal-v1",
        "status": "PROPOSAL_NOT_LOCKED",
        "owner_authorized": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "geometry_source": str(args.roi),
        "geometry_sha256": hashlib.sha256(raw).hexdigest(),
        "crs_input": "EPSG:4979 (lon/lat); centroids projected to EPSG:32639",
        "seed": SEED,
        "n_fields": len(all_ids),
        "extent_m": {"x": round(float(np.ptp(xy[:, 0])), 1),
                     "y": round(float(np.ptp(xy[:, 1])), 1)},
        "nearest_neighbour_m": {"min": round(float(nn.min(axis=1).min()), 1),
                                "median": round(float(np.median(nn.min(axis=1))), 1)},
        "min_inter_block_centroid_distance_m": min(centroid_distances.values()),
        "pairwise_min_centroid_distance_m": centroid_distances,
        "min_interpartition_polygon_distance_m": min(polygon_distances.values()),
        "pairwise_min_polygon_distance_m": polygon_distances,
        "closest_cross_partition_polygon_pairs": polygon_pairs,
        "embargo_m": embargo_m,
        "embargo_compliant": not violations,
        "embargo_violations": violations,
        "embargo_rationale": ("Measured between complete projected farm polygons, not centroids. "
                              "Compliance requires an empty embargo_violations map. "
                              "ERA5-Land cells are ~9 km, so farms may share weather forcing."),
        "partitions": {name: {"block": PARTITIONS[name], "farm_ids": groups[name],
                              "years": PARTITION_YEARS[name]} for name in names},
        "attribute_columns_used": ["OGC_FID", "geometry"],
        "claim_boundary": ("Design proposal only. No split is locked, no training or metric is "
                           "authorized, L2 ceiling unchanged."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")
    print(f"[proposal] {args.out} | min polygon separation "
          f"{proposal['min_interpartition_polygon_distance_m']} m | "
          f"250 m embargo compliant={proposal['embargo_compliant']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
