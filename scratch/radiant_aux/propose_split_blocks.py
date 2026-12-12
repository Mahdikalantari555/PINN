#!/usr/bin/env python3
"""Derive a RADIANT split proposal from farm geometry only.

Read-only on Farms_subset.geojson. Uses OGC_FID and the complete Polygon/
MultiPolygon geometries; attribute columns (variety, age, management, ...) are
deliberately ignored. The output is a PROPOSAL with owner_authorized=false; it
never locks a split.

The embargo is measured edge to edge between complete projected farm polygons,
not between centroids. Every cross-partition farm pair is compared with the
embargo and every violating pair is listed. Exit status is 1 when the embargo
is violated (the proposal file is still written).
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

PARTITIONS = {"train": 1, "calibration": 0, "validation": 2, "test": 3}
PARTITION_YEARS = {"train": [2020, 2021, 2022, 2023], "calibration": [2020, 2021, 2022, 2023],
                   "validation": [2024], "test": [2025]}
# Frozen farm assignments (block number -> farm IDs), so a proposal is
# reproducible; no clustering runs here. owner-v1 is the owner's four
# contiguous farm blocks (2026-12-12). buffer-columns-250m keeps the same
# west-to-east order (train, validation, test, calibration) but leaves one
# staggered farm column out at each block boundary, so complete polygons of
# different partitions stay >= 250 m apart; the six buffer farms belong to no
# partition.
VARIANTS = {
    "owner-v1": {
        "buffer": [],
        0: [184, 185, 186, 187, 188],
        1: [195, 196, 197, 198, 199, 237, 238, 239, 240, 241, 242],
        2: [227, 228, 229, 230, 231, 232],
        3: [189, 190, 191, 192, 193, 194, 233, 234, 235, 236],
    },
    "buffer-columns-250m": {
        "buffer": [186, 190, 194, 229, 233, 237],
        0: [184, 185, 227, 228],
        1: [195, 196, 197, 198, 199, 238, 239, 240, 241, 242],
        2: [191, 192, 193, 234, 235, 236],
        3: [187, 188, 189, 230, 231, 232],
    },
}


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


def embargo_check(polygons, groups, embargo_m):
    """Compare every cross-partition farm pair with the embargo.

    A partition boundary can violate on more than one farm pair, so every
    violating pair is kept; reporting only the closest one hides the rest.
    """
    names = sorted(groups)
    per_pair, checked, violating = {}, 0, 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = sorted((float(polygons[fa].distance(polygons[fb])), min(fa, fb), max(fa, fb))
                           for fa in groups[a] for fb in groups[b])
            violations = [{"farm_ids": [fa, fb], "distance_m": round(d, 2)}
                          for d, fa, fb in pairs if d + 1e-6 < embargo_m]
            per_pair[f"{a}_to_{b}"] = {
                "farm_pairs_checked": len(pairs), "violating_pair_count": len(violations),
                "closest_pair": {"farm_ids": list(pairs[0][1:]),
                                 "distance_m": round(pairs[0][0], 2)},
                "violations": violations}
            checked += len(pairs)
            violating += len(violations)
    return {"cross_partition_farm_pairs_checked": checked, "violating_pair_count": violating,
            "compliant": violating == 0, "per_partition_pair": per_pair}


def build_proposal(doc: dict, *, roi, geometry_sha256, embargo_m, embargo_note, variant,
                   block_assignment, partitions, partition_years):
    polygons, centroids = load_projected_farms(doc)
    fids = np.array(sorted(polygons))
    xy = np.array([centroids[f] for f in fids.tolist()])
    groups = {name: sorted(block_assignment[block]) for name, block in partitions.items()}
    buffer = sorted(block_assignment.get("buffer", []))
    assigned = sorted(i for ids in list(groups.values()) + [buffer] for i in ids)
    if assigned != sorted(fids.tolist()):
        raise ValueError("[proposal] block assignment must cover every farm exactly once")
    names = sorted(groups)
    centroid_distances = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sub = cdist(xy[np.isin(fids, groups[a])], xy[np.isin(fids, groups[b])])
            centroid_distances[f"{a}_to_{b}"] = round(float(sub.min()), 2)
    nn = cdist(xy, xy)
    np.fill_diagonal(nn, np.inf)
    estate = polygons[fids[0].item()]
    for fid in fids[1:].tolist():
        estate = estate.union(polygons[fid])
    areas_ha = sorted(polygons[f].area / 1e4 for f in fids.tolist())
    check = embargo_check(polygons, groups, embargo_m)
    closest = {key: pair["closest_pair"]["distance_m"] for key, pair in check["per_partition_pair"].items()}
    violations = {key: pair["violations"] for key, pair in check["per_partition_pair"].items()
                  if pair["violations"]}
    return {
        "schema_version": "radiant-split-proposal-v2",
        "variant": variant,
        "status": "PROPOSAL_NOT_LOCKED",
        "owner_authorized": False,
        "locked": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "geometry_source": str(roi),
        "geometry_sha256": geometry_sha256,
        "crs_input": ("EPSG:4979 (lon/lat); complete polygons projected to EPSG:32639. "
                      "Embargo distances are polygon edge to edge; centroid distances are "
                      "area centroids and are informational only"),
        "n_fields": len(fids),
        "geometry_checks": {
            "all_valid": True, "farm_ids_unique": True, "farms_assigned_exactly_once": True,
            "geometry_types": sorted({polygons[f].geom_type for f in fids.tolist()}),
            "area_ha": {"min": round(areas_ha[0], 2), "median": round(float(np.median(areas_ha)), 2),
                        "max": round(areas_ha[-1], 2)},
        },
        "extent_m": {"estate_polygon": {"x": round(estate.bounds[2] - estate.bounds[0], 1),
                                        "y": round(estate.bounds[3] - estate.bounds[1], 1)},
                     "area_centroid": {"x": round(float(np.ptp(xy[:, 0])), 1),
                                       "y": round(float(np.ptp(xy[:, 1])), 1)}},
        "nearest_neighbour_centroid_m": {"min": round(float(nn.min(axis=1).min()), 1),
                                         "median": round(float(np.median(nn.min(axis=1))), 1)},
        "min_inter_block_centroid_distance_m": min(centroid_distances.values()),
        "pairwise_min_centroid_distance_m": centroid_distances,
        "embargo_m": embargo_m,
        "embargo_note": embargo_note,
        "embargo_check": {key: value for key, value in check.items() if key != "per_partition_pair"},
        "min_interpartition_polygon_distance_m": min(closest.values()),
        "pairwise_min_polygon_distance_m": closest,
        "closest_cross_partition_polygon_pairs": {
            key: pair["closest_pair"]["farm_ids"] for key, pair in check["per_partition_pair"].items()},
        "embargo_compliant": check["compliant"],
        "embargo_violations": violations,
        "embargo_rationale": ("Measured between complete projected farm polygons, not centroids. "
                              "Compliance requires an empty embargo_violations map."),
        # Measured on the corrected archive (stage1_weather_verification.json), 2026-12-12.
        "weather_forcing_limitation": ("Shared weather forcing. The causal pass is archive_era5 "
                                       "(Open-Meteo models=era5: ERA5 at 0.25 deg, about 25 km, coarser "
                                       "than the ERA5-Land cell named in the data contract), and across "
                                       "the 32 farm points it returns one precipitation series, one 10 m "
                                       "wind series and three temperature series. Every partition sees "
                                       "the same weather; spatial separation of farms does not create "
                                       "independent weather forcing."),
        "partitions": {name: {"block": partitions[name], "farm_ids": groups[name],
                              "years": partition_years[name]} for name in names},
        "buffer_farms": buffer,
        "attribute_columns_used": ["OGC_FID", "geometry"],
        "claim_boundary": ("Design proposal only. No split is locked, no training or metric is "
                           "authorized, L2 ceiling unchanged."),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roi", type=Path, required=True, help="farm polygons GeoJSON (OGC_FID + geometry)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--embargo-m", type=float, default=250.0)
    p.add_argument("--variant", choices=sorted(VARIANTS), default="owner-v1")
    p.add_argument("--embargo-note", default="",
                   help="who set this embargo value and why; recorded verbatim in the proposal")
    args = p.parse_args(argv)
    if args.embargo_m < 0:
        p.error("--embargo-m must be non-negative")
    raw = args.roi.read_bytes()
    proposal = build_proposal(
        json.loads(raw), roi=args.roi, geometry_sha256=hashlib.sha256(raw).hexdigest(),
        embargo_m=float(args.embargo_m), embargo_note=args.embargo_note,
        variant=args.variant, block_assignment=VARIANTS[args.variant],
        partitions=PARTITIONS, partition_years=PARTITION_YEARS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")
    check = proposal["embargo_check"]
    print(f"[proposal] {args.out} | variant={args.variant} | min cross-partition polygon "
          f"separation {proposal['min_interpartition_polygon_distance_m']} m | "
          f"{args.embargo_m:g} m embargo compliant={proposal['embargo_compliant']} "
          f"({check['violating_pair_count']} of {check['cross_partition_farm_pairs_checked']} "
          f"cross-partition farm pairs violate)")
    return 0 if proposal["embargo_compliant"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
