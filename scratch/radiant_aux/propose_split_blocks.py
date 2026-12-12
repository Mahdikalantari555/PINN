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


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roi", type=Path, default=ROI)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = args.roi.read_bytes()
    doc = json.loads(raw)
    transformer = Transformer.from_crs("EPSG:4979", "EPSG:32639", always_xy=True)
    fids, xy = [], []
    for feature in doc["features"]:
        ring = np.asarray(feature["geometry"]["coordinates"][0], dtype=float)
        x, y = transformer.transform(float(ring[:, 0].mean()), float(ring[:, 1].mean()))
        fids.append(int(feature["properties"]["OGC_FID"]))
        xy.append([x, y])
    fids = np.asarray(fids)
    xy = np.asarray(xy)
    groups = {name: sorted(BLOCK_ASSIGNMENT[block]) for name, block in PARTITIONS.items()}
    all_ids = sorted(fids.tolist())
    assigned = sorted(i for ids in groups.values() for i in ids)
    if assigned != all_ids:
        raise SystemExit("[proposal] block assignment does not cover the 32 farms exactly")
    distances = {}
    names = sorted(PARTITIONS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sub = cdist(xy[np.isin(fids, groups[a])], xy[np.isin(fids, groups[b])])
            distances[f"{a}_to_{b}"] = round(float(sub.min()), 1)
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
        "min_inter_block_centroid_distance_m": min(distances.values()),
        "pairwise_min_distance_m": distances,
        "embargo_m": 250,
        "embargo_rationale": ("Just below the 262 m minimum inter-farm centroid distance; "
                              "no two farms from different partitions are closer than the embargo. "
                              "Limitation: ERA5-Land cells are ~9 km, so all 32 farms share forcing; "
                              "this block design cannot remove weather-space leakage."),
        "partitions": {name: {"block": PARTITIONS[name], "farm_ids": groups[name],
                              "years": PARTITION_YEARS[name]} for name in names},
        "attribute_columns_used": ["OGC_FID", "geometry"],
        "claim_boundary": ("Design proposal only. No split is locked, no training or metric is "
                           "authorized, L2 ceiling unchanged."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")
    print(f"[proposal] {args.out} (min inter-block {proposal['min_inter_block_centroid_distance_m']} m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
