# RADIANT split proposal v1 — four disjoint farm blocks (NOT LOCKED)

**Status: PROPOSAL, `owner_authorized=false`.** This is not a valid split and must
not be used by `RadiantSplit.validate()`. It records the owner's 2026-12-12
choice of four disjoint farm blocks with a geometry-derived embargo for the
owner's explicit sign-off.

## Derivation

- Source: `/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson`, sha256
  `6c6918e05dec681926befbe7876e6ab841b7032b41d9b852ab0bc74f7eecbb43`.
- Only `OGC_FID` and polygon geometry are used; attribute columns (variety,
  age, management, area) are excluded by the data contract.
- Coordinates are lon/lat (EPSG:4979); centroids projected to EPSG:32639.
- Deterministic seed 2026, k-means k=4 on centroids; block assignment is
  frozen in `scratch/radiant_aux/propose_split_blocks.py`.
- Estate extent: 4206 m × 1764 m. Nearest-neighbour centroid distance:
  min 262.6 m, median 266.2 m. Minimum inter-block centroid distance: 265.6 m.

## Proposed partitions

| Partition | Block | Farm IDs | Years |
|---|---|---:|---|
| Train | 1 | 195, 196, 197, 198, 199, 237, 238, 239, 240, 241, 242 | 2020–2023 |
| Calibration | 0 | 184, 185, 186, 187, 188 | 2020–2023 |
| Validation | 2 | 227, 228, 229, 230, 231, 232 | 2024 |
| Test | 3 | 189, 190, 191, 192, 193, 194, 233, 234, 235, 236 | 2025 |

No farm ID and no year is shared between partitions. Same-day L30/S30
observations are preserved as separate platform tokens; no imputation of
cloud gaps or weather.

## Embargo

Historical 250 m rationale used centroid distances only and is not proof of polygon-edge separation. The updated generator computes complete polygon-to-polygon distances and explicit violations. The embargo is compliant only if every cross-partition polygon distance is at least 250 m.

**Limitation:** ERA5-Land cells are ~9 km, so all 32 farms share the same
weather forcing. This block design removes spatial/field identity overlap but
cannot remove weather-space leakage. Honest L2 framing must state this.

## What is needed to lock

1. Regenerate the proposal against the exact owner GeoJSON using the updated script; inspect all polygon-distance pairs and violations. The private GeoJSON is not in this repository, so no new real geometry values are claimed here.
2. Owner explicitly approves these four blocks, years and the polygon-verified embargo.
3. Locked manifest written with `owner_authorized=true` and a recorded SHA-256.
4. Calendar and persistence baselines run on the *same* split and harness.
5. Fresh independent `physics-auditor` verdict after R0 v3, corrected u2 and
   the locked split exist.

Until then: no training, no metric, L1/L2 ceiling unchanged, no stress claim.
