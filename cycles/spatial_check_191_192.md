# Spatial check — fields 191 (R11-18) and 192 (R11-16)

Generated 2026-12-05 17:35 UTC from the unmodified
`hls_farms_subset_2020_2025.zarr` (L30+S30, EPSG:32639, 30 m). This is a **spatial
coherence observation**, not a stress label and not a harvest label. It answers
only: *do the greenness drops also appear outside the farm boundary?*

Source hashes: zarr `646cb5bf09d30aab28ab9bc1a23dbc6faba81029bf2443f423a39d19d7a22583`; cycles `27d49a609ad5c913e5b399d091394b11ba1985113f686165df2e2605e8bd9e7a`;
ROI `6c6918e05dec681926befbe7876e6ab841b7032b41d9b852ab0bc74f7eecbb43`. QA: HLS Fmask v2 `strict_cloud`; NDVI/SAVI from median
reflectances per zone, identical to `extract_cycles.py`. The primary result is
the **trough-centred drop**: for each boundary, the farm's lowest NDVI in
[d−60, d+90] defines the event; every zone is then compared between
[trough−90, trough−10] (pre-drop peak) and [trough, trough+30] (dual-sensor dates
averaged, one value per date). "Return" = the farm got back to within 0.05 of
its pre-drop peak within 90 days. Raw per-scene values (±4 days) and seasonal/local
baselines are also kept in the parquet — they are **derived baselines**, not
observations.

Zone definitions: target = one-pixel-eroded farm polygon; adjacent farms =
eroded polygons within 3 px (90 m) of the target; gaps = pixels within 7 px of
the farm but outside every farm polygon; regional = all other farm pixels
excluding the target and its adjacent farms. Pixel counts and neighbour IDs are
in `spatial_check_191_192.json`.

## Zone masks

{
  "191": {
    "farm": "R11-18",
    "n_field_pixels": 205,
    "n_gap_pixels": 235,
    "neighbor_fids": [
      190,
      192,
      233,
      234,
      235
    ],
    "n_regional_pixels": 5057
  },
  "192": {
    "farm": "R11-16",
    "n_field_pixels": 200,
    "n_gap_pixels": 233,
    "neighbor_fids": [
      191,
      193,
      234,
      235,
      236
    ],
    "n_regional_pixels": 5055
  }
}

## Observations at the detector boundaries

- **191 2021-03-19** (trough 2021-03-11): farm drop -0.061 (0.442 peak → 0.381, 18→4 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 4/5; gaps -0.049; regional -0.333.
- **191 2022-03-11** (trough 2022-03-16): farm drop -0.422 (0.568 peak → 0.146, 18→7 scenes; recovered by 90 d: no); adjacent farms dropping ≥0.10: 1/5; gaps -0.037; regional -0.138.
- **191 2022-11-01** (trough 2022-11-01): farm drop -0.111 (0.657 peak → 0.545, 31→5 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 4/5; gaps +0.035; regional -0.201.
- **191 2023-05-02** (trough 2023-05-06): farm drop -0.291 (0.411 peak → 0.120, 19→9 scenes; recovered by 90 d: no); adjacent farms dropping ≥0.10: 1/5; gaps +0.073; regional +0.107.
- **191 2024-05-05** (trough 2024-07-26): farm drop -0.065 (0.698 peak → 0.633, 27→11 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 0/5; gaps -0.031; regional -0.044.
- **192 2021-05-09** (trough 2021-05-05): farm drop -0.128 (0.666 peak → 0.538, 14→9 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 2/5; gaps -0.044; regional +0.126.
- **192 2021-11-12** (trough 2021-12-01): farm drop -0.480 (0.648 peak → 0.168, 20→4 scenes; recovered by 90 d: no); adjacent farms dropping ≥0.10: 1/5; gaps -0.141; regional -0.345.
- **192 2022-04-10** (trough 2022-05-02): farm drop +0.095 (0.280 peak → 0.375, 17→12 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 1/5; gaps -0.006; regional +0.097.
- **192 2023-02-18** (trough 2023-02-19): farm drop -0.390 (0.533 peak → 0.142, 12→8 scenes; recovered by 90 d: no); adjacent farms dropping ≥0.10: 4/5; gaps -0.159; regional -0.237.
- **192 2023-10-30** (trough 2023-10-27): farm drop -0.504 (0.671 peak → 0.167, 27→6 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 1/5; gaps -0.381; regional -0.097.
- **192 2024-07-17** (trough 2024-07-19): farm drop -0.092 (0.207 peak → 0.116, 25→11 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 0/5; gaps -0.111; regional -0.046.
- **192 2025-03-08** (trough 2025-03-05): farm drop -0.236 (0.454 peak → 0.217, 22→8 scenes; recovered by 90 d: yes); adjacent farms dropping ≥0.10: 4/5; gaps -0.151; regional -0.299.

## The two owner-named dips, scene by scene

These are the exact windows the owner flagged. Values are scene-level NDVI
(one value per date and zone; L30/S30 averaged when both overpass). The full
tables are in `spatial_check_zoom_191.parquet` and `spatial_check_zoom_192.parquet`;
the figure is `spatial_check_zoom.png`.

**191 2022-10-01 → 2022-12-31**
```text
zone        field_191  neighbor_190_of_191  neighbor_192_of_191  neighbor_233_of_191  neighbor_234_of_191  neighbor_235_of_191
date                                                                                                                          
2022-10-01      0.596                0.631                0.603                0.643                0.605                0.237
2022-10-02      0.608                0.645                0.607                0.656                0.614                0.237
2022-10-07      0.614                0.637                0.584                0.655                0.619                0.296
2022-10-09      0.576                0.607                0.570                0.624                0.571                0.301
2022-10-10      0.615                0.661                0.603                0.698                0.582                0.297
2022-10-12      0.493                0.523                0.486                0.549                0.492                0.254
2022-10-17      0.568                0.607                0.548                0.656                0.570                0.255
2022-10-22      0.577                0.613                0.547                0.672                0.577                0.399
2022-11-01      0.454                0.465                0.419                0.509                0.431                0.292
2022-11-06      0.545                0.546                0.492                0.634                0.508                0.314
2022-11-16      0.508                0.489                0.448                0.594                0.489                0.341
2022-11-21      0.625                0.546                0.533                0.730                0.545                0.449
2022-11-27      0.617                0.524                0.523                0.726                0.546                0.462
2022-12-05      0.572                0.490                0.203                0.711                0.513                0.472
2022-12-11      0.584                0.493                0.143                0.722                0.486                0.495
2022-12-16      0.569                0.157                0.146                0.713                0.506                0.424
2022-12-20      0.581                0.171                0.159                0.675                0.226                0.424
2022-12-21      0.584                0.153                0.141                0.699                0.195                0.423
2022-12-28      0.558                0.173                0.151                0.666                0.197                0.446
2022-12-31      0.563                0.142                0.120                0.693                0.167                0.444
```
**192 2021-04-20 → 2021-06-30**
```text
zone        field_192  neighbor_191_of_192  neighbor_193_of_192  neighbor_234_of_192  neighbor_235_of_192  neighbor_236_of_192
date                                                                                                                          
2021-04-22      0.581                0.492                0.161                0.158                0.157                0.314
2021-04-29      0.605                0.593                0.168                0.152                0.145                0.314
2021-04-30      0.583                0.621                0.165                0.133                0.127                0.303
2021-05-05      0.441                0.473                0.155                0.155                0.151                0.350
2021-05-08      0.522                0.587                0.145                0.158                0.152                0.370
2021-05-10      0.498                0.614                0.129                0.150                0.146                0.346
2021-05-15      0.541                0.587                0.130                0.159                0.155                0.454
2021-05-20      0.538                0.629                0.133                0.160                0.158                0.414
2021-05-24      0.515                0.546                0.174                0.200                0.195                0.436
2021-05-30      0.602                0.696                0.110                0.149                0.148                0.509
2021-05-31      0.584                0.661                0.148                0.187                0.186                0.498
2021-06-04      0.624                0.676                0.124                0.165                0.163                0.579
2021-06-09      0.637                0.702                0.109                0.154                0.150                0.568
2021-06-14      0.646                0.696                0.109                0.157                0.156                0.549
2021-06-16      0.617                0.677                0.136                0.184                0.180                0.516
2021-06-19      0.603                0.674                0.122                0.167                0.167                0.499
2021-06-24      0.607                0.713                0.113                0.158                0.161                0.579
2021-06-25      0.597                0.685                0.116                0.165                0.164                0.530
2021-06-29      0.602                0.672                0.137                0.174                0.177                0.528
```

## Reading of the two owner-named events (interpretation, not a label)

- **Field 191, 2022-11-01.** The dip is present in the target *and in all five
  adjacent farms on the same S30 scene* (farm 0.454; neighbours 0.465, 0.419,
  0.509, 0.431, 0.292 — all five lower than on the preceding 2022-10-22 scene;
  four of five meet the ≥0.10 drop criterion). The target returns to ~0.55–0.63
  by 2022-11-06…11-21.
  In December the adjacent farms 190, 192 and 234 drop to ~0.12–0.17 while the
  target stays ~0.56–0.58. This is a **one-date shared dip followed by recovery**,
  not a farm-level harvest at that date — the detector boundary is not defensible
  as a cycle end. There is no L30 scene in this window, so the shared signal
  cannot be cross-checked across sensors; it could be haze/BRDF not flagged by
  Fmask, weather, or a processing characteristic. All of those are hypotheses,
  not conclusions.
- **Field 192, 2021-05-05.** The drop (0.583 → 0.441 on S30, 0.605 → 0.522 on
  L30 on 2021-05-08) is matched by its only active neighbour 191 (0.621 → 0.473
  then 0.587 on L30), and both recover by 2021-05-15…05-30. The other three
  neighbours are already bare (~0.13–0.17) all spring, so they cannot show a
  drop. Both sensors agree, so this is not a single-sensor artifact. This again
  looks like a **short shared dip within a growing cycle**, which the owner's
  "temporary dip = anomalous intra-cycle event, not a new cycle" reading fits
  better than a harvest boundary.

Neither observation identifies stress. They only show that the two flagged
boundaries are not supported as harvest/cycle ends by the surrounding pixels.

## Interpretation limits

- A drop shared by adjacent farms is evidence for a **regional driver**
  (management calendar, weather, or a shared processing characteristic). It
  cannot by itself distinguish harvest from drought/salinity stress.
- A drop confined to the target farm is evidence for a **local event** (farm-level
  management, local stress, or a processing error confined to that area). It is
  still not a stress label. A farm-only drop that **returns** within 60 days is
  especially weak evidence for a genuine cycle end — this is exactly the
  "temporary dip" pattern the owner flagged.
- The between-field gaps are mostly bare corridors; their low NDVI is not a
  crop-state comparison and is reported only for completeness.
- Scene counts, Fmask validity and the ±4-day raw window are in the parquet;
  where observations are absent, no conclusion is drawn.
- No cycle boundary is changed by this check. The decision on whether temporary
  dips are within-cycle anomalies or cycle ends remains open pending the
  two-layer (soft phenology + anomaly) architecture and agronomic confirmation.

Artifacts: `spatial_check_191_192_windows.parquet` (primary event-window table),
`spatial_check_191_192.parquet` (raw per-scene rows),
`spatial_check_191_192.png` (zone series + masks), `spatial_check_191_192.json` (metadata).
