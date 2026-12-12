# RADIANT split proposal v2 — embargo measured on complete polygons; lowered-embargo and 250 m variants (NOT LOCKED)

- Status: **proposal** (three admissible-or-rejected variants on disk; `owner_authorized=false`, `locked=false` in every one of them)
- Owner / reviewer: implementing agent / independent `physics-auditor` verdict **outstanding**
- Related model/task: farm and year assignment for the calibration, train, validation and test partitions of a real-data RADIANT run (`radiant/evaluation.py::RadiantSplit`, `radiant/real_data.py::locked_split_from_proposal`)
- Last reviewed: 2026-12-12
- Files: `radiant_split_proposal_v2_250m_fail.json`, `radiant_split_proposal_v3_lowered_embargo.json`, `radiant_split_proposal_alt_250m_buffers.json`, `radiant_split_dependence_2026-12-12.json`. Supersedes the geometry of `radiant_split_proposal_v1`; the farm and year assignment of v1 is unchanged in the first two variants.

## Why v1 could not be used

v1 measured the embargo between farm centroids, and those centroids were means of ring vertices. On the irregular farms 184, 199 and 242 that displaced the centroid by up to 271 m, so the v1 distances did not describe the polygons. v2 keeps area centroids for information only and measures the embargo edge to edge between complete polygons projected to UTM 39N. All 371 cross-partition farm pairs are compared with the embargo and every violating pair is listed in the proposal file.

The four-block farm assignment is an owner-specified constant. It is not the output of a clustering: k-means on the centroids does not reproduce it, and the generator does not pretend otherwise (`propose_split_blocks.py::VARIANTS`).

## Partitions (owner-v1 assignment)

| Partition | Block | Farms | n | Years |
|---|---|---|---|---|
| calibration | 0 | 184–188 | 5 | 2020–2023 |
| train | 1 | 195–199, 237–242 | 11 | 2020–2023 |
| validation | 2 | 227–232 | 6 | 2024 |
| test | 3 | 189–194, 233–236 | 10 | 2025 |

Calibration farms are reserved for anomaly-threshold quantiles. Validation farms and the validation year drive model choice and early stopping. The test partition is built by nothing in the training path and is scored once.

## Variant A — 250 m on the owner's blocks: fails

Farm polygons are 7.8–24.6 m apart within a row and 49.9–66.1 m between rows. With contiguous blocks the smallest cross-partition distance is 8.92 m, so **every embargo above 8.92 m fails** for this assignment, not only 250 m. At 250 m, 24 of 371 cross-partition farm pairs violate:

| Partition pair | Violating pairs | Distances (m) |
|---|---|---|
| calibration – test | 188–189 | 11.0 |
| test – train | 236–237, 194–195 | 8.9, 9.7 |
| test – train | 194–237, 194–238, 193–237 | 52.4, 52.8, 53.3 |
| test – validation | 232–233 | 16.6 |
| test – validation | 189–232, 190–232, 189–231 | 51.5, 54.1, 54.6 |
| calibration – validation | 184–227 … 185–229 (14 pairs) | 52.7–59.2 |

The remaining 347 pairs are compliant; train against validation and train against calibration are 1,083 m and 1,350 m apart at their closest.

## Variant B — owner's four blocks with a lowered embargo: passes at 1.0 m

**Owner selection recorded 2026-12-12:** Variant B is selected for the 32-farm experiment. The owner's rationale is that each farm has its own physical boundary/wall and its growth timing differs; the experimental grouping is therefore farm-level, not pixel-level. This statement is an owner-supplied operational assumption, not a measured proof of statistical independence. Shared weather forcing remains common across farms. Selection does **not** authorize or lock the split: `owner_authorized=false`, `locked=false`. No boundary-pair reflectance analysis was performed.


The owner instructed on 2026-12-12 to lower the blocking embargo so the four-block split with all 32 farms becomes admissible, and to document the reason. The proposal records a 1.0 m embargo, which is a **non-touching rule**: partitions are whole distinct farms that share no boundary. It passes with 0 of 371 pairs violating.

What it guarantees: no farm is split between partitions, and no two partitions touch. What it does not guarantee is stated in the proposal's `embargo_note`:

- It does not remove dependence between neighbouring farms. Test and calibration are row neighbours of other partitions at 8.9–16.6 m, and 18 further cross-partition pairs lie between 51 m and 59 m. Nor would a larger embargo: dependence between farms of this estate is not organised by distance (next section).
- It leaves the shared weather forcing unchanged (below).
- Lowering the embargo was the owner's instruction; it was not an authorization or a lock of this split.

## Variant C — keep 250 m with buffer farms: passes, drops six farms

`buffer-columns-250m` keeps the same west-to-east partition order and leaves one farm column out at each block boundary. The six buffer farms (186, 190, 194, 229, 233, 237) belong to no partition.

| Partition | Farms | Years |
|---|---|---|
| calibration | 184, 185, 227, 228 | 2020–2023 |
| train | 195–199, 238–242 | 2020–2023 |
| validation | 191–193, 234–236 | 2024 |
| test | 187–189, 230–232 | 2025 |

Minimum cross-partition distance 279.95 m; 0 of 244 pairs violate. The cost is 26 farms instead of 32 (train loses farm 237) and a changed farm assignment, which is the owner's decision to make.

## Spatial dependence diagnostic (post-hoc, covariates only)

`spatial_dependence_check.py`, 2026-12-12 rerun: train and calibration farms only (16 farms), 385 scenes of 2020–2023, farm means of clear pixels after a one-pixel erosion, per-scene removal of the mean over the farms, Pearson correlation of each farm pair across 385 common scenes, 10,000 farm-relabeling permutations.

| Distance class | Pairs | Mean r (nir08 / swir16 / NDVI) | Range of pair values (NDVI) |
|---|---|---|---|
| 0–30 m | 13 | −0.028 / −0.031 / −0.023 | −0.58 … +0.91 |
| 30–70 m | 14 | −0.096 / −0.166 / −0.157 | −0.51 … +0.34 |
| 70–300 m | 17 | −0.112 / −0.072 / −0.090 | −0.64 … +0.95 |
| 300–1000 m | 19 | −0.119 / −0.091 / −0.126 | −0.51 … +0.50 |
| ≥ 1000 m | 57 | −0.031 / −0.030 / −0.020 | −0.67 … +0.84 |

Near (0–30 m) minus far (≥ 300 m) contrast: 0.025 / 0.014 / 0.024; two-sided permutation p = 0.77 / 0.90 / 0.85.

Reading, with its limits:

1. **On average, adjacent farms are no more correlated than distant ones.** The test has little power: with 13 adjacent pairs whose values scatter with a standard deviation near 0.4, it can only exclude an average adjacent-minus-far difference larger than about 0.3.
2. **Averages hide the structure that matters.** Pair values range from −0.58 to +0.91 in the adjacent class alone. Farms 186–187 (14 m) correlate at NDVI r = 0.91 and 196–197 (11 m) at 0.72. Strong dependence is not a matter of distance: farms 238 and 240, 277 m apart, correlate at 0.95 while 238's immediate neighbours 237 and 239 sit at −0.20 and −0.28, and farms 187 and 241 correlate at 0.84 across 2.7 km.
3. The removal of the scene mean induces a mildly negative correlation among independent farms (about −1/(n−1) = −0.067 for 16 farms). That is why the permutation test, not the sign of a class mean, is the evidence.
4. **The cross-partition boundary pairs were not measured**, because no validation or test farm was read. The adjacent pairs in the table all lie inside one partition. Whether a strongly correlated pair straddles a boundary under the owner's blocks is unknown.
5. **Dependence already crosses a partition boundary in the owner's assignment.** Calibration and train farms are 1.3–3.8 km apart, and 13 of their 55 pairs have |NDVI r| ≥ 0.45 (187–241: 0.84 at 2.7 km; 184–199: 0.84 at 3.8 km; 185–241: −0.67 at 3.2 km). The mean over the 55 calibration–train pairs is −0.024 (sd 0.399), against −0.096 (sd 0.352) for pairs inside one partition. A distance embargo, 1 m or 250 m, would not have made these partitions independent. A held-out result on this estate means other farms under the same weather, not independent farms.

## Shared weather forcing

Measured on the corrected archive (`stage1_weather_verification.json`): the causal pass is `archive_era5` (`models=era5`: ERA5 at 0.25°, about 25 km, coarser than the ERA5-Land cell named in the data contract). Across the 32 farm points it returns **one precipitation series, one 10 m wind series and three temperature series**. Every partition therefore sees the same weather, whatever the embargo.

## What is needed to lock

1. The owner names the variant (B: all 32 farms, 1.0 m non-touching rule; or C: 26 farms, 250 m with buffers).
2. The owner states whether the boundary-pair correlations may be measured before locking. That reads held-out farm reflectance for the split design only (no model, no label). Default: not done.
3. The owner's written statement is recorded with `scratch/radiant_aux/lock_split_proposal.py`, which writes a new manifest carrying the statement, the authorizing party, the time and the SHA-256 of the approved proposal. A real-data run refuses flags set without such a statement.

Until then no real training and no baseline or model score on any held-out partition is authorized.

## Claim boundary

Design proposal and a covariate diagnostic. No split is locked, no model was trained, no metric was computed, and nothing here is evidence about stress.
