# Phenology-aligned empirical baselines — implementation and evidence boundary

Date: 2026-12-11  
Status: **implemented as a synthetic-tested local pipeline; not yet validated on the MPC archive**

Latest code verification: [GitHub Actions run 48737530098](https://github.com/Mahdikalantari555/PINN/actions/runs/48737530098) — 112 synthetic-lab tests, 25 Stage-0 tests, and 66 Stage-1/diagnostic tests passed; 3 tests skipped by design. This verifies fixtures and contracts, not the real MPC archive.

## 1. Corrected scientific interpretation

Zhao et al. (2025), *Improving crop condition monitoring using phenologically aligned vegetation index anomalies — A case study in central Iowa*, DOI [10.1016/j.jag.2025.104526](https://doi.org/10.1016/j.jag.2025.104526), report three distinct EVI2 anomaly alignments:

- DOY: calendar day-of-year.
- DAE: days after emergence.
- AGDD: accumulated growing degree days, with the time axis aligned at the emergence date.

Therefore DOY, DAE and AGDD are not interchangeable coordinates and should not be combined into a single two-dimensional feature space. The benchmark now names the empirical arms A1-DOY, A2-DAE and A2-AGDD.

The article's abstract and institutional metadata confirm these three arms and the use of remote-sensing-derived emergence for DAE/AGDD. The accessible source material does not expose enough detail to claim a bit-for-bit reproduction of every interpolation and normalization choice. The implementation below is consequently a transparent, paper-informed implementation, not a claim of exact reproduction.

## 2. Implemented modules

### Pixel input extraction

- `scratch/local_tools/pixel_series.py` extracts per-pixel NDVI and EVI2 from the read-only L30/S30 Zarr.
- Fmask fill, cloud, cloud-adjacent, shadow, snow and water pixels are excluded.
- S30 red/NIR are mapped into the L30 reflectance domain using same-day, same-pixel clear pairs strictly before the held-out year. A robust Huber affine fit is estimated per field and band; pair count, slope, intercept, RMSE, MAE, bias and per-year training residuals are recorded.
- If fewer than five pre-test dual-sensor dates or 500 paired pixels are available, a fitted slope falls outside [0.5, 1.5], or training-pair RMSE exceeds 0.05 reflectance units, S30 is excluded for that field. The date axis then reverts to L30 dates only, so empty S30-only dates cannot distort cadence or the WISE momentum window.
- Same-day L30/S30 observations are averaged only after successful training-only harmonization and only over valid per-pixel observations.
- Field geometry, erosion, audited grid, CRS and affine are reused from the existing local-tools contract.
- Each field cube and manifest are hash-recorded. The manifest also reports merged optical revisit-gap statistics and per-pixel valid-observation coverage. Stage-0 confirms that Zarr values are already stored as DN × 1e-4 (physical reflectance); therefore the default reflectance scale is 1.0. Applying 1e-4 again would be incorrect. Values outside the physical reflectance range are rejected rather than silently rescaled.

### Emergence/green-up candidate

- `scratch/wise_emergence.py` provides retrospective WISE-style detection plus a separate past-only `online_trailing` detector.
- The HLS WISE parameterization is based on Gao et al. (2021): an adaptive local-polynomial approximation to the modified Savitzky–Golay gap filler, expanding the symmetric window until four clear observations are available (maximum ±45 days), with 3σ fitting-error rejection; then MACD(5,10), MACD-divergence EMA(5), MACD threshold 0.01, divergence threshold 0, seven-day VI-rise check and momentum threshold 0.01.
- The implementation is deliberately labelled WISE-style, not an exact reproduction: the local polynomial smoother and the refinement of the divergence transition are transparent approximations of the published procedure. The adaptive window radius is computed from the fourth-nearest valid observation for CPU-efficient vectorized processing.
- Output is a **remote-sensing green-up proxy**, never a verified field emergence date. The original HLS WISE study reports field-scale green-up about three days later than observed emergence on average (MAD about seven days, RMSE about nine days); these values are not assumed to transfer to KSC.
- The optional `online_trailing` mode uses a trailing (past-only) polynomial smoother, MACD/EMA crossings, a 7-day VI-rise check (mean of the current seven days exceeds the preceding seven-day mean) and momentum available by confirmation time. It is a PINN-project extension, not published WISE. The first confirmed event is irrevocably selected; later, stronger events cannot rewrite the anchor. A2-DAE/AGDD scoring begins at confirmation while coordinates remain relative to the candidate green-up date.

### Multi-year baseline and OU extension

- `scratch/phenology_aligned_baseline.py` fits one pixel's multi-year expected EVI2 curve on a common supported coordinate grid.
- Each training year contributes one interpolated curve, so a year with denser acquisitions does not dominate the baseline.
- The expected curve is the arithmetic multi-year mean; residuals are computed before spatial aggregation.
- The primary anomaly score is the absolute residual standardized by the training-only between-year spread; the signed raw EVI2 residual is retained.
- Training residuals are cross-fitted by leaving one training year out.
- The OU timescale and stationary residual scale are fitted only from cross-fitted training residuals. OU innovation scoring is a **separate PINN-project extension**, not attributed to Zhao et al.; it is exported alongside, never instead of, the primary raw-residual score.
- Evaluation years are disjoint from training years. No extrapolation beyond common training support is allowed.

### End-to-end runner

- `scratch/pixel_a2_pipeline.py` runs A1-DOY, A2-DAE and A2-AGDD for each pixel and writes held-out raw-residual score arrays, separate OU-innovation score arrays, signed residuals and anchor diagnostics.
- `scratch/local_tools/run_local_pipeline.py` now runs pixel extraction and the pixel-level benchmark after Stage-0/Stage-1 integrity checks.
- A run with no finite held-out AGDD scores is reported as `blocked_no_finite_agdd_scores`. Any finite score is reported only as `finite_scores_present_review_required`; the manifest explicitly sets `archive_acceptance=NOT_EVALUATED` and reports field/pixel coverage. A finite score is not a pass.

## 3. Known scientific and operational limitations

1. **Crop-domain transfer:** the published WISE HLS validation concerns corn and soybean in the U.S. Corn Belt. It is not validated for KSC crop calendars, management or crop types.
2. **Cadence:** the published WISE configuration used routine HLS observations at roughly 3–4-day revisit. The MPC subset may be substantially sparser. The implementation fails to produce an anchor when local support is insufficient, but archive-level cadence and anchor coverage still require measurement.
3. **Emergence semantics:** WISE detects satellite green-up, not physiological emergence. The resulting DAE is therefore days after a green-up proxy unless independently calibrated.
4. **Cycle model:** one anchor per calendar year is currently retained, and its DAE/AGDD record is capped at that calendar year's end. This avoids assigning future-year observations to a held-out season but may truncate crops whose growth cycle crosses New Year. Multiple ratoon/planting cycles in one year require an explicit multi-cycle key and must not be silently merged.
5. **Retrospective anchor:** the default WISE candidates are detected from the complete calendar-year NDVI series, and the momentum criterion uses the post-candidate season. OU innovations are sequential after the anchor, but this default anchor itself is not online/causal.
6. **Online anchor validation:** the optional `online_trailing` mode uses only past observations and scores A2 from confirmation onward. It has synthetic prefix-invariance tests, but its thresholds, cadence sensitivity and crop-domain transfer still require real KSC validation before operational early-warning claims.
7. **AGDD:** the current Stage-1 daily AGDD uses the project base temperature (9 °C) and is cumulative from the archive start. The pixel pipeline rebases it at the green-up date. Crop-specific validity of that base temperature and the daily weather provenance still need audit.
8. **Exact paper reproduction:** the available abstract and secondary metadata confirm the three alignment arms but do not fully specify every binning, interpolation and scaling decision. This implementation is transparent and reproducible, but should not be called an exact Zhao et al. reproduction.
9. **SAR scope:** Sentinel-1 GRD/RTC is not yet used by these optical A1/A2 arms. It remains a separate future modality; no SAR fusion claim is made here.
10. **No G2 promotion:** historical AC-20 scores, frozen thresholds, the G2 owner verdict and the G3 prohibition remain unchanged. The new benchmark requires a separately registered evaluation and owner review.

## 4. Local outputs

The integrated local pipeline now writes:

- `pixel_series/pixel_series_manifest.json`
- `pixel_a2/pixel_a2_manifest.json` — includes the exact anchor detector parameters, event-selection rule, temporal mode and score-start boundary
- `pixel_a2_review.md` — compact non-gating summary of calibration, cadence, anchor and score coverage
- `pixel_a2/field_<id>_a2_scores.npz` (primary `score_doy/dae/agdd`; separate `score_dae_ou/score_agdd_ou`; signed residual arrays)
- `pixel_a2/field_<id>_a2_diagnostics.json` (all WISE candidates, selected anchors and coverage counts)

The score arrays are pixel-indexed by the stored row/column coordinates and acquisition dates. Pixel cubes, tensor inputs, score arrays and anchor diagnostics are SHA256-checked or recorded in manifests. They are not yet a validated map product.

### Integrated local command

After the Stage-1 daily weather batch manifests have been prepared, the complete read-only runner is:

```bash
python scratch/local_tools/run_local_pipeline.py \
  --archive /path/to/mpc_clear_farms_subset_2020_2025 \
  --zarr /path/to/hls_zarr \
  --roi /path/to/Farms_subset.geojson \
  --weather-dir /path/to/weather_stage1 \
  --out-dir scratch/results/local_run \
  --expected-fields 32 \
  --a2-test-year 2025 \
  --a2-anchor-mode retrospective_wise
```

To test the separate past-only extension, repeat with `--a2-anchor-mode online_trailing` and a different `--out-dir` so the two anchor modes do not overwrite each other's artifacts.

The runner stops on Stage-0/Stage-1 integrity failures. A successful pipeline exit does not imply a successful A2 benchmark: inspect `pixel_a2_status`, `pixel_a2_coverage`, `pixel_a2_archive_acceptance`, `pixel_a2_agdd_fits`, per-year anchor/event coverage, multi-event pixel counts, finite score coverage, `pixel_a2_review.md` and the A2 manifest. The review report is diagnostic only and never promotes a run to pass. A run with no finite held-out AGDD score coverage is explicitly blocked, not passed. The runner reports fitted pixels, selected anchors, candidate events and finite scored-pixel/date coverage separately.

## 5. Synthetic verification

The implementation passed GitHub Actions run [48737530098](https://github.com/Mahdikalantari555/PINN/actions/runs/48737530098), on commit `a9b0ebb9`:

- Stage-1 and diagnostic contracts: 66 passed (including separate raw-residual/OU score checks, training-only S30-to-L30 calibration, calibration rejection/fallback, per-year residual diagnostics, phase-shift negative control, online-anchor prefix-invariance/confirmation gating, explicit anchor configuration, and non-gating archive-review report generation).
- Synthetic PIML lab: 112 passed, 2 skipped.
- Stage-0 fixtures: 25 passed, 1 skipped.
- All CPU smoke steps completed successfully.
- Tests cover retrospective WISE scalar/vector parity, online past-only smoothing and prefix invariance, confirmation-gated online A2 scoring, first-confirmed anchor selection, annual cycle boundaries, missing/cloud observations, flat-series rejection, per-pixel QA extraction, training-only sensor calibration and L30 fallback cadence, multi-year A1/A2 arms, OU held-out scoring, no-extrapolation, input provenance, hashed output artifacts, full local-runner integration, coverage-review status, and the archive-review report.

This verifies code contracts on synthetic fixtures only. It does **not** validate the WISE transfer, anchor coverage, reflectance/date quality or baseline performance on the actual MPC archive. The per-field diagnostics now report WISE event counts, selected-anchor coverage, pixels with multiple events and finite held-out score coverage so these can be audited in the first real-archive run.

## 6. Acceptance criteria still open

- Execute the integrated pipeline on the actual 996-scene MPC archive and inspect the pixel-cube, cadence, WISE-anchor and per-arm coverage reports.
- Validate retrospective WISE and online trailing-anchor detectors, their thresholds and prefix-causal behavior on representative KSC pixel trajectories; document where they fail.
- Verify Stage-1 temperature units, 9 °C base-temperature suitability and AGDD coverage/rebasing.
- Audit per-field S30-to-L30 calibration support, coefficients, RMSE and fallback frequency on the real archive, including seasonal residuals; the synthetic tests do not establish that each KSC field has enough overlap.
- Confirm the one-cycle-per-calendar-year assumption or implement explicit multiple-cycle support.
- Register a new A1/A2-vs-M0 benchmark before comparing scores or changing any scientific verdict.

## References

- Zhao, H., Gao, F., Anderson, M., Cirone, R., & Chang, G. J. (2025). *Improving crop condition monitoring using phenologically aligned vegetation index anomalies – A case study in central Iowa*. International Journal of Applied Earth Observation and Geoinformation, 139, 104526. [https://doi.org/10.1016/j.jag.2025.104526](https://doi.org/10.1016/j.jag.2025.104526)
- Gao, F. et al. (2021). *Towards Routine Mapping of Crop Emergence within the Season Using the Harmonized Landsat and Sentinel-2 Dataset*. Remote Sensing, 13(24), 5074. [https://doi.org/10.3390/rs13245074](https://doi.org/10.3390/rs13245074)
- Gao, F. et al. (2020). *A within-season approach for detecting early crop stage of corn and soybean using high temporal and spatial resolution imagery*. Remote Sensing of Environment, 242, 111752. [https://doi.org/10.1016/j.rse.2020.111752](https://doi.org/10.1016/j.rse.2020.111752)


## 7. Operational preflight (implementation in progress)

A separate read-only preflight command is being added under the OpenSpec change
openspec/changes/real-mpc-readiness/. It checks the archive product inventory,
GeoJSON field identities/geometries, the audited HLS Zarr grid, the Stage-0
source/Zarr comparison, and all four Stage-1 weather manifests before pixel
extraction begins.

Environment and command (run from the repository root on the workstation):

    micromamba activate geo
    python -c "import numpy, zarr, rasterio, geopandas, xarray, pandas, scipy; print(\"geospatial environment OK\")"

Then run preflight:

    python scratch/local_tools/preflight_local_pipeline.py --archive /path/to/mpc_clear_farms_subset_2020_2025 --zarr /path/to/hls_zarr --roi /path/to/Farms_subset.geojson --weather-dir /path/to/weather_stage1 --expected-fields 32 --output-root scratch/preflight_root --report scratch/results/preflight/preflight.json

The report path and `--output-root` must be outside all source input roots. The report validates per-sensor band/time dimensions, strictly increasing unique acquisition dates and data/Fmask grid agreement. It includes estimated peak RAM, estimated output bytes, available RAM and free disk; the date-axis estimate uses the sum of L30 and S30 counts as a conservative upper bound. These are planning estimates, not hard guarantees. The integrated runner also rejects non-empty output directories; use a fresh, unique `--out-dir` for every run rather than overwriting old artifacts. A successful runner emits `artifact_inventory.json` with verified paths, sizes and SHA-256 hashes for stage outputs. Exit code 0 means only
that the input contracts passed; exit code 2 means preflight is blocked. The
blocked report includes the error class and message when a report path was
provided. The command does not download data, create pixel cubes, train models,
or alter the archive.

**Status:** preflight now includes conservative peak-RAM/free-disk estimates; the runner writes stage outputs atomically, rejects stale output folders, verifies field artifacts against their hashes, and emits `artifact_inventory.json`. Latest-head CI [48742539184](https://github.com/Mahdikalantari555/PINN/actions/runs/48742539184) passed: 112 Synthetic Lab (+2 skipped), 25 Stage-0 (+1 skipped), 72 Stage-1/runner, 17 preflight; compile and all CPU smoke steps passed. The passing run includes Zarr date-axis uniqueness/Fmask-grid checks and the corrected L30+S30 union-date resource estimate. Actual GeoPandas/Zarr/archive/weather integration is not yet verified. Stage-0 is an I/O-heavy full archive audit and is currently repeated by the integrated runner after preflight. Resolve every preflight blocker before invoking the full runner. Preflight
success does not replace the first controlled real-archive run or the mandatory
A2 anchor/coverage/scientific review.

## First real-archive execution (2026-12-11) — evidence, not acceptance

Owner-authorized G1 execution on the actual MPC archive, HLS Zarr, `Farms_subset.geojson`
and the four verified Stage-1 weather manifests. Preflight **PASSED** on 32/32 fields
(`scratch/results/preflight/preflight.json`, git `bef01b0`). Two real blockers were found
and fixed with regression tests: zarr 3.1.6 `Array` has no `__len__` (`bef01b0`), and the
previous-runs per-lead leading edge is genuinely absent rather than a gap (`af8fa4f`).
No physics, equation, threshold, or gate was changed.

| Axis | Retrospective WISE | Online trailing |
|---|---|---|
| Output dir | `scratch/results/local_run_wise_retrospective_v2` | `scratch/results/local_run_online_trailing` |
| Exit / wall / stderr | 0 / 794 s / empty | 0 / 958 s / empty |
| Artifact integrity | `verified`, 106 artifacts | `verified`, 106 artifacts |
| `pixel_a2_status` | `blocked_no_finite_agdd_scores` | `finite_scores_present_review_required` |
| Held-out AGDD fields | 0 / 32 | **32 / 32** |
| Held-out AGDD pixels | 0 / 4198 | **4189 / 4198 (99.79%)** |
| Fits (DOY/DAE/AGDD) | 4198 / 0 / 0 | 4198 / 4197 / 4196 |
| 2025 anchors / events | 0 / 0 | 4198 / 21991 |
| Archive acceptance | `NOT_EVALUATED` | `NOT_EVALUATED` |

**Retrospective blocker (not a code error).** MACD up-crossings exist in every year
(field 184: 942 in 2020, 1213 in 2025), but the fixed `momentum_threshold=0.01` exceeds
the later-year positive-MACD amplitude (field 184 max 0.0161 in 2020 vs 0.0063 in 2021
and 0.0070 in 2025). Anchor counts by year: 2020=969, 2021=41, 2022=0, 2023=11,
2024=0, 2025=0; `skipped.no_test_year_anchor=4198`. Lowering the threshold would tune
on the held-out year and is **not authorized**; owner decision required.

**Held-out score evidence (online arm).** Field 184 on the 111 dates of 2025:
`score_agdd` finite 8385/14097 cells (min 4.0e−4, max 6.89, median 0.433);
`score_agdd_ou` finite 8385/14097 (min 3.2e−7, max 4.47, median 0.560).
These are diagnostic score magnitudes, **not** accuracy, skill, or stress evidence.

**Open scientific risk (both arms require review).** `multi_event_pixels` in the online
arm is 4187/4198 for 2025 (and 4198/4198 for 2020). A single dominant cycle per
calendar year is therefore not supported by these detectors; Research/44 §4 declares
that the benchmark is blocked until cycle identity is resolved. Nothing in this section
promotes either arm to G2, L3, or an operational early-warning claim. Claim rung stays
**L2 relative** at most, with archive acceptance `NOT_EVALUATED`.
