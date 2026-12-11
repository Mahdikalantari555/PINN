# Tasks

## P0 — Contract and preflight
- [x] P0.1 Implement standalone preflight CLI for archive/Zarr/ROI/weather roots. (CI-verified on fixtures; real archive not run.)
- [x] P0.2 Validate L30/S30/S1 product directories and inventory scene counts/date ranges.
- [x] P0.3 Implement GeoJSON parse, CRS, unique OGC_FID, expected field count and valid/non-empty geometry checks. (Real ROI schema still owner-verified.)
- [x] P0.4 Validate Zarr read-only open, required L30/S30 arrays, band/time dimensions, strictly increasing unique time axes, Fmask grid match and audited EPSG:32639 grid contract.
- [x] P0.5 Reuse Stage-0 audit and fail-closed report validation.
- [x] P0.6 Verify all four Stage-1 weather manifests, field coverage, file hashes, units and contiguous time axes.
- [x] P0.7 Emit JSON success/blocked reports with warnings, versions, provenance and inventory; error identifiers are surfaced from validators.
- [x] P0.8 Add fixture tests for success and failure paths: valid/invalid ROI, missing weather manifest, missing Zarr array/grid/time-axis/Fmask-grid mismatch, Stage-0 rejection, inventory and output-path failures.

## P1 — Integrated runner hardening
- [x] P1.1 Run integrated runner regression tests; 68 Stage-1/runner tests pass in CI.
- [x] P1.2 Prevent output directory from equaling, nesting inside, or being an ancestor of archive/Zarr/ROI/weather input roots.
- [x] P1.3 Add reusable atomic writers for CSV/JSON/Markdown/NPZ outputs across all stages; stale-output prevention is enforced by requiring an empty output directory. CI run 48742539184 passed.
- [x] P1.4 Define safe rerun policy: non-empty output directories are rejected; each run requires a fresh output directory. Resume/overwrite is intentionally unsupported.
- [ ] P1.5 Add bounded-memory/chunking checks. [x] Add conservative per-field RAM and output-size estimates plus available-RAM/free-disk diagnostics to preflight; estimates still need validation against actual KSC ROI/Zarr.
- [x] P1.6 Verify per-field pixel/A2 artifacts against manifest SHA-256, verify stage outputs are non-empty, and emit artifact_inventory.json. CI run 48742539184 passed.

## P2 — Scientific archive diagnostics (no threshold tuning)
- [ ] P2.1 Execute first real Stage-0 audit and inspect HLS/S1 inventory, grids, QA, nodata and radiometry.
- [ ] P2.2 Inspect optical cadence and per-field valid-pixel coverage.
- [ ] P2.3 Inspect per-field L30/S30 calibration support, coefficients, residuals and fallback frequency.
- [ ] P2.4 Inspect retrospective WISE candidate/selected anchor coverage and online trailing confirmation coverage.
- [ ] P2.5 Verify AGDD temperature units, 9°C base-temperature assumption, daily coverage and rebasing.
- [ ] P2.6 Test the one-calendar-year/one-cycle assumption; stop and design explicit multi-cycle identifiers if invalid.
- [ ] P2.7 Register A1-DOY/A2-DAE/A2-AGDD benchmark protocol before interpreting comparative skill.

## P3 — Release gate and owner handoff
- [ ] P3.1 Run clean-environment installation and full fixture/CI suite.
- [ ] P3.2 Run preflight on owner machine and resolve every blocker.
- [ ] P3.3 Run retrospective WISE into a fresh output directory.
- [ ] P3.4 Run online trailing as a separate experiment/output directory.
- [ ] P3.5 Review all reports; block runs with no finite held-out AGDD score coverage or inadequate anchor/calibration coverage.
- [ ] P3.6 Update Research/43 and done.md with real-archive evidence, limitations and exact artifact paths.
- [ ] P3.7 Update todo.md with the next agent's exact next action whenever work pauses.

## Exit criteria
Software readiness requires P0, P1 and P3.1 complete. Real-data execution readiness additionally requires P3.2. Scientific acceptance is separate and requires P2 plus owner review; successful execution alone is never scientific validation.


## Implementation checkpoint — 2026-12-11

- CPU CI run 48739960272 passed: Synthetic Lab 112 passed / 2 skipped; Stage-0 25 passed / 1 skipped; Stage-1 + runner 68 passed; preflight tests 9 passed; changed modules compiled; all CPU smoke steps passed.
- CI URL: https://github.com/Mahdikalantari555/PINN/actions/runs/48739960272
- The preflight end-to-end path is exercised with mocked Stage-0/Zarr/weather contracts. Actual GeoPandas parsing, xarray/Zarr reading, raster inventory and owner-local weather manifests have not yet been executed against the MPC archive.
- P0.8 remains open: add direct fixture coverage for malformed ROI, absent weather manifests, missing Zarr arrays/grid mismatch and Stage-0 rejection.
- P1.3–P1.6 remain open: runner atomic outputs, stale-output policy, resumability and resource/disk controls.
- Owner-local real-archive run remains a hard gate. A passing preflight on fixtures is not evidence that the actual archive passes.


## Latest implementation checkpoint — 2026-12-11

- CPU CI run 48740640435 passed: Synthetic Lab 112 passed / 2 skipped; Stage-0 25 passed / 1 skipped; Stage-1 + runner 70 passed; preflight 15 passed; compile and all CPU smoke steps passed.
- CI URL: https://github.com/Mahdikalantari555/PINN/actions/runs/48740640435
- Runner now rejects non-empty output directories to prevent stale artifacts being mixed with a new run. Top-level generated reports use atomic replacement.
- Remaining software work: extend atomic writes to all stage outputs, resource/disk estimates, and full output artifact inventory verification.
- Remaining owner-only work: execute preflight and the controlled A1/A2 runs against the actual MPC archive, Zarr, ROI and weather files.


## Implementation checkpoint — 2026-12-11 (second hardening pass)

- Atomic writes now cover field CSVs, pixel cubes, Stage-1 tensor/QA/manifest, A2 score cubes/diagnostics/manifest, and runner reports.
- Runner verifies pixel/A2 manifest file hashes and all major stage artifacts before writing success summary; emits a SHA-256 inventory.
- Preflight reports estimated per-field peak RAM, total pixel output size, available RAM and free disk; this is a conservative estimate and must be compared with the first real run.
- Weather-manifest SystemExit is converted into a structured preflight blocker instead of an uncaught traceback.
- CPU CI run 48742036930 was queued/in progress at checkpoint; do not mark this pass green until final conclusion is success.

- Resource estimate correction: use the sum of L30 and S30 acquisition counts as a conservative upper bound for the union date axis, not the larger sensor count.

- Final latest-head CI [48742539184](https://github.com/Mahdikalantari555/PINN/actions/runs/48742539184): 112 Synthetic Lab passed / 2 skipped; 25 Stage-0 passed / 1 skipped; 72 Stage-1/runner passed; 17 preflight passed; compile and all CPU smoke steps passed.
