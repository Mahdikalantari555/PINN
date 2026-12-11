# Tasks

## P0 — Contract and preflight
- [ ] P0.1 Implement standalone preflight CLI for archive/Zarr/ROI/weather roots.
- [ ] P0.2 Validate L30/S30/S1 product directories and inventory scene counts/date ranges.
- [ ] P0.3 Validate GeoJSON parse, CRS, unique OGC_FID, expected field count and valid/non-empty geometries.
- [ ] P0.4 Validate Zarr read-only open, required L30/S30 arrays, dimensions and audited EPSG:32639 grid contract.
- [ ] P0.5 Reuse Stage-0 audit and fail-closed report validation.
- [ ] P0.6 Verify all four Stage-1 weather manifests, field coverage, file hashes, units and contiguous time axes.
- [ ] P0.7 Emit JSON report with stable check IDs, warnings, blockers, versions, provenance and inventory.
- [ ] P0.8 Add fixture tests for success and each failure path.

## P1 — Integrated runner hardening
- [ ] P1.1 Run integrated runner regression tests and inspect all input/output path assumptions.
- [ ] P1.2 Prevent output directory from equaling or nesting inside archive/Zarr/ROI/weather input roots.
- [ ] P1.3 Add atomic writes and prevent stale outputs being mistaken for current outputs.
- [ ] P1.4 Verify deterministic rerun behavior and explicit overwrite/resume policy.
- [ ] P1.5 Add bounded-memory/chunking checks and clear disk/RAM estimates for 32 fields.
- [ ] P1.6 Verify every produced artifact against manifest hashes and report missing/empty artifacts.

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
