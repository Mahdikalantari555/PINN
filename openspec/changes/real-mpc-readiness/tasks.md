# Tasks

## P0 — Contract and preflight
- [x] P0.1 Implement standalone preflight CLI for archive/Zarr/ROI/weather roots. (CI-verified on fixtures; real archive verified 2026-12-11 — PASSED, `scratch/results/preflight/preflight.json`.)
- [x] P0.2 Validate L30/S30/S1 product directories and inventory scene counts/date ranges.
- [x] P0.3 Implement GeoJSON parse, CRS, unique OGC_FID, expected field count and valid/non-empty geometry checks. (Real ROI schema still owner-verified.)
- [x] P0.4 Validate Zarr read-only open, required L30/S30 arrays, band/time dimensions, strictly increasing unique time axes, Fmask grid match and audited EPSG:32639 grid contract.
- [x] P0.5 Reuse Stage-0 audit and fail-closed report validation.
- [x] P0.6 Verify all four Stage-1 weather manifests, field coverage, file hashes, units and contiguous time axes.
- [x] P0.7 Emit JSON success/blocked reports with warnings, versions, provenance and inventory; error identifiers are surfaced from validators.
- [x] P0.8 Add fixture tests for success and failure paths: valid/invalid ROI, missing weather manifest, missing Zarr array/grid/time-axis/Fmask-grid mismatch, Stage-0 rejection, inventory and output-path failures.

## P1 — Integrated runner hardening
- [x] P1.1 Run integrated runner regression tests; latest Stage-1/runner suite has 72 passing tests in CI.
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
- [x] P3.1 Run clean-environment installation and full fixture/CI suite; latest-head CI 48742792755 passed.
- [x] P3.2 Run preflight on owner machine and resolve every blocker. (2026-12-11: preflight PASSED on actual archive/Zarr/ROI/weather; blockers fixed in `bef01b0` and `af8fa4f` with regression tests.)
- [x] P3.3 Run retrospective WISE into a fresh output directory (2026-12-11, `local_run_wise_retrospective_v2`): exit 0, 794 s, 106 verified artifacts. Scientifically blocked: no 2025 anchors → 0/4198 finite AGDD scores; momentum threshold 0.01 exceeds 2021–2025 MACD amplitude. No threshold changed.
- [x] P3.4 Run online trailing as a separate experiment/output directory (2026-12-11, `local_run_online_trailing`): exit 0, 958 s, 106 verified artifacts, `finite_scores_present_review_required`, AGDD 32/32 fields / 4189/4198 pixels.
- [ ] P3.5 Review all reports; block runs with no finite held-out AGDD score coverage or inadequate anchor/calibration coverage. Retrospective arm BLOCKED (0 finite AGDD scores); online arm has finite coverage but archive acceptance remains `NOT_EVALUATED` and 4187/4198 multi-event pixels flag the single-cycle assumption. Do not promote either arm to scientific acceptance.
- [ ] P3.6 Update Research/43 and done.md with real-archive evidence, limitations and exact artifact paths.
- [ ] P3.7 Update todo.md with the next agent's exact next action whenever work pauses.

## Exit criteria
Software readiness requires P0, P1 and P3.1 complete. Real-data execution readiness additionally requires P3.2. Scientific acceptance is separate and requires P2 plus owner review; successful execution alone is never scientific validation.


## Latest implementation checkpoint — 2026-12-11

- Latest-head CI [48742792755](https://github.com/Mahdikalantari555/PINN/actions/runs/48742792755) passed: Synthetic Lab 112 passed / 2 skipped; Stage-0 25 passed / 1 skipped; Stage-1/runner 72 passed; preflight 17 passed; changed modules compiled and all CPU smoke steps passed.
- Atomic writers cover field CSVs, pixel cubes, Stage-1 tensor/QA/manifest, A2 score cubes/diagnostics/manifest, and runner reports.
- Runner rejects non-empty output directories, verifies per-field manifest hashes and major non-empty stage artifacts, and emits `artifact_inventory.json`.
- Preflight validates archive inventory, ROI, Zarr bands/time/Fmask, Stage-0 and Stage-1 weather manifests; it reports conservative RAM/disk estimates.
- Real MPC archive, Zarr, GeoJSON and weather manifests have not yet been accessed. Owner-local preflight and A1/A2 runs remain the release gate.
