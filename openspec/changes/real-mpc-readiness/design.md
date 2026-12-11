# Design: Real MPC Readiness

## Execution contract
1. Preflight is a separate, read-only command. It validates prerequisites and emits diagnostics. It does not extract pixel cubes or fit A1/A2.
2. Stage 0 remains the authoritative source-vs-Zarr and raster integrity audit. Reuse its existing fail-closed validator.
3. Stage 1 verifies all four weather batch manifests and their hashes, units, time axes and field coverage using the existing tensor-builder contract.
4. ROI/Zarr checks validate expected farm count, unique IDs, valid geometries, declared CRS and audited Zarr spatial shape/arrays. Never infer a replacement affine or reproject source data.
5. Run remains a separate explicit command. Preflight success means only declared inputs passed software/data-contract checks, not that A2 has sufficient anchors or useful skill.
6. Review remains mandatory: inspect archive acceptance, anchor/event coverage, finite held-out scores, calibration support and baseline comparisons. No automatic PASS is inferred from process exit code.

## Failure semantics
- Return code 0: all preflight checks completed with no blockers.
- Return code 2: one or more blockers; include a stable check identifier and remediation.
- A missing required input is never downgraded to a warning.
- Preserve exception class and check identifier in the report.

## Resource policy
Numerical-library thread limits remain one thread as set by local-tools shared module. Preflight must not load full pixel cubes. Stage-0 raster audit is I/O intensive; report progress by product and never run multiple full audits concurrently.

## Provenance
Record absolute input paths, relevant file hashes (ROI and weather manifests), git revision, Python and key geospatial-library versions, UTC timestamp, expected/observed field counts, sensor scene counts/date ranges, Zarr dimensions and Stage-0 report. Never commit generated outputs or raw data.

## Safety and scope
The A1/A2 pipeline is read-only against source inputs. Keep output paths separate from input roots. Do not edit canonical cycles, production detectors, checkpoints, RADIANT or PISSM physics. G2 rejected PISSM-Full and G3 remains forbidden; this change does not reopen those decisions.
