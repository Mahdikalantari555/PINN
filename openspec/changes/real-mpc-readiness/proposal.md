# Real MPC Archive Readiness and Fail-Closed Preflight

## Why
The A1/A2 phenology-aligned pixel pipeline has synthetic integration coverage, but has not yet been executed against the owner-held MPC archive. The current runner starts Stage-0 raster/Zarr auditing and then proceeds into extraction and modeling; there is no dedicated consolidated preflight command.

## Scope
Prepare the existing read-only A1/A2 local pipeline for its first controlled real-archive execution using MPC HLS L30/S30 + Sentinel-1 archive, HLS Zarr, 32-farm GeoJSON and Stage-1 weather manifests.

This is operational hardening only. It does not change scientific equations, WISE/A2 thresholds, model selection, data splits, owner gates or claim levels.

## Requirements
- Provide a dedicated preflight command validating input roots, GeoJSON identity/geometry/CRS, Zarr sensor groups and audited grid, Stage-0 source/Zarr consistency, and all four Stage-1 weather manifests.
- Preflight is read-only against source archive, Zarr, ROI and weather files. It may write a report only to an explicitly selected output path.
- Fail closed with actionable messages; never silently repair, rescale, reproject, fill or infer missing metadata.
- Report inventory, date coverage, scene counts, field count, dependency versions, hashes, warnings and blockers.
- Keep existing runner behavior and scientific outputs unchanged unless a separately tested defect is found.
- Add fixture tests for success, missing inputs, invalid ROI, missing weather manifests, Zarr contract failures and Stage-0 rejection.
- Document clean environment setup, preflight, controlled execution, retry policy, output inspection and the boundary between successful execution and scientific acceptance.

## Non-goals
- No claim that A2 or WISE transfers scientifically to KSC.
- No RADIANT/PISSM mechanistic training, G3 promotion, causal stress attribution or changes to the L2 claim ceiling.
- No automatic data downloads or edits to owner data.
- No Sentinel-1 fusion into A1/A2; S1 is inventoried/audited only.
- No guarantee of zero errors on an unseen real archive; preflight plus a controlled first run is required.

## Acceptance
Complete when preflight and fixture tests pass in CI, the integrated runner remains regression-tested, documentation gives exact commands, and todo.md records owner-only real-archive execution as the remaining external gate.
