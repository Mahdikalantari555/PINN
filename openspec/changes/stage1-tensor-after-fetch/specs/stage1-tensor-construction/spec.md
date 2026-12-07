# stage1-tensor-construction Specification

## Purpose
Produce a verified, leak-free input tensor for PISSM diagnostics.

## Requirements
### Requirement: Verified Stage-1 inputs are mandatory
The builder SHALL refuse to run unless every Stage-1 input file listed in the fetch provenance manifest exists, hashes match, covers the requested window, and carries recorded units.

### Requirement: Causal vs forecast separation is structural
Rows for `true_forecast_risk` SHALL exist only for `t ≥ 2024-03-01` and SHALL reference Previous-Runs files via manifest IDs; 2020–2023 rows SHALL be labelled `causal_nowcast_early` or `forecast_proxy_perturbed` and SHALL NOT carry `w_fcst`.

### Requirement: Sparse acquisitions, daily drivers
Observation channels SHALL be sampled only at acquisition dates; daily drivers SHALL be materialized on a complete daily grid; missing driver days SHALL abort, never be forward-filled.

### Requirement: Same-day dual-sensor collapse
On the 57 dual dates, L30 and S30 SHALL yield one collapsed observation with source tags; diagnostics MUST NOT double-count them.

### Requirement: Reproducible manifest
Every build SHALL write `tensor_manifest.json` containing input hashes, code git_sha, command, env, seeds, and output path; outputs remain untracked.

## Scenario: Missing 2024-03 forecasts
- **WHEN** any Previous-Runs file for 2024-03..2025-12 is absent or hash-mismatched
- **THEN** the builder aborts non-zero and writes no tensor

## Scenario: 2020–2023 forecast request
- **WHEN** a caller requests `true_forecast_risk` rows before 2024-03-01
- **THEN** the builder aborts with an explicit anti-leakage error
