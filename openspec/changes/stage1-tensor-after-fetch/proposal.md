# Stage-1 Tensor (`stage1-tensor-after-fetch`)

**Change ID:** `stage1-tensor-after-fetch`  
**Repository:** `PINN`  
**Status:** implemented 2026-12-07 — tensor built for all 32 fields from verified fetch manifests (`Research/22_`, `scratch/results/local_run/stage1_tensor/`); outputs untracked. Pending owner review before root `tasks.md` update.  
**Claim ceiling:** **L2**. This change builds inputs; it does not evaluate the model.

## Staged data contract
- Stage 0 (verified): `hls_farms_subset_2020_2025.zarr`.
- Stage 1 (declared, verified by fetch step before this change runs): Open-Meteo Historical Weather (`ERA5-Land` + `IFS`, 2020–2025) for `w_{≤t}`; Previous Runs `ECMWF IFS HRES` `1–7 d` from 2024-03 for leak-free `w_fcst`; Amir Kabir station remains `absent` unless separately provenance-verified.
- Stage 2/3: out of scope.

## Why
The model cannot be diagnosed without a single, leak-free, reproducible tensor that joins
observations to causal weather. This change removes ad-hoc joining from the diagnostic
harness and makes the exact anti-leakage split executable.

## What Changes
- New read-only builder: HLS obs (from `field_timeseries.csv`) × nearest-centroid daily weather → `tensor.npz` (git-ignored) + `tensor_manifest.json`.
- Drivers: Keating `f_T` (9/32/45 °C), AGDD, FAO-56 PM ET0 (accepted from Open-Meteo per tentative Q2), VPD, precip, radiation, wind, and `s_prior` placeholder (NaN until a soil-water balance is fitted — never silently filled).
- Split materialization: `causal_nowcast_early` (2020–2025) and `true_forecast_risk` (2024-03+ only), with explicit `forecast_proxy_perturbed` labeling hook for 2020–2023.
- AC-16 precondition: the tensor exposes `t` indices; no value with timestamp `> t` is readable through the causal pathway.
- Provenance re-verify on every build: input file hashes, coverage, units; abort on any mismatch.

## Non-Goals
- No model fitting, no metrics, no plots for supervisor, no `G2`.
- No fetch of weather (that is the local agent's Stage-1 step; if manifests are missing/invalid this change aborts).
- No Stage 2/3 data.
- No `METRIC`, `LAI`, or Landsat `ST_B10`.

## Authorization gates
| Gate | Status |
|---|---|
| G0 | APPROVED (2026-12-06) |
| G1 | GRANTED (2026-12-07, Option A — `Research/20_`) |
| G2 | NOT EVALUATED — produced later by `d2-d8-g2-report` |
| G3 | FORBIDDEN |
