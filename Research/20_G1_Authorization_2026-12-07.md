# G1 Authorization Record — 2026-12-07

**Status:** `G1` **GRANTED** by the owner in the project session on 2026-12-07 (recorded; not executed in the cloud sandbox).  
**Basis:** owner explicitly selected **Option A** of `Research/18_Stage1_Weather_Fetch_Plan_and_G1_Request.md` §5 (scope recorded below).
**Claim ceiling:** **L2** unchanged. This is a diagnostic-execution authorization, not a feasibility verdict (`G2`) and not an implementation authorization (`G3` remains **FORBIDDEN**).

## Scope granted (Option A)

Per `Research/18_` §5 requested scope, in read-only mode:

1. Fetch and hash-log **Stage 1** weather from Open-Meteo per the declared plan:
   - Historical Weather API (`/v1/archive`, `ERA5-Land` + `ECMWF IFS` per tentative Q1 = **both**, `Research/19_`), 2020-01-01 → 2025-12-31, for `w_{≤t}` (`causal_nowcast_early`);
   - `et0_fao_evapotranspiration` accepted directly (tentative Q2);
   - grid alignment = **nearest** field centroid (tentative Q3);
   - Amir Kabir station remains **absent/unknown** (tentative Q4);
   - Previous Runs / ECMWF IFS HRES `1–7 d` leads from **2024-03** onward for leak-free `true_forecast_risk` only; 2020–2023 stays `causal_nowcast_early`/`forecast_proxy_perturbed`.
2. Build the read-only pixel/zonal input tensor (`Research/15_` §4).
3. Implement and run vectorized NumPy diagnostics `D2–D8` with bounded workers (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), incl. `AC-16` (`ε = 1e−6`).
4. `Stage 0` + `Stage 1` feasibility; `G4` harvest/negative controls; `G5` thermal admission; early-warning ablations (`A2`, `PISSM-Opt`, `PISSM-Full`, `PISSM+BOCPD`, `>=2-pass`, internal `Stage 1 EnKF`).
5. Produce a **signed `G2` feasibility report** (`D1–D8`, L2 boundary, estate-replication caveat).

## Hard limits (unchanged)

- Read-only on `hls_farms_subset_2020_2025.zarr`, `Farms_subset.geojson`, and fetched Stage-1 weather. No writes to the zarr.
- Production detectors, checkpoints, `cycles/` outputs, splits/holdout manifests, and everything under `../thesis_implementation/` stay **untouched**.
- No `LAI`, no `METRIC`-as-input, no Landsat C2 L2 `ST_B10`.
- No causal water-vs-salinity diagnosis; no field-accuracy claim until `Stage 3` records exist.
- Fail-closed: missing/hash-mismatched inputs abort; no synthetic fallback, no NaN-filled placeholders, no `0h`-stitched Historical Forecast relabeled as multi-day forecast.
- This G1 does **not** decide `G2`; the `G2` verdict is a separate owner decision after the report.
- `G3` production implementation is **not** granted by this record.

## Execution notes / residual risks

- The cloud sandbox cannot reach Open-Meteo nor the local zarr; all fetches/executions happen on the owner workstation (`geo` env). Code prepared in `scratch/local_tools/` (2026-12-07) is written but **has not been run on the real data yet** in the sandbox.
- Open-Meteo endpoints/model availability can change; re-verify at fetch time (`Research/18_` §6) and record exact URLs in the fetch manifest.
- Tentative Q1–Q4 answers (`Research/19_`) are revisable; if any change before execution, update `Research/19_`, `Research/18_`, and this record in the same commit.
- Every run must record: command, env, seed(s), data paths + hashes, `git_sha`, output paths, wall time, date range, and claim rung (L2).

## Record

- 2026-12-07 — owner granted **Option A** during the agent session (ask_user answer `g1_scope=a`); recorded here by the agent. If the owner wants a different scope, supersede this record explicitly rather than editing silently.
