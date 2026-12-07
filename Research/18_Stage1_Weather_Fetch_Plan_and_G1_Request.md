# Stage-1 Weather Fetch Plan & G1 Authorization Request

**Date:** 2026-12-07
**Type:** `[design-only]` plan and request — **no weather data has been fetched, no G1 execution has
been authorized, no diagnostic has been run.**
**Status:** Stage 1 is *declared* in `AGENTS.md` / `MEMORY.md` §2; it remains `absent` in practice
until the owner authorizes `G1`, the files are downloaded and provenance-verified.
**Claim ceiling:** L2 (unchanged; L3/L4 need `Stage 3` field records).

**Update 2026-12-07:** Owner granted **G1 — Option A** (this document's §5(a)). See `Research/20_G1_Authorization_2026-12-07.md` for the recorded scope and hard limits. Nothing has been executed in the cloud sandbox; the workstation fetch/execution procedure in §3 now applies. Endpoints/models must be re-verified at fetch time per §6.

---

## 1. Why this plan exists

`Stage 0` (the HLS zarr) supports optical indices and gap-aware latent dynamics but cannot support
thermal-time (`AGDD`), `FAO-56` soil-water prior `s_prior`, or any genuine forecast-based early
warning. The `PISSM` design (`Research/14_`) and frozen protocol (`Research/15_`) require a declared,
provenance-verified weather extension. This document records **how** that extension would be
fetched and **what authorization is required first**, without performing either.

Source facts below come from the already-fetched official-docs entry in
`Research/13_External_Search_Literature_Log.md` (line 48); no new web lookup was performed for this
plan.

---

## 2. Declared sources and exact contracts

### 2.1 Historical weather — `w_{≤t}` (causal nowcast)

- **API:** Open-Meteo Historical Weather API, `/v1/archive`.
  Docs: `https://open-meteo.com/en/docs/historical-weather-api`
- **Models:** `ERA5-Land` (0.1°, 1950+) and `ECMWF IFS` (9 km, 2017+); `ERA5` (0.25°, 1940+) as
  coarser cross-check only.
- **Variables:** `temperature_2m` (T2m), `relative_humidity_2m` (RH), VPD, `et0_fao_evapotranspiration`
  (FAO-56 PM ET0), shortwave/longwave radiation, precipitation, wind speed; `tcwv` on IFS/forecast.
- **Coverage needed:** 2020-01-01 → 2025-12-31 (covers zarr 2020-01-05 → 2025-12-30).
- **Use:** `w_{≤t}` only — AGDD (cardinal 9/32/45 °C), `f_T`, `s_prior`, optional IMW LST → CWSI_LST
  (derived cue, never an input/target). No value strictly after `t` may enter a causal decision.

### 2.2 Published forecasts — `w_fcst_{t+1:t+h}` (genuine early warning)

- **API:** Open-Meteo Previous Runs / Single Runs.
  Docs: `https://open-meteo.com/en/docs/historical-forecast-api`, `https://open-meteo.com/en/docs/ecmwf-api`
- **Model:** `ECMWF IFS HRES` (9 km), fixed `1–7 d` lead-time archived forecasts.
- **Coverage:** **March 2024 onward only** (other models start April 2026).
- **Use:** leak-free `true_forecast_risk` for 2024-03 → 2025-12 dates.
- **Anti-leakage guard:** the Historical Forecast API stitches only the *initial hours* of runs. It
  must **never** be relabelled as a multi-day forecast. For 2020–2023 the only admissible labels are
  `causal_nowcast_early` (`w_{≤t}`) or an explicitly named `forecast_proxy_perturbed`; neither is a
  forecast claim.

### 2.3 Station alternative (optional, not assumed)

- Amir Kabir station data may replace or cross-check reanalysis **only if obtained and separately
  provenance-verified**. Until then it is `absent`.

---

## 3. Fetch procedure (to be executed only after G1 authorization)

1. **Confirm authorization** — owner grants `G1` (§5) in writing; record the decision in `MEMORY.md`
   §3 and `openspec/changes/pinn-identifiability-first-gates/tasks.md`.
2. **Write a provenance record before any fetch** under `Data/Processed/satellite/weather_stage1/`
   (new, PINN-owned path — never `../Data/` or `thesis_implementation`):
   `source_url`, API/model, `resolution`, `coverage`, `units/scale`, `variables`,
   `alignment` (nearest-neighbour to zarr grid 100×164, EPSG:32639; daily aggregation to scene
   dates), `license/attribution`, fetch timestamp UTC, `git_sha`, and `sha256` of every downloaded
   file.
3. **Fetch with the `geo` env only:**
   `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 <script>` with
   `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`; CPU-only, bounded, chunked.
4. **Ship a `--smoke` mode** that fetches a single month / single point, plus `pytest` checks for:
   variable units/ranges, no `NaN` silently filled, date alignment to zarr acquisitions, and a
   strict `absent` result for any requested forecast lead before 2024-03.
5. **Verify before use:** re-read the downloaded files, assert coverage/grid/units against the
   provenance record, assert hash match, assert no `>t` leakage in the causal tensor, and only then
   mark Stage 1 `verified` in `MEMORY.md` §2 (until then it stays `declared`/`absent`).
6. **Never** mix model-derived ET/CWSI products into inputs or validation references
   (`AGENTS.md` scientific/data traps); derived `ET0`/`s_prior` are process drivers, not ground truth.

---

## 4. Open questions for the owner (before fetch)

- **Q1.** Fetch ERA5-Land (0.1°) and IFS (9 km) both, or IFS alone? IFS has `tcwv` and finer
  resolution but starts 2017 (still covers 2020+).
- **Q2.** Accept Open-Meteo's `et0_fao_evapotranspiration` directly, or recompute FAO-56 PM from
  T2m/RH/radiation/wind for transparency?
- **Q3.** Grid alignment: nearest station-to-field centroid vs. bilinear over the 100×164 grid?
  (Affects the `Research/15_` §4 pixel/zonal tensor schema.)
- **Q4.** Is Amir Kabir station data obtainable, or should reanalysis stand as the sole Stage 1?

These are recorded here, not guessed at (per `AGENTS.md` "ask, don't guess").

---

## 5. G1 Authorization Request (owner decision needed)

**Requested:** explicit written authorization to execute `G1` — read-only diagnostic execution on
the local zarr and declared Stage-1 weather, per `OpenSpec 5.2` and `todo.md §B`.

**Scope of the requested authorization:**

- **In scope:** implement and run vectorized NumPy diagnostics `D2–D8` with bounded
  `ProcessPoolExecutor` (`OMP/OPENBLAS/MKL_NUM_THREADS=1`, `≤ 6–8` workers); `AC-16` future-
  perturbation invariance (`ε = 1e−6`); `Stage 0` and `Stage 1` feasibility; `G4` negative controls
  (harvest-vs-stress confusion); `G5` thermal admission (`ΔT`, strict admissibility, optional IMW
  `CWSI_LST` as derived cue); early-warning ablations (`A2`, `PISSM-Opt`, `PISSM-Full`,
  `PISSM+BOCPD`, `>=2-pass`, internal `Stage 1 EnKF`); produce a signed `G2` feasibility report.
- **Read-only guarantee:** diagnostics consume `hls_farms_subset_2020_2025.zarr`, `Farms_subset.geojson`,
  and (once fetched and verified) Stage-1 weather in read-only mode. Production detectors,
  checkpoints, `cycles/` outputs, `splits_locked.json`, `holdout_manifest.json`, and all files under
  `../thesis_implementation/` stay **untouched**. No result is written back into those artifacts.
- **Fail-closed:** missing/hash-mismatched inputs abort with non-zero exit; no synthetic fallback,
  no silent smoke-mode substitution, no `NaN`-filled placeholders.
- **Claim boundary:** all diagnostic outputs labelled L2; no water-vs-salinity diagnosis; no
  validation against model-derived products of the same forcing family; estate-replication caveat
  (all 32 fields contiguous) stated in the `G2` report.
- **Not included:** `G2` decision, `G3` production implementation, any edit to the sibling spec,
  any Stage 2/3 work.

**Owner response options:** (a) grant with the above scope; (b) grant Stage-1 fetch only, defer
`D2–D8`; (c) defer both. Record the choice in `MEMORY.md` §3 and `todo.md`/`done.md` before action.

---

## 6. Claim boundary and reproducibility

- **Claim level:** `[design-only]`. No numbers in this document are measured results; the only
  quantitative facts are documented API resolutions/coverage from `Research/13_` line 48.
- **When executed, every run must record:** command, `geo` env + seed(s), data paths + hashes,
  `git_sha`, output paths, wall time, n, date range, and claim rung (L2) — per `AGENTS.md`.
- **Residual risk:** Open-Meteo API terms, variable names, and model availability can change.
  Re-verify against the official docs at fetch time and update `Research/13_` if any detail differs.

---

**Artifact:** `/home/mahdi/RS/Thesis/PINN/Research/18_Stage1_Weather_Fetch_Plan_and_G1_Request.md`
**No data fetched, no G1 execution performed — no fabrication.**
