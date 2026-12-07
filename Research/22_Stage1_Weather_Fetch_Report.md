# Stage-1 Weather Fetch Report — 2026-12-07

**Status:** Stage-1 weather **FETCHED and locally verified** for all 32 PINN fields.  
**Authorization:** `G1` granted (`Research/20_G1_Authorization_2026-12-07.md`), with two owner decisions recorded in-session on 2026-12-07 (see §2).  
**Claim ceiling:** **L2 (diagnostic input acquisition only)**. This is **not** a `G2` feasibility verdict and **not** `G3` implementation. No stress, yield, water-vs-salinity, or per-field accuracy claim is made here.  
**Git:** branch `fix/weather-fetch-model-id` from clean `main` HEAD `c2f07cea804380c5927ef9f81bd4cf7ca3e3a50b`. Weather outputs are git-ignored and **not committed**. No push, PR, or merge performed.

---

## 1. Why the first attempt was slow (owner question, answered)

The owner asked why the fetch was taking too much time and pointed out that Open-Meteo supports batch requests. Root causes, in order:

1. **Wrong API identifiers (HTTP 400).** The declared legacy model id `ecmwf_ifs_hres` and variable names `windspeed_10m*` are no longer accepted. Re-verified against `https://open-meteo.com/en/docs/ecmwf-api` on 2026-12-07: the IFS HRES id is **`ecmwf_ifs`** and current names are **`wind_speed_10m` / `wind_speed_10m_max`**. Diagnosis required several read-only probe requests before any real fetch could start.
2. **Sequential fetching (the dominant cost).** The first implementation fetched one field per request: 32 fields × 4 passes = **128 requests**, each pulling up to six years of data.
3. **Open-Meteo rate limits.** Live headers showed `X-RateLimit-Limit: 600`, `X-RateLimit-Remaining: 0`, `X-RateLimit-Window: 60` (minutely) and a separate hourly cap `X-RateLimit-Limit: 5000`, `Retry-After: 309`. Pacing (~10 s sleep per field) added roughly 5 minutes per pass; hitting the hourly cap added a further ~5 minute wait.
4. **Large payloads.** 2,192 daily steps per field in the archive passes; up to ~5,500 hourly steps × 49 variables in the previous-runs pass. Each field file is JSON-serialized and sha256-hashed individually.
5. **Server restart** interrupted the last two passes mid-flight (one had 8/32 files, the other 0/32).

**Fix adopted:** batched requests with comma-separated `latitude`/`longitude` (docs confirm this returns a list of per-location structures), chunked to 8 locations/request with `Retry-After`-aware backoff. This reduced each pass from 32 requests to **4**. Nothing was re-fetched that had already completed and verified.

---

## 2. Owner decisions recorded before fetching

Live API coverage differed from the declared plan (`Research/18_`). The owner explicitly chose:

- **Archive passes:** `era5 + era5_land + ecmwf_ifs`, using each model's **observed non-null variable set** and recording omissions in the per-field manifests. (Rationale: `era5` is the only source with all 7 daily variables; `era5_land` supplies temperature only; archive `ecmwf_ifs` supplies `temperature_2m_mean` but not daily max/min.)
- **Previous-runs:** fetch the **covered window only**; the uncovered earlier period stays `absent`. No `true_forecast_risk` claim is made for dates before the first non-null timestamp.

No silent model or variable substitution was made.

---

## 3. Fetch configuration (exact)

### Endpoints and provenance

| Pass | Endpoint | Model id | Mode |
|---|---|---|---|
| `archive_era5` | `https://archive-api.open-meteo.com/v1/archive` | `era5` | archive / reanalysis |
| `archive_era5_land` | same | `era5_land` | archive / reanalysis |
| `archive_ecmwf_ifs` | same | `ecmwf_ifs` | archive / reanalysis (IFS HRES) |
| `previous_runs_ecmwf_ifs` | `https://previous-runs-api.open-meteo.com/v1/forecast` | `ecmwf_ifs` | previous model runs (1–7 d leads) |

Docs re-verified 2026-12-07: Historical Weather API, Previous Runs API, Forecast API, ECMWF API.

### Variables and coverage

| Pass | Variables (daily, UTC) | Date range | Steps/field |
|---|---|---|---|
| `archive_era5` | `temperature_2m_max`, `temperature_2m_min`, `temperature_2m_mean`, `precipitation_sum`, `et0_fao_evapotranspiration`, `shortwave_radiation_sum`, `wind_speed_10m_max` | 2020-01-01 → 2025-12-31 | 2,192 |
| `archive_era5_land` | `temperature_2m_max`, `temperature_2m_min`, `temperature_2m_mean` | 2020-01-01 → 2025-12-31 | 2,192 |
| `archive_ecmwf_ifs` | `temperature_2m_mean`, `precipitation_sum`, `et0_fao_evapotranspiration`, `shortwave_radiation_sum`, `wind_speed_10m_max` | 2020-01-01 → 2025-12-31 | 2,192 |
| `previous_runs_ecmwf_ifs` | 7 base variables × 7 lead days (`temperature_2m`, `relative_humidity_2m`, `vapour_pressure_deficit`, `et0_fao_evapotranspiration`, `shortwave_radiation`, `precipitation`, `wind_speed_10m`, each `_previous_day1`…`_previous_day7`) | 2025-10-01T00:00 → 2025-12-31T23:00 | 2,208 hourly steps |

`et0_fao_evapotranspiration` is accepted directly per tentative Q2 (`Research/19_`). Grid alignment is nearest field centroid (tentative Q3). Amir Kabir station remains **absent/unknown** (tentative Q4).

### Exact commands

Run from `/home/mahdi/RS/Thesis/PINN`, env `geo` Python 3.11.18, with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, centroid table `/tmp/opencode/pinn_centroids.tsv` (32 lines `fid<TAB>lat<TAB>lon`, from `Farms_subset.geojson`), output root `scratch/results/weather_stage1`:

```bash
PY=/home/mahdi/micromamba/envs/geo/bin/python
C=/tmp/opencode/pinn_centroids.tsv
OUT=scratch/results/weather_stage1
B=scratch/local_tools/weather_fetch_batch.py

$PY -X utf8 $B --centroids "$C" --mode archive --pass-name archive_era5 \
  --start 2020-01-01 --end 2025-12-31 --archive-models era5 \
  --out-dir "$OUT" --timeout 240 --chunk-size 8

$PY -X utf8 $B --centroids "$C" --mode archive --pass-name archive_era5_land \
  --start 2020-01-01 --end 2025-12-31 --archive-models era5_land \
  --archive-daily temperature_2m_max,temperature_2m_min,temperature_2m_mean \
  --out-dir "$OUT" --timeout 240 --chunk-size 8

$PY -X utf8 $B --centroids "$C" --mode archive --pass-name archive_ecmwf_ifs \
  --start 2020-01-01 --end 2025-12-31 --archive-models ecmwf_ifs \
  --archive-daily temperature_2m_mean,precipitation_sum,et0_fao_evapotranspiration,shortwave_radiation_sum,wind_speed_10m_max \
  --out-dir "$OUT" --timeout 240 --chunk-size 8

$PY -X utf8 $B --centroids "$C" --mode previous-runs --pass-name previous_runs_ecmwf_ifs \
  --start 2025-10-01 --end 2025-12-31 \
  --out-dir "$OUT" --timeout 300 --chunk-size 8
```

Code changes on this branch: `scratch/local_tools/weather_fetch.py` (model id + wind variable names), new `scratch/local_tools/weather_fetch_batch.py` (chunked batch fetcher), `scratch/test_local_tools.py` (URL assertions + batch test + URL-builder test).

---

## 4. Verification results

Full integrity check (one manifest record per field, sha256 recomputed from disk and cross-checked against both the field manifest and the batch manifest):

| Pass | field JSONs | field manifests | sha256 matches | date coverage |
|---|---|---|---|---|
| `archive_era5` | 32/32 | 32/32 | 32/32 | 2020-01-01 → 2025-12-31 |
| `archive_era5_land` | 32/32 | 32/32 | 32/32 | 2020-01-01 → 2025-12-31 |
| `archive_ecmwf_ifs` | 32/32 | 32/32 | 32/32 | 2020-01-01 → 2025-12-31 |
| `previous_runs_ecmwf_ifs` | 32/32 | 32/32 | 32/32 | 2025-10-01T00:00 → 2025-12-31T23:00 |

All listed variables are fully non-null over their recorded ranges (archive: 2,192/2,192 per variable; previous-runs day-1: 2,208/2,208, decreasing monotonically to 2,064 for day-7 — expected because longer leads have no valid time early in the covered window). Fail-closed checks in the fetcher reject any all-null variable; none fired on the final passes.

Tests: `pytest scratch/test_local_tools.py scratch/test_pissm_scratch.py scratch/test_pissm_visualize.py -q` → **16 passed** (run after each code change, final run before the bulk fetch).

Provenance artifacts:

- `scratch/results/weather_stage1/archive_era5_batch_manifest.json`
- `scratch/results/weather_stage1/archive_era5_land_batch_manifest.json`
- `scratch/results/weather_stage1/archive_ecmwf_ifs_batch_manifest.json`
- `scratch/results/weather_stage1/previous_runs_ecmwf_ifs_batch_manifest.json`
- per-field: `scratch/results/weather_stage1/field_<fid>/<pass>/provenance_manifest.json`

Each manifest records `mode`, `pass_name`, request `url`, coordinates, start/end, `n_timesteps`, `file`, `sha256`, `batch_request: true`, `batch_index`, `n_locations`, `retrieved_utc`, `git_sha` (`c2f07ce…`), `python` (`3.11.18`), and `claim_level: "[Stage 1 fetch — G1 authorized; not a G2 verdict]"`.

---

## 5. Deviations from the declared plan, stated explicitly

1. **Model ids corrected** from `ecmwf_ifs_hres` / `windspeed_10m*` to doc-verified `ecmwf_ifs` / `wind_speed_10m*` (§1).
2. **Variable sets are model-specific**, not the full declared set for every model: `era5_land` has no precipitation/ET0/radiation/wind; archive `ecmwf_ifs` has no daily Tmax/Tmin. The full 7-variable set comes from `era5` only.
3. **Previous-runs window shortened** from `2024-03-01` to `2025-10-01` (first non-null timestamp `2025-10-01T00:00`). The period `2024-03-01` → `2025-09-30` is **absent**, not zero and not forecast skill. Earlier years must never be labelled `true_forecast_risk`.
4. **Batch requests used** instead of one request per field; each field's provenance manifest records its exact chunk URL (`batch_index`, `n_locations`). The top-level batch manifest's `url` field records only the **last chunk's** URL, not all four — the authoritative per-request URLs are in the per-field manifests.
5. **Centroid derivation warning:** ROI is `EPSG:4979` (geographic); centroids were computed in that CRS and a PROJ/UserWarning was emitted. For this ~10 km field cluster the lon/lat values are valid WGS84 and consistent across fields, but this is recorded as a limitation. A harmless `PROJ: proj_create_from_database … failed` warning recurred throughout.
6. **Rate limiting remains live** (600/min, 5000/hour); three of four passes required 429 backoffs. The fetcher honours `Retry-After` with a bounded retry and also retries transient SSL/network timeouts.

---

## 6. Claim boundary

- Claim level: **L2 ceiling** — controlled diagnostic inputs acquired and verified.
- **No `G2` verdict**: feasibility of the physics-guided line is not evaluated here; `Research/21_G2_Feasibility_Report.md` does **not** exist.
- **`G3` remains FORBIDDEN**: no detector, checkpoint, or production implementation was created or modified.
- No model-derived product is used as both input and validation reference; no LST/CWSI claim is made; HLS `lwir11` remains TOA brightness temperature, not LST.
- Zarr, ROI, `cycles/` outputs, splits/holdout manifests, `../thesis_implementation/`, and Stage data were untouched.

**Honest closing note:** The top-level batch manifest records only the last chunk's URL (§5.4), and the centroids were computed in a geographic CRS with a warning (§5.5); neither affects the downloaded values, but both are disclosed. No independent meteorological ground truth was available, so these weather series are verified for **fetch integrity and internal non-null coverage only**, not for physical accuracy against station observations.
