# stage1_wind_u2_v1 — 2 m wind speed for the FAO-56 reference ET

- Status: **implementation prepared** (fetch defaults and Stage-1 derivation corrected in branch; corrected payload re-fetch still pending)
- Owner / reviewer: implementing agent / independent `physics-auditor` verdict **outstanding**
- Related model/task: Stage-1 weather forcing; `TokenBatch.weather[:, :, 6]` (`u2`); FAO-56 ET0 and dual-Kc soil-water balance forcing. In RADIANT, `u2` is consumed as encoder/event context only: `rollout` receives the first six weather columns (Rs, Tmin, Tmax, Tmean, P, ET0) and there is **no** in-model FAO-56 ET0 recomputation. It is not a directly identified RADIANT water-stress parameter (auditor M4).
- Last reviewed: 2026-12-12

## Scientific question and system boundary

- Process / observable: wind speed at the standard 2 m height, the aerodynamic
  input of the FAO-56 Penman–Monteith reference evapotranspiration and of the
  dual crop-coefficient water balance.
- Spatial and temporal scale: one field point per day (daily mean), 2020-01-01 …
  2025-12-31, matching the Stage-1 daily weather grid.
- Control volume / boundary: the atmospheric surface layer over grass at 2 m; the
  value is a forcing, never a state of the crop model.
- Intended output and claim ceiling: a daily `u2` in m s⁻¹ used as forcing.
  Feeding a wrong statistic or unit silently biases ET0, hence ET, hence every
  downstream water-stress proxy. Claim ceiling is **L1 (in-model)** for the
  conversion; the ET0 itself remains a model-derived forcing, not an observation.

## Equation and derivation

FAO-56 Eq. 47 (Chapter 3) adjusts wind measured at height `z` to the standard
2 m:

```
u2 = uz · 4.87 / ln(67.8 z − 5.42)
```

- `uz` in m s⁻¹, `z` in m, `u2` in m s⁻¹. The factor is dimensionless
  (log of a ratio of lengths).
- At `z = 10 m`: `4.87 / ln(672.58) = 0.7479` (FAO-56 Example 14 rounds to 0.75).
- Dimensional analysis: `67.8 z` carries metres against the constant `5.42`
  (metres), so the logarithm is dimensionless. No other unit enters.
- Sign convention: scalar speed, non-negative; no direction is used by FAO-56.
- Initial/boundary conditions: none; the profile assumes neutral stability.
- Discrete events: none.

**Statistic matters as much as units.** FAO-56 uses the *daily average* wind
speed. A daily maximum is a different physical quantity (roughly 1.3–1.6× the
mean in this archive) and must not be substituted.

## Evidence

- Primary: FAO Irrigation and Drainage Paper 56, *Crop evapotranspiration*,
  Chapter 3 "Meteorological data", Eq. 47 and Example 14,
  `https://www.fao.org/3/x0490e/x0490e07.htm` — read directly. Example 14 states:
  "Determine the wind speed at the standard height of 2 m, from a measured wind
  speed of 3.2 m/s at 10 m … Conversion factor = 4.87/ln(67.8 (10) − 5.42) =
  0.75 … u2 = 3.2 (0.75) = 2.4 m/s".
- FAO-56 Chapter 2, `https://www.fao.org/3/x0490e/x0490e06.htm`: "weather
  measurements should be made at 2 m (or converted to that height) … The
  calculation procedure to adjust wind speed to the standard height of 2 m is
  presented in Chapter 3". Confirms `u2` is the required variable.
- Data availability: ERA5/ERA5-Land provide wind at **10 m** only (u10/v10);
  there is no ERA5 2 m wind product. The Stage-1 fetch (Open-Meteo archive API) therefore requests the daily 10 m mean in m s⁻¹ and converts it to u2, rather than substituting a daily maximum.
- Statistic availability (verified by a live request to the same API,
  2024-06-01…03, lat 31.0083 lon 48.2984): `daily=wind_speed_10m_mean,
  wind_speed_10m_min,wind_speed_10m_mean&wind_speed_unit=ms` returns all three,
  e.g. 2024-06-01 max 10.10, min 5.62, mean 8.15 m s⁻¹; hourly
  `wind_speed_10m` is also available in m s⁻¹.
- Sources inspected as metadata only: none material.

## Inputs and outputs

| Variable | Role | Unit | Source/provenance | Validity/mask |
|---|---|---|---|---|
| `wind_speed_10m_mean` (or hourly `wind_speed_10m`) | observed (reanalysis) | m s⁻¹ | Open-Meteo archive API, ERA5 / ERA5-Land | complete daily coverage required; no imputation |
| `u2` | derived forcing | m s⁻¹ | this conversion | finite, ≥ 0 |
| height `z` | fixed constant | m | 10 (ERA5 measurement height) | — |

## Parameters

| Parameter | Unit | Bounds/prior | Source | Status | Identifiability |
|---|---|---|---|---|---|
| `z` | m | 10 | ERA5 product definition | fixed | — |
| conversion factor | – | 0.7479 | FAO-56 Eq. 47 at z=10 | fixed (not fitted) | — |

## Domain of validity and assumptions

- Crop/system: reference grass (FAO-56 reference surface) for ET0; the same `u2`
  is reused as forcing in the field water balance, where the aerodynamic
  resistance of the actual crop differs.
- Climate/soil/canopy: neutral atmospheric stability assumed by the logarithmic
  profile; in strongly stable/unstable conditions the true 2 m wind differs.
- Sensor/product/geometry: 10 m wind from a reanalysis grid cell, not a field
  mast; spatial representativeness limited by the ERA5 cell (~9 km for ERA5-Land
  ~0.1°).
- Spatial and temporal resolution: daily, one value per field location.
- Assumptions and known failure modes: daily mean is representative of the
  daytime aerodynamic term; using the daily maximum biases ET0 upward.

## Numerical implementation

- Aggregation: daily mean of hourly `wind_speed_10m` (or the API's
  `wind_speed_10m_mean`), no gap filling — a missing day must fail closed
  (`validate_token_batch` requires a complete weather grid).
- Conversion: multiply by `4.87 / ln(67.8·10 − 5.42) = 0.7479`; unit must be
  requested as `wind_speed_unit=ms` at the API rather than converted afterwards.
- Stability/positivity: clip at 0 for safety; do not clip upper values.
- Backend parity: single scalar formula, no backend variation.

## Uncertainty and identifiability

- Observation uncertainty: ERA5 10 m wind has the largest relative error of the
  Stage-1 variables over heterogeneous irrigated land.
- Forcing uncertainty: reanalysis grid cell vs field; not quantified here.
- Parameter uncertainty: none (fixed conversion).
- Structural uncertainty: neutral-stability assumption.
- Identifiability: `u2` enters ET0 through the aerodynamic term; it is not
  separately identifiable from the vapour-pressure deficit in a fitted model and
  must therefore remain a measured/derived forcing, never a free parameter.

## Falsification and acceptance tests

- Dimensional consistency: factor dimensionless; output m s⁻¹ — checked by hand.
- Limiting case: `u2 → u10` as `z → 2 m`: factor = 1.0002 at z = 2, 0.9209 at
  z = 3, 0.7479 at z = 10 (computed). Verified numerically.
- Range check: `u2 ∈ [0, 25] m s⁻¹` (a daily mean above tropical-storm strength
  over Khuzestan would indicate a unit error).
- Independent cross-check available: Open-Meteo returns its own
  `et0_fao_evapotranspiration`; recomputing ET0 from `Rs`, `T`, humidity and the
  converted `u2` should reproduce it to within a few percent. **Not yet run** —
  it requires the corrected payload.
- Current defect demonstration (field 184, archive payload):
  `wind_speed_10m_max = 35.8 km/h` on 2024-06-01. Two errors compound:
  (a) km h⁻¹ is not m s⁻¹, (b) a maximum is not a daily mean.
  - correct: `u2 = 0.7479 × 8.15 = 6.10 m s⁻¹` for that day;
  - current pipeline (max converted): `u2 = 0.2778 × 35.8 × 0.7479 = 7.44 m s⁻¹`
    → **+22 %** on that day; the 60-day summer sample has a daily-max mean of
    20.2 km/h (5.6 m s⁻¹) versus a mean-wind expectation materially lower.
  - if the km/h value were passed through unchanged as "m s⁻¹", the error would
    be ~3.6× and ET0 would be grossly wrong.

## Implementation mapping

- Code paths: `scratch/local_tools/stage1_tensor.py`
  (`weather_fetch.build_archive_url`, `DAILY_MAP["wind_speed_10m_mean"] -> "wind10_mean_ms"`, derived `u2`),
  `radiant/data.py` (`weather_units["u2"] == "m s-1"`).
- Test paths: `scratch/test_local_tools.py` (unit-aware URL and Fmask bit semantics), `scratch/test_stage1_tensor.py` (FAO-56 u2 derivation). CI workflow added at `.github/workflows/stage1-contract-tests.yml`; workflow run passed: 24 tests and local-tools compileall.
- Architecture record section: `ARCHITECTURE.md` Stage-1 weather component.
- Static/runtime audit result: not applicable (no model equation).
- Independent auditor verdict: **outstanding.**

## Claim boundary and unresolved questions

- Claims supported: `u2` must be a daily mean at 2 m in m s⁻¹, derived from 10 m
  wind with FAO-56 Eq. 47 (factor 0.7479); the fetch and derivation code now encode
  this contract. The replacement archive payload has not yet been verified.
- Claims not supported: that ERA5 2 m wind exists; that a daily maximum is an
  acceptable substitute; any ET0/ET value until the payload is corrected.
- Open blockers:
  1. The currently archived Stage-1 payloads still contain the old daily maximum in km h⁻¹. Owner authorization to re-fetch has been granted. The corrected batch fetch requests `wind_speed_unit=ms` and `daily=wind_speed_10m_mean`; regenerating the 32-location archive and verifying all hashes/coverage remain pending on the owner workstation.
  2. Until the replacement payload is fetched and validated, the existing archive cannot satisfy `radiant/data.py`'s `u2: "m s-1"` complete-weather contract. RADIANT training remains blocked.


## Implementation update (2026-12-12)

- `weather_fetch.build_archive_url` now explicitly requests `wind_speed_unit=ms`.
- The default daily wind variable is `wind_speed_10m_mean`, not the maximum.
- `stage1_tensor.build_daily` retains the 10 m daily mean and derives `u2` using FAO-56 Eq. 47 (z=10 m, factor 0.7479).
- Re-fetch of all 32 field centroids and provenance validation have **not** been run from this environment; the owner workstation still needs to regenerate the affected Stage-1 archive pass.
