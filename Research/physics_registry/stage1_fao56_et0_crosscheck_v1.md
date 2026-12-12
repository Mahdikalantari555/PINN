# stage1_fao56_et0_crosscheck_v1 — FAO-56 daily ET0 from daily aggregates (forcing cross-check)

- Status: **implemented; real-data cross-check PASS** (2026-12-12, rule fixed before the run; independent auditor verdict outstanding)
- Owner / reviewer: implementing agent / independent `physics-auditor` verdict **outstanding**
- Related model/task: Stage-1 weather forcing; `TokenBatch.weather[:, :, 5]` (`ET0`); FAO-56 ET0 consumed by the RADIANT process rollout (`radiant/model.py::rollout`, weather order `Rs, Tmin, Tmax, Tmean, P, ET0`). This dossier adds **no** ET0 to the model. It exists to check the ET0 that the reanalysis payload delivers against the FAO-56 equation computed here from the same forcing.
- Last reviewed: 2026-12-12

## Scientific question and system boundary

- Process / observable: reference evapotranspiration ET0 of the hypothetical grass reference surface, as a function of daily weather. Question: is the daily `et0_fao_evapotranspiration` delivered with the Stage-1 payload consistent with FAO-56 Penman–Monteith driven by the same daily temperature, radiation, wind (corrected `u2`) and humidity from the same reanalysis?
- Spatial and temporal scale: one reanalysis grid point per farm centroid, one 24-hour step, 2020-01-01 … 2025-12-31.
- Control volume / boundary: a 0.12 m grass surface that is not short of water; the atmosphere above it supplies the forcing.
- Intended output and claim ceiling: a **consistency check of forcing units and scales** (L1 in-model). It is not a validation of reanalysis ET0 against lysimeters or field data, and it establishes nothing about crop water use.

## Equation and derivation

Registered kernel (unchanged): `scratch/synthetic_piml_lab/et_energy.py::penman_monteith_et0`, FAO-56 Eq. 6:

```
ET0 = [0.408 Δ (Rn − G) + γ (900/(T + 273)) u2 (es − ea)] / [Δ + γ (1 + 0.34 u2)]
```

Terms added by this dossier (FAO-56, Allen et al. 1998):

| Quantity | Equation | Form |
|---|---|---|
| Saturation vapour pressure | Eq. 11 | `e°(T) = 0.6108 exp[17.27 T / (T + 237.3)]` [kPa] |
| Mean saturation vapour pressure | Eq. 12 | `es = [e°(Tmax) + e°(Tmin)] / 2` |
| Slope of vapour pressure curve | Eq. 13 | `Δ = 4098 e°(T) / (T + 237.3)²` [kPa °C⁻¹] — inside the kernel |
| Mean air temperature | Eq. 9 | `T = (Tmax + Tmin) / 2` (not the mean of hourly values) |
| Actual vapour pressure, dew point | Eq. 14 | `ea = e°(Tdew)` |
| Actual vapour pressure, RH max/min | Eq. 17 | `ea = [e°(Tmin) RHmax/100 + e°(Tmax) RHmin/100] / 2` |
| Atmospheric pressure | Eq. 7 | `P = 101.3 [(293 − 0.0065 z) / 293]^5.26` [kPa], `z` in m |
| Psychrometric constant | Eq. 8 | `γ = 0.000665 P` [kPa °C⁻¹] — inside the kernel |
| Extraterrestrial radiation | Eqs. 21–25 | `Ra = (24·60/π) Gsc dr [ωs sinφ sinδ + cosφ cosδ sinωs]`, `Gsc = 0.0820` MJ m⁻² min⁻¹, `dr = 1 + 0.033 cos(2πJ/365)`, `δ = 0.409 sin(2πJ/365 − 1.39)`, `ωs = arccos(−tanφ tanδ)` |
| Clear-sky radiation | Eq. 37 | `Rso = (0.75 + 2·10⁻⁵ z) Ra` [MJ m⁻² d⁻¹] |
| Net shortwave | Eq. 38 | `Rns = (1 − 0.23) Rs` (albedo 0.23 of the reference grass) |
| Net longwave | Eq. 39 | `Rnl = σ [(Tmax,K⁴ + Tmin,K⁴)/2] (0.34 − 0.14 √ea) (1.35 Rs/Rso − 0.35)`, `σ = 4.903·10⁻⁹` MJ K⁻⁴ m⁻² d⁻¹, `K = °C + 273.16`, `Rs/Rso ≤ 1.0` |
| Net radiation | Eq. 40 | `Rn = Rns − Rnl` |
| Soil heat flux, daily | Eq. 42 | `G ≈ 0` |
| Wind at 2 m | Eq. 47 | `u2 = u10 · 4.87 / ln(67.8·10 − 5.42)` (dossier `stage1_wind_u2_v1.md`) |
| Floor on `u2` | Ch. 3, "Missing wind speed data" | `u2 ≥ 0.5 m s⁻¹` recommended in Eq. 6 under calm conditions |

- Sign convention: fluxes toward the surface positive; `Rnl` is an upward loss and is subtracted; ET0 ≥ 0.
- Dimensional analysis: `Ra`: MJ m⁻² min⁻¹ × min d⁻¹ × rad (dimensionless) → MJ m⁻² d⁻¹. `0.408 Δ (Rn − G)`: (mm MJ⁻¹)(kPa °C⁻¹)(MJ m⁻² d⁻¹) → kPa °C⁻¹ mm m⁻² d⁻¹; aerodynamic term `γ (900/(T+273)) u2 (es − ea)`: (kPa °C⁻¹)(K)(m s⁻¹)(kPa) → same unit up to constants 900 [K m s⁻¹ → …] which carry the unit conversion; both terms scale alike, so numerator and denominator (`Δ`, `γ(1 + 0.34 u2)`) are consistent as in the source.
- Initial/boundary conditions: none (diagnostic daily step).
- Discrete events/discontinuities: none; `Rs/Rso` is clipped at 1.0; `ωs` uses the physical limiting cases (polar night 0, polar day π) where `|tanφ tanδ| > 1` — not reached at 31°N.

## Evidence

- Primary: Allen, R.G., Pereira, L.S., Raes, D., Smith, M. (1998) *Crop evapotranspiration — Guidelines for computing crop water requirements*, FAO Irrigation and Drainage Paper 56.
  - Chapter 3 `https://www.fao.org/3/x0490e/x0490e07.htm` — read directly (full text): Eqs. 7–14, 17, 20–25, 34, 37–42, 47, 52; Examples 2–18; the `u2 ≥ 0.5 m s⁻¹` recommendation.
  - Chapter 4 `https://www.fao.org/3/x0490e/x0490e08.htm` — read directly: Eq. 6 and symbols, Box 11 calculation sheet, daily time step section, **Example 18** (Uccle/Brussels, 6 July: Tmax 21.5 °C, Tmin 12.3 °C, RHmax 84 %, RHmin 63 %, 10 km/h at 10 m, n = 9.25 h → P 100.1 kPa, γ 0.0666, Δ 0.122, es 1.997 kPa, ea 1.409 kPa, Ra 41.09, Rso 30.90, Rns 17.00, Rnl 3.71, Rn 13.28 MJ m⁻² d⁻¹, u2 2.078 m s⁻¹, **ET0 3.9 mm d⁻¹**).
  - Limitation of the source rendering: equations are images on the FAO pages; their form was confirmed from the surrounding text, the symbol/unit lists, the printed worked examples and the second source below.
- Independent second source: Walter, I.A., Allen, R.G., Elliott, R., Itenfisu, D., Brown, P., Jensen, M.E., Mecham, B., Howell, T.A., Snyder, R., Eching, S., Spofford, T., Hattendorf, M., Martin, D., Cuenca, R.H., Wright, J.L. (2005) *The ASCE Standardized Reference Evapotranspiration Equation*, ASCE-EWRI Task Committee Report, `https://www.mesonet.org/images/site/ASCE_Evapotranspiration_Formula.pdf` (DOI `10.1061/40499(2000)126`). Main report read directly (text extraction): Eq. 1 with `Cn = 900`, `Cd = 0.34` for the daily short reference — identical to FAO-56 Eq. 6; Eqs. 2–8, 11, 15–19, 21–24, 27, 30, 33 equal the FAO-56 terms above. Two small differences recorded, not adopted: ASCE uses `σ = 4.901·10⁻⁹` (FAO 4.903) and bounds `0.3 ≤ Rs/Rso ≤ 1.0` and `0.05 ≤ fcd ≤ 1.0` where FAO-56 only requires `Rs/Rso ≤ 1.0`. ASCE Table 3 ranks daily `ea` sources: hourly-averaged `ea` first, daily-mean dew point second, RH max/min fifth. Appendix F (Tables F-4, F-5) compares hourly-summed with daily-step ET0; the numeric ratios were **not read** and are not quoted.
- Data-source documentation: Open-Meteo Historical Weather API `https://open-meteo.com/en/docs/historical-weather-api` — inspected 2026-12-12 through an extraction tool, **not read in full**: hourly `et0_fao_evapotranspiration` "Based on FAO-56 Penman-Monteith equations"; daily values are "a simple 24 hour aggregation from hourly values"; daily `shortwave_radiation_sum` in MJ/m²; daily relative humidity (mean/max/min), dew point (mean/max/min) and maximum vapour-pressure deficit exist; ERA5 "0.25° (~25 km)", ERA5-Land "0.1° (~11 km)"; `wind_speed_unit` defaults to `kmh` with `ms` available.
- Statistic availability (live request 2026-12-12, farm 184 point, 2024-06-01…03, `models=era5`): `relative_humidity_2m_max/min/mean` in `%`, `dew_point_2m_mean/min/max` in `°C`, `vapour_pressure_deficit_max` in `kPa` all returned; e.g. 2024-06-01 RHmax 23 %, RHmin 7 %, Tdew,mean 6.0 °C.
- Sources inspected as metadata only: none other. No peer-reviewed comparison of daily-step versus hourly-summed FAO-56 ET0 was read; the tolerance below is therefore a pre-specified consistency bound, not a literature value.

## Inputs and outputs

| Variable | Role | Unit | Source/provenance | Validity/mask |
|---|---|---|---|---|
| `Tmax`, `Tmin` | forcing (reanalysis) | °C | `archive_era5` daily payload | complete, finite |
| `Rs` = `shortwave_radiation_sum` | forcing | MJ m⁻² d⁻¹ | `archive_era5` daily payload | ≥ 0 |
| `u10_mean` = `wind_speed_10m_mean` | forcing | m s⁻¹ | `archive_era5` daily payload, `wind_speed_unit=ms` | complete |
| `u2` | derived forcing | m s⁻¹ | Eq. 47 on `u10_mean` | ≥ 0, floored at 0.5 in Eq. 6 |
| `Tdew_mean` or `RHmax`, `RHmin` | forcing | °C or % | new pass `archive_era5_humidity` (same API, model `era5`, same centroids) | complete |
| `ea` | derived | kPa | Eq. 14 (primary) or Eq. 17 | `0 ≤ ea ≤ es` |
| `z` (elevation) | fixed per point | m | `elevation` field of the API payload | — |
| latitude | fixed per point | degrees north | batch-manifest centroid | `|φ| < 66.5°` |
| `J` day of year | clock | – | date axis | 1…366 |
| **ET0 (recomputed)** | output | mm d⁻¹ | Eq. 6 with G = 0 | ≥ 0 |
| **ET0 (payload)** | reference being checked | mm d⁻¹ | `archive_era5` `et0_fao_evapotranspiration` | complete |

## Parameters

| Parameter | Unit | Value | Source | Status | Identifiability |
|---|---|---|---|---|---|
| `Gsc` | MJ m⁻² min⁻¹ | 0.0820 | FAO-56 Eq. 21 | fixed | — |
| `σ` | MJ K⁻⁴ m⁻² d⁻¹ | 4.903·10⁻⁹ | FAO-56 Eq. 39 | fixed | — |
| albedo | – | 0.23 | FAO-56 Eq. 38 | fixed | — |
| λ | MJ kg⁻¹ | 2.45 (1/λ = 0.408) | FAO-56 Eq. 20 | fixed | — |
| `ε`, `cp` | –, MJ kg⁻¹ °C⁻¹ | 0.622, 1.013·10⁻³ | FAO-56 Eq. 8 | fixed | — |
| coefficients of Eq. 39 | – | 0.34, 0.14, 1.35, 0.35 | FAO-56 Eq. 39 | fixed | empirical, "indicative" where uncalibrated |
| `u2` floor | m s⁻¹ | 0.5 | FAO-56 Ch. 3 | fixed | — |

Nothing here is fitted.

## Domain of validity and assumptions

- Crop/system: hypothetical grass reference (0.12 m, albedo 0.23, surface resistance 70 s m⁻¹), not sugarcane.
- Climate/soil/canopy: FAO-56 notes that in arid regions air may not saturate at Tmin; that caveat concerns estimating `ea` from Tmin (not done here — humidity is taken from the reanalysis).
- Sensor/product/geometry: reanalysis grid values, not station measurements. The causal forcing comes from the `archive_era5` pass (model `era5`), whose grid is 0.25° (≈ 25 km); the `archive_era5_land` pass (ERA5-Land, 0.1°) carries temperature only and is not consumed by `build_daily`. **Correction to earlier notes:** statements that the forcing is "ERA5-Land ~9 km" understate the sharing; measured on the corrected payload, all 32 farm points return one precipitation series and one wind series (`scratch/results/radiant_real_train/stage1_weather_verification.json`).
- Spatial and temporal resolution: one value per grid point per day.
- Assumptions and known failure modes: (1) the payload ET0 is a 24-hour aggregation of hourly values, while this calculation is the daily-step equation, so a method difference of a few percent is expected and is not an error in either; (2) `Rn` is estimated, not measured; (3) `ea` from the daily-mean dew point differs from the mean of hourly `ea` because Eq. 11 is non-linear; (4) reanalysis humidity and wind over irrigated land carry the largest relative errors of the forcing.

## Numerical implementation

- Integration/discretization: closed-form daily equations; `Ra` uses the FAO-56 365-day year.
- Time step and stability: none.
- Positivity/bounds: `Rs/Rso` clipped at 1; `u2` floored at 0.5 m s⁻¹; ET0 clipped at 0 by the kernel; `ea > es` raises.
- Tolerances: none inside the kernel.
- Backend parity: NumPy only.

## Uncertainty and identifiability

- Observation uncertainty: reanalysis, not measurement; unquantified here.
- Forcing uncertainty: ERA5 10 m wind and near-surface humidity are the least certain drivers over heterogeneous irrigated land.
- Parameter uncertainty: none fitted; Eq. 39 coefficients are empirical.
- Structural/emulator uncertainty: daily-step versus hourly-summed ET0 (see above); net-radiation parameterization.
- Identifiability: not applicable (no fitted parameter).

## Falsification and acceptance tests

Written before the kernel (`scratch/test_fao56_daily.py`):

| Test | Reference | Result |
|---|---|---|
| `e°(24.5)`, `e°(15)` | FAO-56 Example 3: 3.075, 1.705 kPa | pass |
| `P(1800)`, `P(100)` | Examples 2 and 18: 81.8, 100.1 kPa | pass |
| `ea` from RH (Example 18), (Example 5) | 1.409, 1.70 kPa | pass |
| `ea` from dew point (Example 20) | 1.68 kPa | pass |
| `Ra(−20°, 246)`, `Ra(50.8°, 187)`, `Ra(13.73°, 105)` | Examples 8, 18, 17: 32.2, 41.09, 38.06 MJ m⁻² d⁻¹ | pass |
| Full daily chain, Example 18 | Rso 30.90, Rns 17.00, Rnl 3.71, Rn 13.28, u2 2.078, ET0 3.9 mm d⁻¹ | pass |
| Limiting cases | `Rs/Rso` clipped; `Ra` hemispherically symmetric at the equinoxes, zero in polar night; ET0 ≥ 0 | pass |

Result: 12 tests pass (`scratch/test_fao56_daily.py`, geo env, Python 3.11.18, 2026-12-12; run in CI by `radiant-cpu-tests.yml`). Example 18's wind is the unrounded 10 km h⁻¹ = 10/3.6 m s⁻¹; Example 14's printed 2.4 m s⁻¹ is reproduced to 0.01.

**Pre-specified acceptance rule for the real-data cross-check** (fixed on 2026-12-12 before the comparison was run):

1. relative bias of the six-year daily mean, `|mean(ET0_fao56) / mean(ET0_payload) − 1| ≤ 0.10`;
2. daily Pearson correlation `r ≥ 0.90` and RMSE ≤ 0.20 × mean payload ET0;
3. the ratio of yearly means stays inside `[0.85, 1.15]` in every calendar year 2020–2025.

The bounds allow for the daily-step versus hourly-summed difference and for estimated `Rn`; they are tight enough to reject a wind-unit or wind-statistic error (shown in the report by recomputing with the earlier, wrong `u2`). Passing shows that the payload ET0, the corrected `u2`, temperature and radiation are mutually consistent to that tolerance. It does **not** validate ET0 against field measurements.

## Implementation mapping

- Code paths: `scratch/local_tools/fao56_daily.py` (terms; calls the registered kernel), `scratch/radiant_aux/et0_crosscheck.py` (runs the comparison, writes the report).
- Test paths: `scratch/test_fao56_daily.py`.
- Architecture record section: `ARCHITECTURE.md` Stage-1 weather equations and units; Defect Register RAD-05.
- Static/runtime audit result: the static physics rules (`scratch/audit/physics_audit.py::audit_source`) report no finding on `fao56_daily.py` or `et0_crosscheck.py`; runtime exit status 0, report status PASS.
- Independent auditor verdict: **outstanding.**

## Result on the corrected archive (2026-12-12)

`scratch/radiant_aux/et0_crosscheck.py --weather-dir scratch/results/radiant_real_train/weather_stage1_u2_ms_v1`; report `scratch/results/radiant_real_train/et0_crosscheck.json`. 32 fields, 2,192 days each, 2020-01-01 … 2025-12-31. The acceptance rule above was written before this run.

| Variant | Relative bias | Daily r | RMSE / mean | Yearly relative bias | Fields passing |
|---|---|---|---|---|---|
| `ea` from dew point (**primary**) | +0.0089 … +0.0090 | 0.9981 | 0.046 | +0.002 … +0.014 | 32 / 32 |
| `ea` from RH max / min | +0.0140 … +0.0141 | 0.9978 | 0.047 | +0.009 … +0.020 | 32 / 32 |
| no 0.5 m s⁻¹ wind floor | as primary | 0.9981 | 0.046 | +0.002 … +0.014 | 32 / 32 |
| earlier wind contract (daily maximum, km h⁻¹) | +0.217 | 0.9885 | 0.277 | +0.210 … +0.225 | 0 / 32 |

- Status **PASS**. The recomputed six-year mean exceeds the delivered one by 0.9 % (field 184: 7.453 against 7.387 mm d⁻¹). The fourth row shows the rule rejects a wind-statistic or unit error.
- The values hardly differ between the 32 fields because the forcing is shared: one wind, one precipitation and three temperature series across all farm points (`stage1_wind_u2_v1.md`).
- Notes (field 184): 13 days with Rs above Rso, clipped; one day with `u2` below 0.5 m s⁻¹; payload daily mean temperature differs from the FAO-56 mean of the extremes by up to 2.3 °C; elevation 6 m.
- Manifest SHA-256 values of the five passes are in the report and were re-checked on 2026-12-12 (`radiant_evidence_hashes_2026-12-12.json`).

What the pass supports is the claim below and nothing more: the delivered ET0, the corrected `u2`, temperature and radiation are mutually consistent to the pre-specified tolerance. It is not a validation of reanalysis ET0, and it is not crop evapotranspiration.

## Claim boundary and unresolved questions

- Claims supported after a pass: the delivered ET0 is consistent with FAO-56 Eq. 6 computed from the same forcing and the corrected `u2` within the pre-specified bounds.
- Claims not supported: accuracy of reanalysis ET0, crop evapotranspiration, any water-balance or stress quantity derived from ET0.
- Open: independent auditor verdict; whether the daily payload's humidity is itself reliable in this irrigated arid setting.
- The cross-check reads the archive on the owner's workstation; the report is owner-local and summarized here.
