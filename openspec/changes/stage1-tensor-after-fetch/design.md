# Design (`stage1-tensor-after-fetch`)

## Decisions
1. **Nearest-neighbour alignment** to field centroid (tentative Q3, `Research/19_`), EPSG:32639 for raster ops, EPSG:4326 for API queries; both transforms recorded.
2. **Two timelines, one tensor:** daily driver grid 2020-01-01..2025-12-31; observation rows only at acquisition dates (L_d=1 elsewhere — never interpolated observations).
3. **57 dual L30/S30 dates collapse** into a single row with `sources={L30,S30}` and shared-band consistency carried through (`Research/16_`: r≈0.97–0.99).
4. **Anti-leakage:** `true_forecast_risk` rows exist only from the **verified first non-null Previous-Runs timestamp** (`2025-10-01T00:00`, owner decision 2026-12-07 recorded in `Research/22_`; supersedes the earlier declared `2024-03-01`) and carry `w_fcst` from Previous Runs with lead 1–7 d. Earlier rows carry `causal_nowcast_early` only; `2024-03 → 2025-09` is `absent`, not forecast skill. Any `w_fcst` timestamp `> valid_until` aborts the build.
5. **Fail-closed:** missing hash, coverage gap, or unit mismatch → non-zero exit; no forward fill of drivers.
6. **No invented `s_prior`:** FAO-56 root-zone balance is a separate task; until then `s_prior=NaN` and downstream code must branch explicitly.

## Risks
- API drift → re-verify endpoints at fetch time (done by fetch step) and record in manifest.
- 32 fields in one estate → weak geographic independence is inherited; stated in every downstream report.
