# TODO — PINN Research Workspace (Future / Open Actions Only)

**Updated:** 2026-12-06  
**Scope:** Research-only (`G0` Spec & Pre-registration APPROVED 2026-12-06; `G1` diagnostic authorization PENDING). Claim ceiling L2.  
**Rule:** Completed tasks move immediately to `done.md` with date and artifact paths (`AGENTS.md`).

---

## Next Session Priority (`جلسهٔ بعدی — مهم‌ترین کارها به ترتیب`)

1. **Supervisor Meeting & Consultation Capture:** Review `Papers/supervisor_consultation.html` visually in browser, conduct supervisor meeting, export feedback `.txt`, and adjust any `PISSM` / `Stage 1` priorities per supervisor guidance.
2. **Local Zarr Contract QC (`§A` below, read-only):** On local workstation (`/home/mahdi/RS/Thesis`), verify raw `fmask` water-bit behavior, `lwir11` seasonal cycle & `≥ 2 px` thermal interior erosion, `57` same-day `L30/S30` pair scatter, and empirical `Δt` gap / `valid_frac` distributions.
3. **Authorize `G1` & Fetch Verified Stage-1 Weather:** Grant explicit `G1` diagnostic authorization; fetch & hash-log `Open-Meteo Historical Weather` (`ERA5-Land/IFS`, `2020–2025` for `w_{≤t}` / `causal_nowcast_early`) + **`Open-Meteo Previous Runs` (`ECMWF IFS HRES` 1–7 d leads from March 2024+ for leak-free `true_forecast_risk`)** + optional `Amir Kabir` station data if obtained.
4. **Build Tested `PISSM` Diagnostic Prototype & Run `D2–D8` (`§B` below):** Implement vectorized NumPy + bounded `ProcessPoolExecutor` (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) diagnostic script with `pytest` unit tests + `AC-16` (`ε = 1e−6`) test, run `Stage 0` & `Stage 1` feasibility (`D2–D8`, `G4–G5`, `Early Warning` ablations vs `A2` / `>=2-pass` / internal `EnKF`), and produce `G2` feasibility report.

---

## A. Local Workstation Audits (`Requires owner machine files; pre-G1 / G1-QC`)

- [ ] Cross-check sibling repo `../thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/` against `openspec/changes/pinn-identifiability-first-gates/references/external-capability-delta.md` (`OpenSpec 1.1`).
- [ ] Verify HLS `fmask` bit layout & water-bit behavior over cane fields directly on `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`.
- [ ] Verify `lwir11` seasonal thermal cycle & raw `zarr` attributes directly on local `zarr`, plus `≥ 2 px` interior erosion pixel counts per field.
- [ ] Verify 57 `L30/S30` same-day pair scatter and per-band reflectance offsets (`D6` raw data check on local `zarr`).
- [ ] Verify per-field gap (`Δt`) histogram and `valid_frac` quantiles directly on local `zarr` (confirm `Δt > 45 d` unassessable fraction).

---

## B. Diagnostic Prototype & Feasibility Execution (`Strictly requires separate G1 Owner Authorization`)

- [ ] Obtain explicit owner authorization (`G1`) for read-only diagnostic code (`OpenSpec 5.2`) confirming production detectors/checkpoints/`cycles/` stay untouched.
- [ ] Download, hash-log, and provenance-verify `Stage 1` weather: `Open-Meteo Historical Weather` (`ERA5-Land/IFS` `2020–2025`, `FAO-56 PM ET0`, `tcwv`) for `causal_nowcast_early` `w_{≤t}`, plus **`Open-Meteo Previous Runs / Single Runs` (`ECMWF IFS HRES` 1–7 d leads, March 2024+)** for leak-free `true_forecast_risk` (keeping `2020–2023` strictly `nowcast` or `forecast_proxy_perturbed`); build read-only pixel/zonal input tensor (`Research/15_` §4) with `pytest` checks in `geo`.
- [ ] Implement vectorized NumPy + bounded `ProcessPoolExecutor` (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) diagnostic `PISSM` prototype (`Stage 0` & `Stage 1`) + `AC-16` future-perturbation invariance check (`ε = 1e−6`) + fast `pytest` self-checks (`AGENTS.md`).
- [ ] Evaluate `D2` (`|ρ| ≤ 0.90`, finite 95% profile CIs) and `D3` (`bias ≤ 15%`, `95% CI ∈ [88%, 98%]`) on training folds only (`OpenSpec 5.3–5.4`).
- [ ] Evaluate `D4–D8`, `G4` negative controls & harvest-vs-stress confusion, `G5` thermal admission (`ΔT` + optional `IMW CWSI_LST`), and `Early Warning` ablations (`A2`, `PISSM-Opt`, `PISSM-Full`, `PISSM+BOCPD`, `>=2-pass`, internal `Stage 1 EnKF` comparator) (`OpenSpec 5.5`).
- [ ] Produce signed `G2` feasibility report (`D1–D8`, `L2` boundary, estate-replication caveats) and record owner `G2` decision (`OpenSpec 5.6–5.7`).

---

## C. Post-`G2` Decisions & Future Extensions (`OpenSpec §6–§7` + `Stage 2–3`)

- [ ] Execute `OpenSpec 6.1–6.5`: lock winning model family (or document `A2`/`DOY-OU` fallback if `D2/D3` fail), reduced parameter contract, and separate `G3` implementation proposal if approved.
- [ ] Execute `OpenSpec 7.1–7.3`: final `git status` & claim-boundary audit across `PINN` and sibling repos before archiving `pinn-identifiability-first-gates`.
- [ ] *(Future Stage 2)* Declare and verify per-orbit `Sentinel-1 GRD VV/VH` provenance and test cloud-gap bridging / waterlogging value beyond `Stage 1`.
- [ ] *(Future Stage 3)* Integrate independent field records (irrigation, harvest, `ECe`, biomass/yield) if acquired to unlock `L3/L4` validation.

---

## Hard Guards

- Staged data contract: `Stage 0` = zarr alone; `Stage 1` = declared `Open-Meteo` (`ERA5-Land/IFS` `w_{≤t}` + `Previous Runs` Mar 2024+ `w_fcst`) / station weather; `Stage 2` = declared `S1` (`AGENTS.md`). Zero `METRIC`-as-input, `LAI`, Landsat C2 L2 `ST_B10`, or unvalidated `cycles/` truth claims.
- Never mislabel historical `ERA5` or `0h`-stitched `Historical Forecast` as multi-day `w_fcst` (`Research/13_`, `15_`).
- Claim ceiling **L2** until `Stage 3` field records exist; no causal water-vs-salinity diagnosis.
- Never implement or edit production code in `../thesis_implementation/` from this workspace.
- Never run diagnostic code (`§B`) without explicit owner `G1` execution authorization.
