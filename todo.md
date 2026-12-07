# TODO — PINN Research Workspace (Future / Open Actions Only)

**Updated:** 2026-12-07  
**Scope:** Research-only (`G0` Spec & Pre-registration APPROVED 2026-12-06; `G1` diagnostic authorization PENDING). Claim ceiling L2.  
**Rule:** Completed tasks move immediately to `done.md` with date and artifact paths (`AGENTS.md`).

---

## Next Session Priority (`جلسهٔ بعدی — مهم‌ترین کارها به ترتیب`)

1. **Supervisor Meeting & Consultation Capture:** Interim synthetic summary ready in `scratch/results/scratch_report.md` + minimal synthetic figures in `scratch/results/figures/synthetic/` (2026-12-07, `[design-only]`); review `Papers/supervisor_consultation.html` visually in browser, conduct supervisor meeting, export feedback `.txt`, and adjust any `PISSM` / `Stage 1` priorities per supervisor guidance. Local read-only raw-channel figures (`scratch/pissm_visualize.py --zarr ...`) require the local `geo` env and the G1 decision before interpretation.
2. **Build Stage-1 tensor then run D2–D8 (G1 Granted 2026-12-07; fetch DONE):** Owner granted **Option A** (`Research/20_G1_Authorization_2026-12-07.md`). Stage-1 weather is fetched and verified for all 32 fields (`Research/22_Stage1_Weather_Fetch_Report.md`) — do **not** re-fetch; the `ecmwf_ifs_hres` HTTP 400 blocker is fixed and merged. On the workstation (`geo` env): build the read-only pixel/zonal input tensor (`Research/15_` §4) using the fetched weather, segment per crop cycle, run the daily integrator (`scratch/pissm_full.py`) + `cycle_reset.py`, then the full `D2–D8`/`G4`/`G5` harness, and produce the signed `Research/21_` feasibility report. **Do NOT treat reduced κ/α fits as evidence** (product-identifiable only; one logistic across 2020–2025 is invalid). Q1–Q4 remain in `Research/19_` (revisable); previous-runs coverage starts `2025-10-01` (earlier dates stay `absent`).
3. **Build Tested `PISSM` Diagnostic Prototype & Run `D2–D8` (`§B` below):** Implement vectorized NumPy + bounded `ProcessPoolExecutor` (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) diagnostic script with `pytest` unit tests + `AC-16` (`ε = 1e−6`) test, run `Stage 0` & `Stage 1` feasibility (`D2–D8`, `G4–G5`, `Early Warning` ablations vs `A2` / `>=2-pass` / internal `EnKF`), and produce `G2` feasibility report.

---

## A. Local Workstation Audits (`Requires owner machine files; pre-G1 / G1-QC`)

All five §A audits completed 2026-12-07 (read-only). Moved to `done.md`; artifacts:
`Research/16_Local_Zarr_QC_Report.md`, `Research/17_OpenSpec11_Sibling_CrossCheck.md`,
`cycles/local_zarr_qc.py`, `cycles/test_local_zarr_qc.py`.

---

## B. Diagnostic Prototype & Feasibility Execution (`Strictly requires separate G1 Owner Authorization`)

- [x] Obtain explicit owner authorization (`G1`) for read-only diagnostic code (`OpenSpec 5.2`) confirming production detectors/checkpoints/`cycles/` stay untouched. — **Granted 2026-12-07 (Option A; `Research/20_`).**
- Active implementation slices (OpenSpec): `stage1-tensor-after-fetch` (**unblocked** — verified fetch manifests in `Research/22_`; tensor not built), `cycle-reset-segmentation` (implemented; local run pending on `field_timeseries.csv`), `pissm-full-state-space` (implemented; synthetic tests green; local per-cycle run pending), `d2-d8-g2-report` (proposed; blocked on the other three).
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
- `G1` diagnostic execution was granted 2026-12-07 (Option A, `Research/20_`); `G2` verdict and `G3` implementation still require separate owner decisions. Diagnostics remain read-only and fail-closed.
