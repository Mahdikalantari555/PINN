# TODO — PINN Research Workspace (Future / Open Actions Only)

**Updated:** 2026-12-07  
**Scope:** Research-only (`G0` Spec & Pre-registration APPROVED 2026-12-06; `G1` diagnostic authorization PENDING). Claim ceiling L2.  
**Rule:** Completed tasks move immediately to `done.md` with date and artifact paths (`AGENTS.md`).

---

## Next Session Priority (`جلسهٔ بعدی — مهم‌ترین کارها به ترتیب`)

1. **Supervisor Meeting & Consultation Capture:** Interim synthetic summary ready in `scratch/results/scratch_report.md` + minimal synthetic figures in `scratch/results/figures/synthetic/` (2026-12-07, `[design-only]`); review `Papers/supervisor_consultation.html` visually in browser, conduct supervisor meeting, export feedback `.txt`, and adjust any `PISSM` / `Stage 1` priorities per supervisor guidance. Local read-only raw-channel figures (`scratch/pissm_visualize.py --zarr ...`) require the local `geo` env and the G1 decision before interpretation.
2. **Owner runs the full D2–D8 harness (G1 Granted 2026-12-07; fetch + tensor + harness DONE):** Owner granted **Option A** (`Research/20_G1_Authorization_2026-12-07.md`). Stage-1 weather fetched/verified (`Research/22_`), 32-field tensor built (`scratch/results/local_run/stage1_tensor/tensor.npz`, boundary `2025-10-01T00:00`), and the harness `scratch/d2_d8_harness.py` + `scratch/report_g2.py` implemented and smoke-verified — **do not re-fetch or rebuild** unless inputs change. Verified smoke (4 fields, 6 D3 trials, 2 injection trials): 35 pytest passed, 4.5 s, evidence + report written, gates labelled with no self-verdict. **Owner runs the full command below** (workstation `geo` env, cwd `/home/mahdi/RS/Thesis/PINN`, expected <2 min incl. first-call numba compile; outputs git-ignored except the report):
   ```bash
   cd /home/mahdi/RS/Thesis/PINN
   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
   /home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/d2_d8_harness.py \
     --tensor scratch/results/local_run/stage1_tensor/tensor.npz \
     --csv scratch/results/local_run/timeseries/field_timeseries.csv \
     --out scratch/results/local_run/d2_d8 \
     --report Research/21_G2_Feasibility_Report.md \
     --d3-trials 30 --inject-trials 8
   ```
   Outputs: `scratch/results/local_run/d2_d8/d2_d8_evidence.json` (machine-readable, git-ignored) + `Research/21_G2_Feasibility_Report.md` (tracked deliverable, **G2 owner decision pending**). Smoke command used for verification: `... d2_d8_harness.py --smoke --out scratch/results/local_run/d2_d8_finalsmoke`. **Do NOT treat reduced κ/α fits as evidence** (product-identifiable only); D2 evaluates the identifiable set (log κ·α, γ_sen, φ_sen), raw κ–α degeneracy is expected D1(F1). Q1–Q4 remain in `Research/19_`; earlier than `2025-10-01` stays `absent` for `true_forecast_risk`.
3. **Post-run owner G2 decision (`OpenSpec 5.7`):** after the full run, read `Research/21_` and the evidence JSON, ratify or reject each `gate=PASS(owner to ratify)` / `FAIL` in a signed note (`Research/20_`-style), apply frozen fallbacks (`DOY/AGDD + OU` → `A2`) where gates fail, and record in ledgers. No `G3` action. See `§B` below for the implemented harness coverage and the two intentional omissions (internal Stage-1 EnKF and ≥2-pass comparators are not supervisor-facing).

---

## A. Local Workstation Audits (`Requires owner machine files; pre-G1 / G1-QC`)

All five §A audits completed 2026-12-07 (read-only). Moved to `done.md`; artifacts:
`Research/16_Local_Zarr_QC_Report.md`, `Research/17_OpenSpec11_Sibling_CrossCheck.md`,
`cycles/local_zarr_qc.py`, `cycles/test_local_zarr_qc.py`.

---

## B. Diagnostic Prototype & Feasibility Execution (`Strictly requires separate G1 Owner Authorization`)

- [x] Obtain explicit owner authorization (`G1`) for read-only diagnostic code (`OpenSpec 5.2`) confirming production detectors/checkpoints/`cycles/` stay untouched. — **Granted 2026-12-07 (Option A; `Research/20_`).**
- Active implementation slices (OpenSpec): `stage1-tensor-after-fetch` (**implemented**, tensor built), `cycle-reset-segmentation` (implemented), `pissm-full-state-space` (implemented), `d2-d8-g2-report` (**harness implemented + smoke-verified**; full run owner-executed).
- [x] Implement bounded-thread diagnostic harness (`scratch/d2_d8_harness.py`, `scratch/fast_integrator.py`, `scratch/report_g2.py`) over `pissm_full.py` + `cycle_reset.py`; Numba JIT integrator parity-checked to ≤1e-12 against the pure-Python reference; no dynamics re-implemented. `AC-16` future-perturbation invariance (`ε = 1e−6`) included. 35 pytest passed with `RuntimeWarning` as error. (`AGENTS.md` protected threads via env; `ProcessPoolExecutor` unnecessary — 32-field run is <2 min vectorized/JIT.)
- [x] Evaluate `D2` (identifiable-set `|ρ| ≤ 0.90`, finite CIs) and `D3` (bias ≤ 15%, coverage ∈ [88%, 98%], ≥30 synthetic trials at zarr cadence) on training folds only (`OpenSpec 5.3–5.4`).
- [x] Evaluate `D4` saturation census, `D6` 57-dual-date cross-sensor agreement, `D5/G4` window-level FAR on confirmed-reset controls, `G5` thermal ΔT admission, and `D7/D8` AC-20 injection ladder vs `A2` (`OpenSpec 5.5`). **Not included:** internal Stage-1 EnKF and ≥2-pass comparators (design.md: non-supervisor-facing); `IMW CWSI_LST` secondary branch remains absent (no LST input).
- [ ] Full 32-field run + `Research/21_G2_Feasibility_Report.md` generation (**owner-executed command in Priority 2**), then signed owner `G2` decision (`OpenSpec 5.6–5.7`).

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
