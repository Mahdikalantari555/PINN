# TODO — PINN Research Workspace (Future / Open Actions Only)

**Updated:** 2026-12-10

**Scope:** Research-only (`G0` Spec & Pre-registration APPROVED 2026-12-06; `G1` diagnostic authorization PENDING). Claim ceiling L2.  
**Rule:** Completed tasks move immediately to `done.md` with date and artifact paths (`AGENTS.md`).

---

## Physics Integrity Fixes (2026-12-09, blocking any retraining — `Research/34_`)

- [ ] F0 Run on owner machine: `python -X utf8 -m pytest scratch/test_physics_audit.py` and `python -X utf8 scratch/audit/physics_audit.py`; install agent `cp agents/physics-auditor.md .opencode/agent/`.
- [ ] F1 days as clock + dimensionless state / units (D3, D4)
- [ ] F2 fAPAR from model state, PAR from real Rs, remove fixed_par (D1, D2)
- [ ] F3 learnable monotone 1-input f_W from FAO-56 deficit; drop f_VPD until causal VPD (D5)
- [ ] F4 remove learnable physics gain (D6)
- [ ] F5 encoder sees masked observations; B from integrated core with harvest reset (D7)
- [ ] Twin identifiability test with independent AquaCrop-style generator
- [ ] F6 single harness, 2025 + spatial-block splits, all arms incl. calendar interpolation, ≥3 seeds (D8, D10)
- [ ] F7 residual GRU: real physics term or rename as non-physics baseline (D9)
- [ ] F8 paths via PINN_ROOT (D11) · F9 cell weather + causal VPD (D12) · F10 ET no-prior ablation (D13)

## Next Session Priority (`جلسهٔ بعدی — مهم‌ترین کارها به ترتیب`)

1. **Supervisor Meeting & Consultation Capture:** Interim synthetic summary ready in `scratch/results/scratch_report.md` + minimal synthetic figures in `scratch/results/figures/synthetic/` (2026-12-07, `[design-only]`); review `Papers/supervisor_consultation.html` visually in browser, conduct supervisor meeting, export feedback `.txt`, and adjust any `PISSM` / `Stage 1` priorities per supervisor guidance. Local read-only raw-channel figures (`scratch/pissm_visualize.py --zarr ...`) require the local `geo` env and the G1 decision before interpretation.
2. **Full D2–D8 32-field re-run — DONE 2026-12-08 (supersedes the stale pre-fix `Research/21_`):** G1 Option A granted 2026-12-07 (`Research/20_`). Re-ran the current harness (FAO-56 forcing default, student-t IRLS, per-cycle rebase, harvest-masked D5) from cwd `/home/mahdi/RS/Thesis/PINN`, `geo` env, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, `--d3-trials 30 --inject-trials 8`; 47 pytest passed first, 41.31 s wall, 32/32 fields, git HEAD `82f3367` with working-tree report/harness fixes (see `done.md`). Outputs: `scratch/results/local_run/d2_d8/d2_d8_evidence.json` (git-ignored) + regenerated `Research/21_G2_Feasibility_Report.md` (tracked; **G2 owner decision pending**). Machine gates: D2 FAIL (max ident |ρ|=0.930; dominated by γ_sen–φ_sen, not κ–α), D3 FAIL (coverage 1.000 > 0.98), D5/G4 FAIL (FAR 0.595, masked; 0.601 unmasked), D7/D8 FAIL (ΔAUPRC −0.138; Δdelay +12.92 d), G5 FAIL; D4/D6/AC-16 PASS(owner to ratify). Thresholds unchanged; no verdict. **Do NOT treat reduced κ/α fits as evidence** (product-identifiable only); Q1–Q4 remain in `Research/19_`; earlier than `2025-10-01` stays `absent` for `true_forecast_risk`.
3. **Owner G2 decision (`OpenSpec 5.7`, OPEN):** read the **fresh** `Research/21_` (generated 2026-12-08 from git HEAD `82f3367`) and the evidence JSON, ratify or reject each `gate=PASS(owner to ratify)` / `FAIL` in a signed note (`Research/20_`-style), apply frozen fallbacks (`DOY/AGDD + OU` → `A2`) where gates fail, and record in ledgers. Note the D7/D8 AC-20 AUPRC saturation caveat now in `Research/21_ §6` before using ΔAUPRC. No `G3` action. See `§B` below for the implemented harness coverage and the two intentional omissions (internal Stage-1 EnKF and ≥2-pass comparators are not supervisor-facing).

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
- [x] Full 32-field run + `Research/21_G2_Feasibility_Report.md` regeneration completed 2026-12-08 (41.31 s; evidence + report paths in Priority 2 and `done.md`).
- [x] Signed owner `G2` decision against the fresh evidence (`OpenSpec 5.6–5.7`) — **RECORDED 2026-12-08 in `Research/23_G2_Owner_Decision_2026-12-08.md`: `PISSM-Full` not admitted; frozen fallback `DOY/AGDD + OU → A2` applies; all FAIL gates rejected; D4/D6/AC-16 ratified as machine comparisons only; `G3` still forbidden; thresholds untouched; L2 ceiling.**

---

## C. Post-`G2` Decisions & Future Extensions (`OpenSpec §6–§7` + `Stage 2–3`)

- [ ] Execute `OpenSpec 6.1–6.5`: lock winning model family (or document `A2`/`DOY-OU` fallback if `D2/D3` fail), reduced parameter contract, and separate `G3` implementation proposal if approved.
- [x] **Owner re-scope (2026-12-08): thesis core is now Physics-Informed Modeling of Sugarcane Growth Dynamics and Crop Condition (`Research/25_`, verbatim spec)**; new OpenSpec change `physics-informed-growth-model` (Phases 0–9) created; M0 mechanistic core runs + **17 pytest passed** (`scratch/pissm_growth_core.py`); no gates touched; `G3` still FORBIDDEN; L2 ceiling; any real-data evaluation requires owner-signed pre-registration amendment (`tasks.md` Phase 8).
- [ ] Execute `OpenSpec 7.1–7.3`: final `git status` & claim-boundary audit across `PINN` and sibling repos before archiving `pinn-identifiability-first-gates`.
- [ ] *(Future Stage 2)* Declare and verify per-orbit `Sentinel-1 GRD VV/VH` provenance and test cloud-gap bridging / waterlogging value beyond `Stage 1`.
- [ ] *(Future Stage 3)* Integrate independent field records (irrigation, harvest, `ECe`, biomass/yield) if acquired to unlock `L3/L4` validation.
- [x] APSIM deep-dive research completed 2026-12-08 — see `Research/24_APSIM_Deep_Dive.md` (framework architecture, sugarcane port internals, validation boundary = calibration population, licence = custom non-commercial GUGL, role limited to pre-registered synthetic probe after Stage-3 acquisition; no code, no gates touched).

---

## RADIANT Experimental Change (`openspec/changes/radiant-experimental/`; all remain open)

- [ ] Resolve global physics-integrity stop: existing HIGH R3 at `scratch/train_residual.py:136`; do not alter unrelated code without scope.
- [ ] Obtain independent physics-auditor review before any model training/acceptance; targeted RADIANT audit is clean but not independent.
- [ ] Owner approve scope, spatial groups, embargo, cloud-scene policy, cloud degradation / kill thresholds, SRF artifacts and Stage-1/2 provenance before R0–R5.
- [ ] Run R0 oracle/SRF/tokenizer gates: ≥100k disjoint PROSAIL test observations, per-band RMSE ≤0.01 and finite-difference gradient correlation ≥0.95; keep optical loss locked until both pass.
- [ ] Complete R1 water conservation/monotonicity/long-horizon stability/identifiability and R2 signed-event/contamination recovery metrics on disjoint approved twin seeds.
- [ ] Complete R3 causal invariance, 64-pixel bounded CPU smoke, objective logs/ablation matrix; ask owner to authorize any longer run.
- [ ] Complete/decide R4 WCM and thermal ablations; thermal remains disabled unless corrected LST+weather contract is approved.
- [ ] Mount approved, hash-verified real inputs and preregister train/validation/calibration/locked-test spatial-temporal split; compare calendar interpolation and persistence in same harness; demonstrate measurable paired improvement on genuine holdout or reject model. No synthetic result substitutes.
- [ ] R6 conformal calibration/FDR only after R0–R5 and owner authorization; field claims still require Stage-3 independent labels.
- [ ] Commit the RADIANT package only after integrity review and scope/gate status are resolved; preserve `81462d8` as the separate prior-work commit.

## Hard Guards

- Staged data contract: `Stage 0` = zarr alone; `Stage 1` = declared `Open-Meteo` (`ERA5-Land/IFS` `w_{≤t}` + `Previous Runs` Mar 2024+ `w_fcst`) / station weather; `Stage 2` = declared `S1` (`AGENTS.md`). Zero `METRIC`-as-input, `LAI`, Landsat C2 L2 `ST_B10`, or unvalidated `cycles/` truth claims.
- Never mislabel historical `ERA5` or `0h`-stitched `Historical Forecast` as multi-day `w_fcst` (`Research/13_`, `15_`).
- Claim ceiling **L2** until `Stage 3` field records exist; no causal water-vs-salinity diagnosis.
- Never implement or edit production code in `../thesis_implementation/` from this workspace.
- `G1` diagnostic execution was granted 2026-12-07 (Option A, `Research/20_`); `G2` verdict and `G3` implementation still require separate owner decisions. Diagnostics remain read-only and fail-closed.

---

## Synthetic PIML Remote Sensing Laboratory (design-only; OpenSpec proposal)

- [ ] Read and approve the research scope in `openspec/changes/synthetic-piml-lab/proposal.md`; keep this laboratory independent from RADIANT and existing thesis/production pipelines.
- [ ] Execute the phased implementation ledger in `openspec/changes/synthetic-piml-lab/tasks.md`, starting with truth-isolated hierarchical simulator, dataset contracts, deterministic manifests and CPU smoke—not the GUI.
- [ ] Build and validate the equation library (RUE, water balance, ET/energy balance, phenology, VI observation relationships, temporal/spatial constraints) with units, limiting cases, conservation, identifiability and reference tests.
- [ ] Deliver the first vertical slice: RUE growth + phenology-aware anomaly scenarios + NDVI reconstruction, each with analytical/conventional baselines and loss ablations.
- [ ] Add parameter identifiability, independent simulator/model formulations, misspecified-physics negative controls, metamorphic tests, uncertainty/calibration and comparable compute/tuning budgets.
- [ ] Implement remaining applications 01–03 and 06–09 independently; require task-specific contracts and valid zero-label semantics.
- [ ] Stabilize headless experiment/result APIs before implementing the interactive research dashboard.
- [ ] Verify offline operation, all ten independent application runs, CPU CI, reproducibility, ground-truth isolation and synthetic-vs-real claim labels before declaring acceptance.
- [ ] Treat sensor operators as idealized until validated; do not claim Sentinel-2/Landsat/Sentinel-1 fidelity or synthetic-to-real performance without independent evidence.



### Synthetic PIML Lab — current verified progress (2026-12-10)

- Foundation implemented under `scratch/synthetic_piml_lab/`: deterministic synthetic crop/EO simulator, separated observation/truth APIs, RUE/APAR and root-zone bucket primitives, cloud/missingness truth, field/time split helpers, reproducibility manifests, metrics, and NDVI interpolation/persistence baselines.
- Application 10 has a first headless baseline evaluator; it is not a neural model and its current results are synthetic-only.
- Latest verified CI before the current manifest-CLI increment: 19 RADIANT tests + 17 Synthetic Lab tests passed; both package compile checks and both smoke commands passed. See `openspec/changes/synthetic-piml-lab/implementation-status.md`.
- Next priorities: finish manifest CLI verification; add independent simulator formulation and metamorphic/negative-control tests; build the RUE analytical baseline and phenology-aware anomaly baseline; then compare trainable neural/PIML models under matched budgets.
- Not implemented: thermal/SAR/multi-sensor operators, full ET energy balance, irrigation/management modules, uncertainty calibration, all ten applications, dashboard, or real-world validation.
