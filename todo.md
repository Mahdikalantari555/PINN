# TODO — PINN Research Workspace (Future / Open Actions Only)

**Updated:** 2026-12-11 (real-MPC readiness hardening pass)

**Scope:** Research-only; G0 approved, G1 diagnostic authorization granted, G2 owner decision recorded. Claim ceiling L2.  
**Rule:** Completed tasks move to `done.md`; never claim real-data or scientific acceptance from synthetic tests.

## Real MPC A1/A2 Readiness — Active Agent Handoff

**OpenSpec:** `openspec/changes/real-mpc-readiness/`  
**Branch:** `codex/real-data-readiness`  
**PR:** [#10 — draft](https://github.com/Mahdikalantari555/PINN/pull/10)  
**Claim boundary:** input/software readiness only; A2/Wise transfer on KSC remains unvalidated.

### Completed in this branch
- [x] Add standalone read-only preflight for MPC L30/S30/S1 inventory, ROI, Zarr, Stage-0 and four Stage-1 weather manifests.
- [x] Add valid/invalid ROI, weather, Zarr, Stage-0 and path-safety fixture tests.
- [x] Add source/output overlap guards and reject non-empty output directories.
- [x] Add reusable atomic writers for CSV, compressed NPZ, JSON and Markdown outputs across the local pipeline.
- [x] Verify per-field pixel and A2 artifacts against manifest SHA-256; verify non-empty stage outputs.
- [x] Emit `artifact_inventory.json` with verified paths, sizes and hashes.
- [x] Add RAM/free-disk estimates to preflight, validate Zarr band/time/Fmask contracts, and convert weather-manifest `SystemExit` into a structured blocker.
- [x] Document preflight command, output-directory policy and scientific acceptance boundary in `Research/43_A2_AGDD_DAE_Prototype.md`.

### Exact next-agent sequence
1. [x] Latest-head CPU CI passed (run 48742539184); inspect failures — none — and retain the actual-archive gate.
2. [x] GitHub CPU CI compiled changed modules and passed full fixtures, including atomic NPZ/CSV and artifact-inventory integration. [x] Local `geo` repeat (2026-12-11): 120 Synthetic Lab, 26 Stage-0, 72 Stage-1/runner, 17 preflight, 17/17 CPU smoke.
3. [x] Inspect resource-estimate assumptions against actual ROI field areas and Zarr date counts (2026-12-11): 24 MB peak-RAM vs 3.4 GB available, 342 MB output vs 374 GB free, no warnings; estimates remain planning diagnostics.
4. [x] Run preflight against the actual MPC archive, Zarr, `Farms_subset.geojson`, and Stage-1 weather (2026-12-11, git `bef01b0`): **PASSED** (`scratch/results/preflight/preflight.json`); 32/32 fields, L30 315 / S30 317 / S1 364 scenes, all four weather manifests verified.
5. [x] Resolve preflight blockers (2026-12-11): `bef01b0` zarr 3.x `Array` has no `__len__` (grid validator) and `af8fa4f` per-lead previous-runs leading edge treated as absent; both with regression tests.
6. [ ] Run retrospective WISE in a fresh output directory; then run online trailing in a different fresh directory.
7. [ ] Review Stage-0, cadence, L30/S30 calibration, WISE anchor/event coverage, AGDD units/coverage, multiple-cycle fields, finite held-out scores and artifact hashes.
8. [ ] Keep scientific acceptance as NOT_EVALUATED until the registered review is complete. Do not tune thresholds from the held-out year.
9. [ ] Record real-run evidence and limitations in `done.md`, `Research/43_` and this file. Never commit private archive data or generated owner-local outputs.

### Latest CI checkpoint
- Baseline [48740640435](https://github.com/Mahdikalantari555/PINN/actions/runs/48740640435) passed: 112 Synthetic Lab (+2 skipped), 25 Stage-0 (+1 skipped), 70 Stage-1/runner, 15 preflight. The expanded hardening run [48742212274](https://github.com/Mahdikalantari555/PINN/actions/runs/48742212274) also passed: 112 (+2 skipped), 25 (+1 skipped), 72 Stage-1/runner, 15 preflight; compile and CPU smoke passed.
- Final latest-head CI [48742539184](https://github.com/Mahdikalantari555/PINN/actions/runs/48742539184) passed: 112 Synthetic Lab (+2 skipped), 25 Stage-0 (+1 skipped), 72 Stage-1/runner, 17 preflight; compile and CPU smoke passed. Zarr time-axis uniqueness/Fmask-grid checks and the L30+S30 union-date RAM estimate are included.
- Actual MPC archive, Zarr, GeoJSON and weather manifests were first exercised on the owner machine on 2026-12-11 (preflight PASSED, report above). CI still only covers fixtures.

### Real-data execution log (2026-12-11, owner-authorized)
- [x] Preflight on actual inputs: **PASSED** (`bef01b0`). Blocker 1 (zarr 3.1.6 `Array` has no `__len__`) fixed in `common.py` + regression test.
- [x] Retrospective WISE attempt 1 (`445 s`): blocked in Stage-1 forecast builder — `temperature_2m_previous_day2` absent on the first boundary day. Root cause: longer leads have no valid time early (`Research/22_` §3). Fixed in `af8fa4f` (per-lead leading edge is `absent` NaN; gaps after the first valid day still abort) + regression tests. Failed-run artifacts retained under `scratch/results/local_run_wise_retrospective/`.
- [x] Retrospective WISE run 2 (`local_run_wise_retrospective_v2`, 2026-12-11, git `af8fa4f`, 794 s wall): **execution SUCCESS**, `artifact_inventory.json` verified (106 artifacts), stderr empty. **Scientific status BLOCKED**: `pixel_a2_status=blocked_no_finite_agdd_scores`; 0/32 fields and 0/4198 pixels have finite held-out AGDD scores; `fit_counts` DOY 4198 / DAE 0 / AGDD 0; `skipped.no_test_year_anchor=4198`. Anchor counts by year: 2020=969, 2021=41, 2022=0, 2023=11, 2024=0, **2025=0**. Root cause: fixed `momentum_threshold=0.01` exceeds the observed MACD momentum in 2021–2025 (field 184 max: 2020=0.0161, 2021=0.0063, 2025=0.0070); MACD up-crossings exist in every year (e.g. 2025: 1213), so this is detector-threshold domain mismatch, not missing data. **Do not lower the threshold** (would tune on the held-out year); requires owner decision. Artifacts: `scratch/results/local_run_wise_retrospective_v2/{local_pipeline_summary.json,pixel_a2/pixel_a2_manifest.json,pixel_a2_review.md,artifact_inventory.json}`.
- [x] Online trailing (`local_run_online_trailing`, 2026-12-11, git `bb3fdc8`, 958 s): exit 0, empty stderr, 106 verified artifacts, `finite_scores_present_review_required`; AGDD 32/32 fields and 4189/4198 pixels; 2025 anchors 4198 / events 21991; held-out score magnitudes finite (field 184 `score_agdd` median 0.433, OU 0.560). See `Research/43_` §"First real-archive execution".
- [ ] Owner decision required for the retrospective momentum-threshold domain mismatch; no threshold edits are authorized by G1.
- [ ] Resolve the single-dominant-cycle assumption: online `multi_event_pixels` = 4187/4198 in 2025 (Research/44 §4 blocks the benchmark until cycle identity is explicit).
- [ ] Scientific review of held-out AGDD/DAE scores, anchor quality and archive acceptance; both arms are `NOT_EVALUATED`, L2 ceiling only.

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

1. **Supervisor Meeting & Consultation Capture:** Interim synthetic summary ready in `scratch/results/scratch_report.md` + minimal synthetic figures in `scratch/results/figures/synthetic/` (2026-12-07, `[design-only]`); review `Papers/supervisor_consultation.html` visually in browser, conduct supervisor meeting, export feedback `.txt`, and adjust any `PISSM` / `Stage 1` priorities per supervisor guidance. Local read-only raw-channel figures (`scratch/pissm_visualize.py --zarr ...`) require the local `geo` env; G1 Option A was already granted 2026-12-07.
2. **Full D2–D8 32-field re-run — DONE 2026-12-08 (supersedes the stale pre-fix `Research/21_`):** G1 Option A granted 2026-12-07 (`Research/20_`). Re-ran the current harness (FAO-56 forcing default, student-t IRLS, per-cycle rebase, harvest-masked D5) from cwd `/home/mahdi/RS/Thesis/PINN`, `geo` env, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, `--d3-trials 30 --inject-trials 8`; 47 pytest passed first, 41.31 s wall, 32/32 fields, git HEAD `82f3367` with working-tree report/harness fixes (see `done.md`). Outputs: `scratch/results/local_run/d2_d8/d2_d8_evidence.json` (git-ignored) + regenerated `Research/21_G2_Feasibility_Report.md` (tracked; owner decision recorded in `Research/23_G2_Owner_Decision_2026-12-08.md`). Machine gates: D2 FAIL (max ident |ρ|=0.930; dominated by γ_sen–φ_sen, not κ–α), D3 FAIL (coverage 1.000 > 0.98), D5/G4 FAIL (FAR 0.595, masked; 0.601 unmasked), D7/D8 FAIL (ΔAUPRC −0.138; Δdelay +12.92 d), G5 FAIL; D4/D6/AC-16 ratified as machine comparisons only. Owner rejected failed gates, did not admit PISSM-Full, froze DOY/AGDD + OU → A2, and kept G3 forbidden. Thresholds unchanged. **Do NOT treat reduced κ/α fits as evidence** (product-identifiable only); Q1–Q4 remain in `Research/19_`; earlier than `2025-10-01` stays `absent` for `true_forecast_risk`.
3. **Owner G2 decision — DONE 2026-12-08:** signed decision is recorded in `Research/23_G2_Owner_Decision_2026-12-08.md`; PISSM-Full was not admitted, DOY/AGDD + OU → A2 is the frozen fallback, G3 remains forbidden, and the L2 claim ceiling is unchanged. Do not reopen this decision in the real-MPC readiness change.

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
- [ ] Owner approve scope, spatial groups, embargo, cloud-scene policy, cloud degradation / kill thresholds, SRF artifacts and Stage-1/2 provenance before R0–R5. *(2026-12-10 partial: `Research/41_` records fail-closed scope + group+year-disjoint split only; embargo/cloud policy, thresholds, SRF files, `u2` dossier and MTL incidence remain open — real training stays blocked.)*
- [ ] Run R0 oracle/SRF/tokenizer gates: ≥100k disjoint PROSAIL test observations, per-band RMSE ≤0.01 and finite-difference gradient correlation ≥0.95; keep optical loss locked until both pass. *(2026-12-11: executed for all five sensors. v1 BLOCKED on RMSE+gradient; v2 (standardized inputs, hidden 256×3, 300 epochs) PASSES per-band RMSE (max 0.0041), gradient correlation (0.999+) and relMAE (≤0.0091) on unchanged thresholds, but stays BLOCKED solely on the unweighted ≥0.95 sign-agreement sub-criterion (0.751–0.785) — unreachable as implemented: 35% of FD entries are near-zero noise and `ant` has identically zero PROSPECT-5 gradient (ceiling ≈0.933). Owner decision 2026-12-12: sign criterion magnitude-gated (count only |ref| ≥ 1e-3); implement + re-gate (v3) pending. SRF assets, 632/632 angle assets, per-pixel `TokenBatch` builder and soil-parameterization fix done — `Research/physics_registry/radiant_hls_observation_v1.md`, reports `scratch/results/radiant_r0_optical/{,v2/}`.)*
- [ ] Complete R1 water conservation/monotonicity/long-horizon stability/identifiability and R2 signed-event/contamination recovery metrics on disjoint approved twin seeds.
- [ ] Complete R3 causal invariance, 64-pixel bounded CPU smoke, objective logs/ablation matrix; ask owner to authorize any longer run.
- [ ] Complete/decide R4 WCM and thermal ablations; thermal remains disabled unless corrected LST+weather contract is approved.
- [ ] Mount approved, hash-verified real inputs and preregister train/validation/calibration/locked-test spatial-temporal split; compare calendar interpolation and persistence in same harness; demonstrate measurable paired improvement on genuine holdout or reject model. No synthetic result substitutes.
- [ ] R6 conformal calibration/FDR only after R0–R5 and owner authorization; field claims still require Stage-3 independent labels.
- [ ] Commit the RADIANT package only after integrity review and scope/gate status are resolved; preserve `81462d8` as the separate prior-work commit.

### 2026-12-12 session-close addendum (open items)

- [x] Implement magnitude-gated sign agreement in `finite_difference_gradient_correlation` (gate on |ref| ≥ 1e-3; report ungated sign + excluded fraction) + unit test; re-run R0 gates v3. *(2026-12-12: R0 v3 passed for all five sensors at unchanged thresholds; NBAR submanifold check passed.)*
- [x] H2 code-level repair: MTL platform IDs, five-platform decoder bank, strict gate checks, six-band SRF selection, and S2 B8A (nir08a) canonical NIR mapping. [x] Five-sensor R0 v3 rerun. [ ] Independent auditor re-review.
- [x] M4 code-level repair: S30-no-SZA fail-closed, band/Fmask CRS-transform-grid checks, Fmask bits 1–4, explicit farm/block group_ids, cross-sensor same-day preservation with same-platform duplicate rejection, weather provenance coverage/hash validation, and dead _pad_sequences removal.
- [x] u2 fetch/derivation code: Stage-1 now requests wind_speed_unit=ms + wind_speed_10m_mean and derives u2 using FAO-56 Eq. 47. [x] Re-fetched all 32 fields into a new archive, verified the u2 contract (PASS), cross-checked ET0 against FAO-56 (PASS, 32/32), rebuilt the tensor (2026-12-12).
- [x] Non-authorized RadiantSplit temporal/spatial draft and leakage-safe calendar/persistence baseline functions. [x] Calibration/spatial blocks measured on complete polygons (`radiant_split_proposal_v2.md`); matched-baseline harness implemented and tested. [ ] Run it on real data: requires the owner's lock; `owner_authorized=false` remains.
- [x] H1 sign-summary script and report schema committed in `scratch/radiant_aux/summarize_r0_signs.py`; five-sensor output: `ALL_FIVE_SENSOR_SIGN_GATES_PASSED` (2026-12-12).
- [ ] Re-run independent `physics-auditor` after all fixes. Real-training wiring is implemented and tested meanwhile (it refuses an unlocked split).

## Hard Guards

- Staged data contract: `Stage 0` = zarr alone; `Stage 1` = declared `Open-Meteo` (`ERA5-Land/IFS` `w_{≤t}` + `Previous Runs` Mar 2024+ `w_fcst`) / station weather; `Stage 2` = declared `S1` (`AGENTS.md`). Zero `METRIC`-as-input, `LAI`, Landsat C2 L2 `ST_B10`, or unvalidated `cycles/` truth claims.
- Never mislabel historical `ERA5` or `0h`-stitched `Historical Forecast` as multi-day `w_fcst` (`Research/13_`, `15_`).
- Claim ceiling **L2** until `Stage 3` field records exist; no causal water-vs-salinity diagnosis.
- Never implement or edit production code in `../thesis_implementation/` from this workspace.
- `G1` diagnostic execution was granted 2026-12-07 (Option A, `Research/20_`); `G2` verdict and `G3` implementation still require separate owner decisions. Diagnostics remain read-only and fail-closed.

---

## Synthetic PIML Remote Sensing Laboratory

**Status:** active implementation; isolated from RADIANT. The lab currently supports CPU-only synthetic software experiments, not validated remote-sensing science.

### Verified foundation (2026-12-10)

- [x] Independent NumPy package at `scratch/synthetic_piml_lab/`.
- [x] Deterministic field/pixel/time simulator with independent process, sensor-noise, cloud and missingness RNG streams.
- [x] Separated model-facing observations from evaluator-only latent truth.
- [x] Initial RUE/APAR, fAPAR and root-zone bucket equations with closure diagnostics.
- [x] Synthetic water-deficit, heat, nutrient and harvest scenarios; optical noise, cloud contamination and missing acquisitions.
- [x] Field-group and chronological split helpers; config/observation hashes and JSON manifests.
- [x] Metrics and first Application 10 interpolation/persistence baselines.
- [x] First analytical Application 04 RUE baseline with simple temperature/water limitation and VI-based senescence/harvest heuristics.
- [x] Added initial water/nutrient/heat-to-canopy pathways; simulator version bumped to 0.2.0 and nutrient-to-NDVI response regression-tested.
- [x] Multi-seed RUE baseline evaluator with per-seed metrics and mean/std; no parameter tuning is performed.
- [x] CLI smoke, NDVI baseline and RUE baseline commands.
- [x] Fixed CI bug where a healthy short simulation was rejected because the default stress window started after simulation end.
- [x] Added finite-value and non-negative RUE validation to the physical equation primitives, with regression tests.
- [x] Fixed skewed field-split allocation that could create an empty validation/test partition; tested 3, 4, 5 and 10-field cases.
- [x] Enforced prediction-before-ground-truth access in the NDVI baseline evaluator, with a guard test.
- [x] Added regression coverage for short healthy simulations and invalid active stress windows.

**Latest CI:** [Synthetic Lab run 48569322126](https://github.com/Mahdikalantari555/PINN/actions/runs/48569322126) passed 30/30 tests, compile and three CLI smoke checks; [RADIANT run 48566167346](https://github.com/Mahdikalantari555/PINN/actions/runs/48566167346) passed separately. Synthetic Lab installs only NumPy + pytest; RADIANT retains the PyTorch CPU workflow.

### Immediate priorities

1. Keep the standalone NumPy-only CI workflow green. It is independently verified and does not install PyTorch.
2. Validate stress ground truth independently: exposure and simulator-derived effective process limitation are now separate, but neither is independently verified physiological stress or an expert anomaly label.
3. Add metamorphic tests and an independently formulated simulator to reduce inverse-crime risk.
4. Improve the first RUE baseline (default-seed R² = -0.442; RMSE ≈ 230 g m⁻²) with multi-seed calibration and independent validation; add a phenology-aware anomaly baseline and strengthen NDVI gap-stratified tests.
5. Add conventional neural baselines and PINN/PIML losses only after simulator and baseline contracts are stable.
6. Implement ET/energy balance and optical/thermal/SAR operators as separately tested modules with explicit fidelity tiers.
7. Add label-budget experiments, ablations, uncertainty/calibration and domain holdouts before the GUI.
8. Build the dashboard only after the headless experiment/result API is stable.

### Scientific/engineering backlog

- [x] Add separate stress exposure and simulator-derived effective process-limitation fields; independent anomaly targets and physiological validation remain open.
- [ ] Calibrate the initial nutrient/heat/water canopy multipliers with independent scenarios; do not treat these illustrative coefficients as validated physiology.
- [ ] Calibrate the RUE baseline on training seeds only; preserve locked test seeds and report the current negative baseline result rather than tuning to the CI smoke seed.
- [ ] Make planting, harvest, irrigation and management events configurable; avoid fixed harvest timing.
- [x] Add independent simulator equations and a matched wrong-sign APAR physics negative control (`trainable_growth.py`; PyTorch CPU workflow 48614374981 PASS). The 3-epoch smoke is only a wiring check; multi-seed discrimination remains open.
- [ ] Test limiting cases: zero radiation, monotonic radiation response, water conservation, heat optimum, no-stress invariance and parameter recovery.
- [ ] Add identifiability analysis and freeze/reject unidentifiable parameters.
- [ ] Add spatial coordinates/topology and explicit environment → field → pixel → sensor hierarchy.
- [ ] Add irregular acquisition cadence, sensor-specific observation operators and QA semantics.
- [ ] Implement daily ET/energy balance only with explicit units and independent reference cases; distinguish instantaneous LE from daily ET depth.
- [ ] Add crop/environment/sensor holdouts and leakage guards for correlated pixels and multi-sensor dates.
- [ ] Add multi-seed confidence intervals, uncertainty and calibration metrics.
- [ ] Ensure all ten applications have independent task contracts, analytical/conventional baselines and matched compute/tuning budgets.
- [ ] Add active-learning oracle access only through an explicit evaluator interface; keep oracle labels unavailable to training code.
- [ ] Keep all reports explicitly synthetic-only until independent real-world validation is performed.

**Detailed implementation ledger:** `openspec/changes/synthetic-piml-lab/tasks.md`  
**Current verified status and claim boundaries:** `openspec/changes/synthetic-piml-lab/implementation-status.md`


## Synthetic PIML lab — latest implementation checkpoint (2026-12-10)

Verified on `main`:
- [x] Independent second simulator with different weather, water-balance, canopy-phenology and reflectance formulations; water closure and drought response tests.
- [x] Metamorphic tests for zero/monotonic radiation response, primary/twin water closure, drought response and thermal-time phase progression.
- [x] Crop-aware synthetic RUE priors in the analytical biomass baseline; train-seed-only calibration with frozen validation seeds; sensitivity and cross-generator evaluation.
- [x] Phenology-aware anomaly heuristic and NDVI contiguous-gap benchmark across gap lengths and positions.
- [x] CPU trainable MLP vs simplified RUE mass-balance PIML prototype; separate in-domain and independent-generator evaluation.
- [x] Initial cross-crop/cross-generator transfer probe.
- [x] Daily FAO-56-form ET0 and simplified energy-limited ETa/LE/H closure module; explicit input requirements and closure tests.
- [x] README, OpenSpec task ledger and implementation-status document reconciled with current code.
- [x] Synthetic Lab CPU workflow at [48610305547](https://github.com/Mahdikalantari555/PINN/actions/runs/48610305547): 62 passed, 2 skipped; compile and all NumPy CLI smoke checks passed.
- [x] Trainable NN/PIML CPU workflow at [48609403416](https://github.com/Mahdikalantari555/PINN/actions/runs/48609403416): 5 passed; compile, 100-epoch CPU training smoke and cross-crop smoke passed.
- [x] RADIANT CPU workflow at [48609584587](https://github.com/Mahdikalantari555/PINN/actions/runs/48609584587): passed.

### Current RUE calibration result
On two calibration seeds and two frozen validation seeds, crop-aware calibration reduced mean validation RMSE from **129.80** to **127.35 g m⁻²** (about 1.9%). This is a small synthetic-only improvement, not evidence of field calibration. One held-out seed still has slightly negative R²; the model remains weak.

### Remaining highest-priority work
1. Increase calibration seed count and test crop/environment holdouts; perform parameter identifiability and uncertainty analysis. Do not tune against final holdout seeds.
2. Diagnose RUE residual error: initial biomass heterogeneity, within-crop RUE variation, fAPAR inversion, soil-water initial state, phenology/senescence and harvest event timing.
3. Add no-stress invariance, heat response optimum/threshold, nutrient and irrigation response, mass-balance/management-event tests, and misspecified-physics negative controls.
4. Improve anomaly detection with spatial neighborhoods, management-event masking, stress severity sweeps and controlled false-alarm metrics.
5. Improve trainable NN/PIML generalization before adding architectures; compare physics-only/data-only/hybrid loss and run multi-seed confidence intervals.
6. Extend NDVI reconstruction to irregular cadence, realistic QA/cloud masks, temporal extrapolation and trainable models.
7. Upgrade ET from a formula/closure module to a full forcing and crop ET model with independent FAO-56 reference cases; later compare with real ET products only when compatible data are available.
8. Add crop × environment × sensor transfer experiments and label-budget studies.
9. Keep dashboard deferred until the headless experiment API is stable.

**Scientific boundary:** these implementations are synthetic prototypes. No real MPC/KSC satellite observations, field labels, or measured ET/RUE references have been used in these CI experiments.


### RUE identifiability and physical-regression follow-up (2026-12-10)

- [x] Add crop-specific synthetic RUE priors to the analytical baseline and calibration objective.
- [x] Add pairwise profile-objective scans for RUE × initial soil-water state and RUE × NDVI threshold; label results as finite-grid practical-identifiability diagnostics.
- [x] Add no-stress invariance, heat-stress response and nutrient-canopy/NDVI response metamorphic tests.
- [x] Latest NumPy CI: [48610781231](https://github.com/Mahdikalantari555/PINN/actions/runs/48610781231), 67 passed / 2 skipped; all CLI smoke checks passed.
- [x] Latest PyTorch CPU CI: [48610763834](https://github.com/Mahdikalantari555/PINN/actions/runs/48610763834), 5 passed; training and transfer smoke passed.
- [x] Latest RADIANT CPU CI: [48610451330](https://github.com/Mahdikalantari555/PINN/actions/runs/48610451330), passed.

**Identifiability warning:** a small pairwise profile showed broad near-optimal parameter ranges (RUE multiplier 2.0–3.0 and initial soil-water fraction 0.29–0.34 within 1% of the best grid RMSE in one small configuration). Do not interpret the selected parameter values as uniquely estimated crop physiology. Expand seed and environment coverage before parameter interpretation.


### RUE model audit after harvest-event correction (2026-12-10)

- [x] Corrected early false harvest detections by restricting the heuristic to a late-season window consistent with the synthetic generator's fixed harvest schedule. This is explicitly simulator-specific.
- [x] Added crop-specific synthetic RUE priors and made initial biomass an explicit calibration/sensitivity parameter.
- [x] Added 3-seed sugarcane calibration smoke and expanded pairwise identifiability to include initial biomass.
- [x] Latest NumPy CI: [48612443250](https://github.com/Mahdikalantari555/PINN/actions/runs/48612443250), 68 passed / 2 skipped; all CLI smoke checks passed.
- [x] The late-season gate improved the single-seed crop smoke: maize RMSE ≈203.8, wheat ≈87.3, sugarcane ≈148.6 g m⁻².
- [ ] RUE calibration is still unreliable: the 3-seed sugarcane calibration worsened held-out mean RMSE from ≈142.9 to ≈150.4 g m⁻². More calibration seeds and identifiability analysis are required.
- [ ] The NN/PIML comparison still shows poor independent-generator transfer; the simplified physics loss did not improve in-domain performance (NN R² ≈0.43 vs PIML ≈0.42 in the 100-epoch smoke).


### Eight-seed sugarcane calibration audit (2026-12-10)

- [x] Expanded the sugarcane-only calibration smoke to 8 calibration seeds and 5 frozen validation seeds.
- [x] CI [48612727871](https://github.com/Mahdikalantari555/PINN/actions/runs/48612727871): 68 passed / 2 skipped; all CLI smoke checks passed.
- [x] Calibration selected initial biomass 20 g m⁻² and RUE multiplier 2.4.
- [ ] No meaningful validation gain: mean RMSE increased from ≈140.64 to ≈141.76 g m⁻² (about 0.8%). Keep the negative result. Do not increase grid complexity to force a positive result; next work should investigate model misspecification, latent initial-state uncertainty and parameter confounding.


### Multi-seed trainable model robustness (2026-12-10)

- [x] Added paired train/validation seed evaluation for matched NN and PIML, reporting mean/std for in-domain and independent-generator RMSE/MAE/bias/R².
- [x] Added CLI command `train-growth-sweep` and a small CPU CI smoke.
- [x] NumPy suite at [48613062578](https://github.com/Mahdikalantari555/PINN/actions/runs/48613062578) passed 68 tests / 2 skipped.
- [x] Dedicated PyTorch three-arm sweep + static audit workflow [48618046363](https://github.com/Mahdikalantari555/PINN/actions/runs/48618046363) passed: 0 static-audit findings; 8 trainable/transfer tests passed; compile, CPU training, cross-crop, 3-fold/10-epoch three-arm sweep and negative-control CLI smoke passed. Results and failure interpretation are in `openspec/changes/synthetic-piml-lab/implementation-status.md`.
- [x] Added oracle-vs-observation-proxy RUE parameter recovery; NumPy CI [48619277113](https://github.com/Mahdikalantari555/PINN/actions/runs/48619277113) and PyTorch CI [48619277147](https://github.com/Mahdikalantari555/PINN/actions/runs/48619277147) both pass. Oracle recovers latent RUE (RMSE 2.26e-8), while NDVI/bucket proxy has RMSE 0.597 and mean bias −0.452 g DM MJ⁻¹ APAR on the 24-pixel seed-742 synthetic smoke. Details: `Research/physics_registry/synthetic_rue_growth.md`.
- [x] Added independent-twin recovery mode; NumPy CI [48619656181](https://github.com/Mahdikalantari555/PINN/actions/runs/48619656181) passed. On the 12-pixel sugarcane twin smoke, proxy RUE bias flips positive (+0.090) with RMSE 0.449, while oracle RMSE remains ~1e-7. The proxy is operator-dependent; details in the RUE dossier.
- [ ] Fix or replace the NDVI→fAPAR and bucket→water-factor observation proxies; do not further tune RUE or increase NN capacity until the proxy mismatch and initial-state/RUE confounding are addressed.
- [x] Expanded fAPAR proxy tests to 8 folds and compared NDVI/SAVI (CI 48621321942). Isotonic NDVI/SAVI improve primary-generator RMSE but both worsen independent-twin RMSE in all 8 folds; SAVI is not a transfer solution. No global mapping is selected. Evidence and sources: `Research/physics_registry/fapar_observation.md`.

## Observation-model follow-up — soil-specific FVC (2026-12-10)

- [ ] Validate the HLS v2.0 Fmask decoder against actual Stage-0 Zarr QA arrays and per-scene metadata under read-only scope; do not infer product validity from synthetic QA tests.
- [ ] Test endmember stability under sparse/irregular acquisition, no bare-soil/no high-cover periods, soil moisture/background variation, NPV/residue and cloud contamination.
- [ ] Replace the retrospective full-series fit with a temporally valid calibration protocol if prospective inference is required.
- [ ] Do not connect FVC to fAPAR/APAR until an independently justified and tested canopy radiative-transfer relation exists.

## HLS observation contract — remaining real-data checks

- [ ] Under Stage-0 read-only scope, inspect actual L30/S30 Zarr array names and per-scene metadata; map semantic aliases to official HLS band codes, never infer from names alone.
- [ ] Verify stored dtype, scale/offset, fill values and QA fill values against scene metadata; determine whether Zarr values are already scaled before any conversion.
- [ ] Confirm L30 thermal alias mapping (B10 vs B11) and keep TOA brightness temperature separate from LST.
- [ ] Validate common NBAR stack and S30 bandpass/BRDF metadata across L30/S30 scenes before sensor-fusion experiments.


## HLS scene adapter — implementation status

- [x] Implement explicit L30/S30 common-NBAR scene adapter with no implicit scale guessing.
- [x] Separate radiometric validity, optional Fmask QA validity, and clear-observation mask.
- [x] Keep L30 thermal brightness temperature separate from optical reflectance and do not label it LST.
- [x] Add synthetic contract tests for band mapping, scaling, fill handling, QA, thermal separation and fail-closed behavior.
- [ ] Stage-0 read-only inspection of real KSC Zarr array aliases, scene identifiers, dtype, scale/offset and fill metadata.
- [ ] Validate adapter output against sampled real-scene metadata and independent QA counts before any real-data model run.


## CPGNet — New research track (2026-12-12)

**OpenSpec:** `openspec/changes/cpgnet-crop-agnostic-growth/`  
**Branch:** `research/cpgnet-crop-agnostic-pinn`  
**PR:** [#11 — draft](https://github.com/Mahdikalantari555/PINN/pull/11)  
**Status:** model core + synthetic harness implemented; candidate physics kernel not approved for MPC training; no real-data validation.

### Remaining gates
- [ ] Independent scientific review of the RUE/APAR dossier and dimensional assumptions.
- [ ] Approve APAR/fAPAR observation operator and temperature response for MPC inputs.
- [ ] Complete parameter/state identifiability and uncertainty calibration experiments.
- [ ] Expand synthetic event catalogue and ablations; compare with A1/A2 under shared splits.
- [ ] Implement read-only MPC tensor adapter; preserve 2025 as sealed temporal holdout.
- [ ] Run archive tests only after physical forcing/data contracts are verified and G1 authorization is confirmed.
- [ ] External crop-domain evaluation before any crop-generalization claim.

- [x] CPGNet automated CPU CI passed (run 48879644353): 19 tests, exact repository static physics audit with 0 findings, synthetic smoke finite.
- [ ] Invoke independent read-only physics-auditor review; automated CI does not replace scientific review.

- [ ] Build and validate the actual read-only Zarr/ROI/weather loader on owner machine; current adapter accepts prepared arrays only and does not decode HLS QA, Sentinel-1 RTC or derive APAR/fAPAR.

- [x] CPGNet array-level HLS/S1 adapter CI passed (run 48880229059): 23 tests; static audit 0 findings across 8 files; synthetic CPU smoke passed.
- [ ] Independent read-only physics-auditor review remains mandatory before any training command or real-data metric.

- [ ] Add path/ROI orchestration and verify the HLS extractor against actual archive metadata, QA and per-scene values.
- [ ] Implement Stage-1 weather manifest loader and Sentinel-1 RTC file reader; no real MPC archive integration is complete.

- [ ] Verify HLS extractor against the actual owner Zarr metadata/QA/scene values; no real archive was opened in this environment.
- [ ] Implement and validate Stage-1 weather manifest alignment and Sentinel-1 RTC file ingestion.
- [ ] Add owner-machine path/ROI orchestration, then run only after independent physics-auditor approval.

- [ ] Verify actual local S1 RTC Zarr/COG metadata (dtype, scale, offset, NoData, projection and grid) and wire its reader/resampling to the HLS 30 m grid.
- [ ] Implement Stage-1 weather manifest loader and validate interval coverage/units; APAR/fAPAR operator remains unapproved.

- [x] CPGNet HLS/S1 array adapters passed GitHub Actions run 48881040364: 30 tests; static audit 0 findings across 10 files; CPU smoke finite.

- [ ] Resolve the single-global-RUE assumption: evaluate a bounded hierarchical or field-conditioned effective-efficiency parameterization without crop-ID input; test identifiability before cross-crop claims. Published LUE is vegetation/crop dependent.

## RADIANT defect repair checkpoint (2026-12-12)

- [x] H1 implementation: magnitude-gated sign agreement uses |reference derivative| >= 1e-3; exclusions and counts are reported. R0 v3 across five sensors and independent re-audit remain pending.
- [x] M4: S30 SZA, raster grids, Fmask, explicit group IDs, same-day policy, weather provenance, and dead helper all addressed.
- [x] Stage-1 u2 implementation: request daily wind_speed_10m_mean with wind_speed_unit=ms and derive u2 from FAO-56 Eq. 47. The 32-field re-fetch, provenance checks, and ET0 cross-check remain pending.
- [x] M1–M3/M5–M6 code-level repairs: bounded per-pixel soil-brightness prior; dirty-tree/diff provenance and real-run clean-tree guard; docs reconciled; H1 sign-report aggregation committed; C5 positive/negative overlap test added. [ ] Real soil-identifiability assessment and five-sensor R0 sign outputs.
- [x] RadiantSplit: non-authorized temporal/spatial draft written (`radiant_split_draft_v1.json/.md`); `owner_authorized=false`.
- [x] Calendar-climatology and last-valid persistence baseline functions implemented with leakage-safe date handling and synthetic tests. Matched real-data evaluation and calibration/spatial locking remain pending.

## RADIANT gate-to-training queue (2026-12-12, after `8f3e266`)

- [x] Run `scratch/radiant_aux/run_r0_v3_all.sh`: five passing reports, five gate-passed checkpoints and `sign_summary.json` under `scratch/results/radiant_r0_optical/v3/` (2026-12-12; no threshold lowered). [ ] Optional: rerun on one clean commit so the reports carry a single git SHA (the run spanned `201658f` and `5fcf5b0` with an identical R0 code path).
- [x] NBAR-submanifold check run on those checkpoints: `NBAR_SUBMANIFOLD_PASS` for all five; residual labelled as emulator error (2026-12-12).
- [x] Corrected 32-field weather archive fetched, verified and used to rebuild the tensor; ET0 cross-check against FAO-56 passed on 32/32 fields (`Research/physics_registry/stage1_fao56_et0_crosscheck_v1.md`).
- [ ] Owner locks `RadiantSplit`. The 250 m embargo of v1 is unattainable on complete polygons (24 of 371 pairs violate, minimum 8.92 m). Two admissible variants in `Research/physics_registry/radiant_split_proposal_v2.md`: B, the owner's four blocks with a 1.0 m non-touching rule (all 32 farms), and C, 250 m with six buffer farms (26 farms). Lock only through `scratch/radiant_aux/lock_split_proposal.py` with the owner's written statement.
- [x] Fail-closed real-training wiring implemented and tested: `radiant/real_data.py`, `scratch/radiant_aux/run_real_training.py` (seven gates, progress log, resume, reload smoke; dry run on the real train partition: 11 farms, 2,157 pixels, 827,082 valid tokens) and the matched-baseline harness `radiant/matched_eval.py` + `run_matched_baselines.py`. [ ] Request a fresh independent `physics-auditor` `READY TO TRAIN`.
- [ ] Keep the separate global HIGH at `scratch/train_residual.py:136` untouched; owner decision 2026-12-12: out of RADIANT scope, stop item for that track only.
- [ ] Owner decided 2026-12-12 to keep `RadiantSplit` as a **proposal** (`owner_authorized=false`); do not lock without a new explicit owner decision.


## RADIANT training-readiness state (2026-12-12, training-readiness session)

Open, in order:

- [x] **Owner selection (2026-12-12): Variant B** — retain all 32 farms with the 1.0 m non-touching rule. Owner rationale: each farm has its own physical boundary/wall and its own growth timing; farm sequences are treated as distinct groups. This records selection only: `owner_authorized=false`, `locked=false`; no lock has been written.
- [ ] **Boundary-pair analysis:** not run. Owner's physical-boundary and different-growth-timing rationale is recorded; no held-out boundary-pair reflectance has been read. Keep this analysis off unless separately requested.
- [x] **RA-H1 implementation:** NaN-safe masked likelihood and weighted reduction; regression tests cover `radiant_objective` and `_batch_loss` with invalid-token NaNs.
- [x] **RA-H2 implementation:** per-token band masking preserves at least one valid band; regression coverage across 100 seeds.
- [x] **RA-M1 implementation:** run manifest records optimizer settings, epoch limit, command line, resolved input paths, thread count and peak RSS.
- [ ] **Fresh independent physics-auditor review:** the historical verdict remains `NOT READY` on `1101853`; the fixes above are on the PR branch and must be reviewed on its final merged candidate before any real run.
- [ ] **Real-shaped loss-only smoke:** evaluate every train and validation chunk in all four masking modes; synthetic regression tests are not a substitute.
  - [ ] RA-L12: a loss-only smoke over real-shaped chunks (the dry run never calls the model or the loss), and an expected wall time on the hand-over command.
  - [ ] A fresh auditor verdict on the corrected commit, passed to `run_real_training.py --auditor-verdict`.
- [ ] Before any reported comparison (auditor): RA-M2 the loss fits a contamination-mixed operator, not the frozen decoder alone (correct the wording, log contamination statistics); RA-M3 bind the verdict to the reviewed commit SHA; RA-M4 add a temporal interpolation baseline; RA-M5 one test claim per proposal and partition whatever the output directory; RA-M6 recompute the embargo from the farms file at lock and train time.
- [ ] Remaining LOW findings RA-L1…RA-L14 (evidence-hash script paths, stale D23 and missing change log in `ARCHITECTURE.md`, the SLA unit factor, wording of gate B and of the ET0 result, checkpoint-to-report hash binding, static findings outside the touched files, decoder hash in the scorer, completed items kept in this ledger): section 3 of the report.
- [ ] After the lock and on a clean committed tree: matched baselines on the validation partition (`run_matched_baselines.py --partition validation`), then real training (`run_real_training.py`), then the baselines and the model together on the test partition exactly once.
- [ ] Owner's stated next step, testing on the whole 490-farm extent: needs a declared data-contract extension first. The present contract covers the 32-farm HLS subset only, and the 490-field archive is Landsat/METRIC-based.
- [ ] Keep the separate HIGH at `scratch/train_residual.py:136` untouched; stop item for the residual-model track only.

Limits that must travel with any real result:

- Between-farm dependence in this estate is not organised by distance: 13 calibration–train pairs 1.6–3.8 km apart have |NDVI r| ≥ 0.45. A held-out result means other farms under the same weather, not independent farms.
- All 32 farms share one wind and one precipitation series (ERA5, 0.25°).
- 99.6 % of train-partition tokens are clear-valid, so the contamination head trains one-class on this archive.
- Trait values are not recovered parameters: fits stop on the SLA bound (ARCHITECTURE RAD-15).
- R0 evidence is two sensor families sharing one design; the sign margin on the NBAR submanifold is 0.951–0.958 against 0.95.
