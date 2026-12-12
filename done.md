# DONE — PINN Research Workspace Ledger

Completed tasks moved out of `todo.md` per `AGENTS.md` rule (`todo.md` holds future/open tasks only).

## 2026-12-12 — Remote PR closure: #12 (RADIANT repair) and #11 (CPGNet core)

- [x] **PR #12 merged** (`022ef96`, `fix/radiant-h1-token-contract`): H1 magnitude-gated gradient sign agreement (`min_reference_magnitude=1e-3`, eligible/excluded counts reported; thresholds unchanged), H2 platform-aware decoder routing + six-band SRF/B8A selection, M4 token/QA/grid/group/weather-provenance fixes, Stage-1 u2 code path, non-authorized split draft, calendar/persistence baselines, sign-summary tooling. PR checks `cpu-tests`, `contracts`, `synthetic-lab` SUCCESS.
- [x] **PR #11 merged** (`2a1e059`, `research/cpgnet-crop-agnostic-pinn`): CPGNet model core, synthetic harness, HLS/S1 array adapters, physics dossier, C1–C5 tests. Was `CONFLICTING`; conflicts in `ARCHITECTURE.md`, `done.md`, `todo.md` resolved by keeping both CPGNet and RADIANT sections (and fixing two literal `\n` artifacts in the merged architecture text). PR check `cpgnet-cpu` SUCCESS on the merge commit.
- [x] **Post-merge local verification** on `main` at `2a1e059` (geo env): RADIANT 76 passed; CPGNet 36 passed; static physics audit reports 1 open HIGH — pre-existing `scratch/train_residual.py:136` (dead physics term), untouched and tracked in `todo.md`.
- Not done after merge: real R0 v3 for the five sensors, 32-field weather/u2 re-fetch + ET0 cross-check, B8A alias confirmation on the actual archive, independent physics-auditor re-verdict, locked real-data split + matched baselines. No real training claim; L2 ceiling unchanged.

## 2026-12-12 — RADIANT CI and split-geometry hardening

- [x] Explicitly install pandas (fixes the observed test-collection failure), plus pyproj and shapely for split geometry tooling.
- [x] Split generator validates full Polygon/MultiPolygon geometry and reports cross-partition polygon distances, closest farm pairs and embargo violations. Proposal remains unlocked.
- [ ] Regenerate and inspect the geometry proposal against the private owner GeoJSON; no real polygon-distance values are claimed until then.
- [ ] Re-run CI and obtain a fresh independent RADIANT-scoped audit before real training.

## 2026-12-12 — Auditor hardening and owner scope decisions (be9e637)

- [x] **Second independent `physics-auditor` review (`7e81f32`): NOT READY for execution**, but H3/H4 closed in substance. New HIGH **H5**: the NBAR residual label wrongly attributed emulator error to the c-factor/SAIL operator; MEDIUMs M6–M11 recorded (H3 malformed-field hardening, NBAR checkpoint provenance/disjointness, stale architecture SHA and CLI wording, hardcoded threshold claim).
- [x] **H5/M6–M11 fixed** (`be9e637`): NBAR residual relabelled as `emulator-vs-PROSAIL-SAIL residual on the NBAR-normalized submanifold` with c-factor analysis deferred to a separate real-HLS study; summary requires real booleans, one RMSE per band, non-negative RMSE and recomputed excluded fraction; NBAR check requires a passing matching R0 report, SRF hash and checkpoint path parity, proves per-row disjointness from the R0 train draw, records the source SHA of the threshold code, uses `weights_only=True`, and carries a reasoned `# audit-ok: R8` waiver; stale architecture/CLI text corrected. 115 tests passed; scoped audit 0 open HIGH / 0 open MEDIUM / 1 reasoned waiver.
- [x] **Owner scope decisions (2026-12-12):** (1) the pre-existing HIGH at `scratch/train_residual.py:136` stays **out of scope** for RADIANT and remains an explicit stop item on the separate residual track; (2) `RadiantSplit` stays a **proposal** (`owner_authorized=false`) — do not lock it yet. Real training therefore remains blocked by owner decision in addition to the data gates.
- Not done: R0 v3, corrected weather verification, split lock, baselines, fresh RADIANT-scoped `READY TO TRAIN`, real training. No metric or scientific claim promoted.

## 2026-12-12 — Auditor H3/H4 closure, B8A confirmation, split proposal (7e81f32, 8f3e266)

- [x] **B8A alias confirmed on the real MPC archive.** S30 scene directories contain both `nir08a.tif` and `nir08.tif`; `radiant/tokens.py::SOURCE_BANDS["S30"]["nir08"] == "nir08a"` is correct. MTL carries `platform` (`sentinel-2a/b/c`) but no band-name list, so the file inventory is the evidence.
- [x] **One-month `u2` fetch smoke passed** (`/tmp/opencode/u2_smoke`): `daily_units.wind_speed_10m_mean == m/s`, 31 steps, `et0_fao_evapotranspiration` present. A 32-field centroid table was regenerated from the already-verified Stage-1 batch manifest (no new geometry source), and the two unchanged weather passes were carried into `scratch/results/radiant_real_train/weather_stage1_u2_ms_v1/` with rewritten provenance paths; old `scratch/results/weather_stage1/` payloads untouched.
- [x] **Independent `physics-auditor` re-audit on `c6d9d49`: NOT READY** — touched-file static audit 0 HIGH / 0 MEDIUM; new HIGH H3 (sign summary trusted producer flags) and H4 (Stage-1 wind unit label not verified), plus M1–M5. RADIANT 76, CPGNet 36, radiant_aux 9 (with PYTHONPATH), local/Stage-1 58 and internal independent audit passed. All other findings are on untouched tracks.
- [x] **H3/H4 and M1–M5 fixed** (`7e81f32`): sign summary now recomputes every R0 criterion and rejects inconsistent producer flags; `stage1_tensor` requires m s⁻¹ on all `wind_speed_10m*` columns, requires `wind_speed_10m_mean`, and range-checks u2 ∈ [0,25]; `weather_fetch` requests `wind_speed_unit=ms` for archive and previous-runs; CLI baseline status, validation-gate registry, u2 dossier wording, radiant_aux CI/test harness, RADIANT defect register and Stage-1 units section corrected. NBAR-submanifold checker added (`scratch/radiant_aux/nbar_submanifold_check.py`) with unchanged thresholds and operator-approximation residual label; tooling for five-sensor R0 v3 and corrected weather refresh added. Verification: 114 tests passed (RADIANT + radiant_aux + local_tools + Stage-1), touched-file static audit 0 HIGH / 0 MEDIUM; global HIGH at `scratch/train_residual.py:136` untouched.
- [x] **Four-block split proposal prepared, NOT locked** (`8f3e266`, `Research/physics_registry/radiant_split_proposal_v1.{json,md}`): owner chose four disjoint farm blocks and a geometry-derived proposal. Farm geometry only (OGC_FID + polygon), 32 fields, extent 4206 m × 1764 m, nearest-neighbour 262.6 m (median 266.2 m), minimum inter-block distance 265.6 m; proposed embargo 250 m; train block 1 (2020–2023), calibration block 0 (2020–2023), validation block 2 (2024), test block 3 (2025). Limitation recorded: ERA5-Land cells ~9 km, so all farms share weather forcing. `owner_authorized=false`.
- Not done: five-sensor R0 v3, full corrected weather verification + ET0 cross-check, locked split, matched baselines, fresh auditor verdict, real training. No metric or scientific claim promoted; L1/L2 ceiling unchanged.

## 2026-12-12 — Session close: RADIANT prerequisite audit, owner decisions, doc pass (fc289bc)

- [x] **Independent `physics-auditor` verdict on `fc289bc`: NOT READY.** Touched-file static audit: 0 HIGH (1 MEDIUM: absolute default archive path at `fetch_hls_angles.py:46`; pre-existing global HIGH at `scratch/train_residual.py:136` untouched). Verified: PROSAIL soil-parameterization fix correct (rsoil brightness × dry/wet mix; `[0,1]` oracle check never relaxed); train-only input standardization (no val/test leakage); sign-criterion analysis sound (FD near-zero noise 35%, `ant` gradient identically zero, ceiling ≈0.933). New HIGHs: **H1** R0 sign criterion fails as implemented (0.751–0.785 vs 0.95); **H2** sensor/SRF routing unsound (single decoder for all sensors; token lacks platform id; S2 emulators 10 bands vs 6-band tokens). MEDIUMs: M1 locked deployment constants (soil brightness, psoil, alpha, hspot, ant), M2 evidence `git_sha` mismatch (dirty-tree runs), M3 doc/code contradictions, M4 token fail-open asymmetries/unchecked provenance, M5 sign-analysis numbers untracked, M6 tautological C5 contract test.
- [x] **Owner decisions (2026-12-12, via owner Q&A):** (1) R0 sign-agreement criterion → **magnitude-gated sign**: count only entries with |ref| ≥ 1e-3 (spec amendment; thresholds unchanged); (2) **u2 re-fetch authorized**: Stage-1 wind with `wind_speed_unit=ms` + `wind_speed_10m_mean`, provenance recorded, old payloads untouched; (3) locked `RadiantSplit` draft authorized with defaults (train 2020–2023, val 2024, test 2025), `owner_authorized=false` until owner locks.
- [x] **Documentation pass completed:** `ARCHITECTURE.md` D23 and RADIANT section updated to match applied state (token builder + D-ANGLE-1 applied, NBAR convention recorded); dossier `Research/physics_registry/radiant_hls_observation_v1.md` D-ANGLE-1 "applied" text fixed, stale audit-result line updated, H2 + locked-soil (M1) blockers and change-log entry added.
- Commit `fc289bc` (R0 prerequisites: SRF assets, HLS geometry, token builder, emulator fix); 58 tests pass (39 radiant + 10 tokens + 9 aux). Work after this ledger entry remains open (sign gate implementation + re-gate, H2 routing, M4 token fixes, u2 re-fetch, locked split + baselines, sign-analysis script commit, auditor re-verdict).

## 2026-12-11 — RADIANT real-training prerequisites: SRF, geometry, token builder, R0 gate (owner-authorized)

- [x] **SRF assets built** (`scratch/radiant_aux/srf_from_pyspectral.py` → `scratch/radiant_aux/srf/srf_{l8_oli,l9_oli,s2a_msi,s2b_msi,s2c_msi}.npz`, gitignored; provenance in tracked `srf_manifest.json`): pyspectral RSR deposit (Zenodo 19373017, sha256 `610b80fa…94f9df`) — **secondary mirror**; primary ESA/USGS endpoints 403/404 from this workstation (recorded limitation). Band-centre parity ≤0.7 nm (L8/L9), 3.7–17.4 nm (MSI; S2A B12 definitional). L9 wavelength-order numbering handled explicitly; mis-mapped band rejected by test.
- [x] **PROSAIL soil-parameterization defect fixed** (`radiant/observations.py`, `model.py`): scalar passed as `rsoil0` (soil *spectrum*) → flat grey soil, NIR > 1. Now standard `rsoil` brightness × dry/wet mix (`psoil`=0.5). 22 500 draws × 5 sensors: zero values outside [0,1] (0.0066–0.7756). The `[0,1]` gate check was never relaxed. Dossier: `Research/physics_registry/radiant_hls_observation_v1.md`.
- [x] **Emulator harness improved to reach existing thresholds** (`radiant/observations.py`): input-standardization buffers (fit on train split only), hidden 256×3, AdamW 2e-3 + cosine. Tests: 58 passed (39 radiant + 10 tokens + 9 aux). Physics static audit: no HIGH in touched files (pre-existing HIGH at `scratch/train_residual.py:136` unchanged).
- [x] **R0 optical gates executed, all 5 sensors, 100k test splits** (`scratch/radiant_aux/run_optical_gates.py`): v1 **BLOCKED** (max band RMSE ~0.055, grad corr 0.73–0.76); v2 **passes RMSE** (max 0.0041 L8/L9, ≤0.0020 MSI; limit 0.01), **gradient correlation** (0.999+; limit 0.95) and **relMAE** (≤0.0091; limit 0.20), **BLOCKED solely on unweighted sign agreement** 0.751–0.785 vs 0.95 — unreachable as implemented (35% of FD entries |ref|<1e-4 are noise; `ant` PROSPECT-5 gradient identically zero caps agreement ≈0.933). **No threshold changed.** Reports (gitignored): `scratch/results/radiant_r0_optical/{r0_optical_*.json,v2/r0_optical_*.json}`. Owner/spec decision needed on the sign criterion; optical loss stays locked. Claim **[L1/L2 emulator-vs-oracle only]**.
- [x] **HLS angle assets fetched**: 632/632 scenes (L30 315 + S30 317), 0 failed, `scratch/radiant_aux/angles/` (gitignored; `angles_manifest.json` inside). Cross-checks: SAA vs MTL Δ0.02°; SZA/SAA vs NOAA ≤0.41°. `fetch_hls_angles.py` now idempotent with `--resume`.
- [x] **Per-pixel `TokenBatch` builder** (`radiant/tokens.py` + 10 tests): 6 shared NBAR bands + `fmask` QA + geometry + caller weather; fail-closed (no imputation, unit contract enforced). **D-ANGLE-1 applied in builder**: token carries NBAR normalization geometry (VZA=0, rel-az=0, SZA from layer); observed angles preserved in metadata. Real-scene integration: 3 scenes → valid TokenBatch, 19 140/19 250 clear px/scene. **D-ANGLE-1 auditor verdict (2026-12-11, independent audit of `fc289bc`): convention approved with conditions** (NBAR treatment tto=0, psi=0 with observed angles preserved in metadata; conditions: NBAR-submanifold gate evaluation before unlocking, SZA approximation <0.5° recorded, c-factor-vs-SAIL residual labelled as operator approximation).
- [x] **`u2` dossier written** (`Research/physics_registry/stage1_wind_u2_v1.md`): current Stage-1 wind is `wind_speed_10m_max` km/h — wrong statistic AND unit vs FAO-56 `u2` (daily mean m/s at 2 m = 0.7479 × 10 m mean). Fix needs a Stage-1 re-fetch (owner scope); RADIANT weather blocker is real.
- Not done / still blocked: five-sensor R0 v3 rerun with the new six-band SRF mapping, actual 32-field u2 re-fetch and provenance/ET0 cross-check, real low-LAI soil-identifiability validation, actual five-sensor sign-summary outputs, independent physics-auditor READY TO TRAIN verdict, and locked real-data RadiantSplit calibration/spatial protocol. **RADIANT real training remains blocked by its own gates.**

## 2026-12-11 — Real MPC archive: preflight + retrospective WISE execution (G1, owner-authorized)

- [x] **Preflight on actual inputs PASSED** (`bef01b0`): `scratch/results/preflight/preflight.json`; MPC L30 315 / S30 317 / S1 364 scenes, Zarr L30 `[315,7,100,164]` + S30 `[317,10,100,164]`, ROI 32 unique `OGC_FID`, four Stage-1 weather manifests and 32/32 field hashes verified, RAM/disk estimate warnings empty. Fixed blocker: zarr 3.1.6 `Array` has no `__len__` (`common.py:50`) — regression test added.
- [x] **Retrospective WISE run on real data** (`af8fa4f`, `scratch/results/local_run_wise_retrospective_v2`): cwd `/home/mahdi/RS/Thesis/PINN`, geo Python 3.11.18, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, `--expected-fields 32 --a2-test-year 2025 --a2-anchor-mode retrospective_wise`, 794 s wall, exit 0, empty stderr. `artifact_inventory.json`: 106 artifacts verified (exist, non-empty, manifest hashes match). Fixed second blocker: per-lead previous-runs leading edge is genuinely `absent` (Research/22_ §3), fixed in `af8fa4f` with two regression tests; no fill, no relabelling.
- **Scientific status: BLOCKED, not passed.** `pixel_a2_status=blocked_no_finite_agdd_scores`: 0/32 fields and 0/4198 pixels scored on held-out AGDD; `fit_counts` DOY 4198 / DAE 0 / AGDD 0; `skipped.no_test_year_anchor=4198`. Anchors by year 2020=969, 2021=41, 2022=0, 2023=11, 2024=0, 2025=0. MACD up-crossings exist in all years (field 184: 942 in 2020, 1213 in 2025) but fixed `momentum_threshold=0.01` exceeds the observed positive-MACD amplitude in later years (field 184 max 0.0161 in 2020 vs 0.0063 in 2021 / 0.0070 in 2025). **No threshold was changed** — lowering it would tune on the held-out year. Owner decision required before any A2 claim. Claim rung stays L2; no G2/G3/stress claim.
- Evidence paths: `scratch/results/local_run_wise_retrospective_v2/{local_pipeline_summary.json,pixel_a2/pixel_a2_manifest.json,pixel_a2_review.md,artifact_inventory.json,stage0_pixel_audit.json,stage1_tensor/tensor_qa.md}`. Failed attempt 1 retained at `scratch/results/local_run_wise_retrospective/` (445 s, Stage-1 forecast blocker).
- [x] **Online trailing run on real data** (`bb3fdc8`, `scratch/results/local_run_online_trailing`): same inputs/env, `--a2-anchor-mode online_trailing`, 958 s wall, exit 0, empty stderr, `artifact_inventory.json` = 106 verified artifacts. `pixel_a2_status=finite_scores_present_review_required`; AGDD coverage **32/32 fields and 4189/4198 pixels (99.79%)**; fits DOY 4198 / DAE 4197 / AGDD 4196; 2025 anchors 4198, events 21991; skipped: 1 `no_test_year_anchor`, 1 `baseline_or_ou_fit`. Field 184 held-out 2025: `score_agdd` finite 8385/14097 cells (median 0.433), `score_agdd_ou` finite 8385/14097 (median 0.560) — diagnostic magnitudes, **not** accuracy or skill. Both arms remain `NOT_EVALUATED` for archive acceptance; `multi_event_pixels` = 4187/4198 in 2025 flags the single-cycle assumption (Research/44 §4). No threshold changed, no scientific claim promoted; L2 ceiling, G2/G3 still owner decisions. Evidence appended to `Research/43_A2_AGDD_DAE_Prototype.md`.

## 2026-12-08 — Real-data NDVI gap-fill propose-and-test loop (scratch only, L2)

- [x] **E1 holdout-year 2025 NDVI reconstruction from observed neighbours** (`scratch/gapfill_experiment.py`): geo env, seed 0, git HEAD `7847dd7`, inputs = zarr-derived `field_timeseries.csv` (sha256 in `metrics.json`) + verified Stage-1 tensor; 32 fields, 3519 held-out pairs. Calendar interpolation **MAE 0.0191635, RMSE 0.027650, R² 0.9815, bias +0.00047** (scratch/results/gapfill/metrics.json E1.calendar); persistence MAE 0.026097; thermal-AGDD 0.019134; ridge 0.020008; HGB 0.019897. (E1b local weighted regression is separate: calendar-global MAE 0.020262 / R² 0.9792.) Leave-one-field-out ridge MAE 0.02117 ± 0.00324, R² 0.950. E2 cross-sensor same-day NDVI (NDMI/BT/red-edge/weather; SAVI/EVI2/red/nir excluded) ridge 0.0355 / HGB 0.0224, R² 0.9757 — still worse than interpolation.
- [x] **E1b local weighted regression in thermal time** (`scratch/gapfill_local.py`, k=12, 160 GDD bandwidth) — MAE 0.023825 vs calendar-global 0.020262: negative result, logged (over-smoothing).
- [x] **E1c within-sample interpolation check 2020–2025** (`scratch/gapfill_leyo.py`): *not* LOYO (neighbour search did not exclude held-out year); true LOYO yields 0 valid rows (scratch/results/gapfill/leyo_metrics.json). The 0.0253/0.0258 figures have no matching artifact and are **unverified/superseded**.
- **Artifacts (git-ignored):** `scratch/results/gapfill/{metrics.json,e1_predictions_2025.csv,leyo_metrics.json,leyo_predictions.csv,state.json,dataset.csv}` + `fig_e1_scatter.png`, `fig_e1_gap_bins.png`, `fig_e1_field_timeseries.png`, `fig_e2_scatter.png`, `fig_e1b_thermal_vs_calendar.png`, `fig_leyo_gap_and_year.png`. Claim **[L1/L2 — prediction of a real observed index; NOT stress detection, NOT METRIC ET]**. No gate touched; no production edit; METRIC never used as input; S1 not yet read. Resumable state + 6-hour automation `aut_255c02fa1001fBsosbU3B44Ti5` continue E3 (S1, needs provenance), E4 (ETaDaily surrogate, circularity guard), E5 (physics-constrained learned model + ablation).

## 2026-12-12 — E5 Physics-constrained GDD monotonic prior (scratch only, L2)

- [x] **E5 GDD monotonic growth prior tested & rejected** (`scratch/gapfill_physics_prior.py`): geo env, seed 0, git HEAD `c6d9d49`. 32 fields, 3519 held-out 2025 pairs. Baselines: calendar MAE 0.01916, AGDD MAE 0.01913. With monotonic prior:
  - **Isotonic regression on AGDD (pure prior): MAE 0.210, R² -0.62** — catastrophic failure
  - **Ridge with soft monotonicity penalty: MAE 0.383, R² -3.54** — catastrophic failure
  - **HGB with isotonic AGDD feature: MAE 0.02039 (vs cal 0.01916, Δ=-0.0012, CI [-0.00167, -0.00079], better_frac 0.48)** — significantly worse than calendar
  - LOFO: isotonic AGDD MAE 0.202 ± 0.020 vs calendar 0.025 ± 0.008 (all 32 fields worse)
  - By gap: ≤15d iso MAE 0.210 vs cal 0.0190; 16-30d iso MAE 0.236 vs cal 0.0259
- **Conclusion**: The assumed monotonic NDVI growth w.r.t. AGDD is violated by senescence, harvest, and inter-field variability. The physics prior is misspecified for this crop/region. **Honest negative result recorded; no threshold lowered.**
- Claim **[L2 relative]**. Artifacts: `e5_physics_prior_metrics.json`, `fig_e5_prior_by_gap.png`, `fig_e5_prior_paired_delta.png`, updated `state.json`. No open gap-fill experiments remain.

## 2026-12-10 — E3 S1 integration into E1/E2 baselines (scratch only, L2)

- [x] **E3 S1 per-orbit features added to NDVI gap-fill** (`scratch/gapfill_s1_integration.py`): geo env, seed 0, git HEAD `89eebf0`, provenance declared in `scratch/s1_provenance.json` (Stage-2 S1 GRD VV/VH, 364 scenes 2020-2025, per-orbit, nearest ±6d, 99.7% match). 32 fields, 3519 held-out 2025 pairs. Baselines (no S1): calendar MAE 0.01916, AGDD MAE 0.01913. With S1: **Ridge MAE 0.02152 (worse)**, **HGB MAE 0.01465 (BETTER than calendar)**. Paired ΔMAE HGB vs calendar: +0.0045 (CI [0.0039, 0.0052], better_frac 0.584). By gap: ≤15d HGB MAE 0.0145 vs cal 0.0190 (Δ=+0.0046, CI excludes 0); 16-30d HGB MAE 0.0242 vs cal 0.0259 (Δ=+0.0017, CI includes 0). LOFO ridge+S1 MAE 0.0218 ± 0.0019 (worse than LOFO ridge without S1 at 0.0212 ± 0.0032). **First learned model to beat simple calendar interpolation baseline.** Claim **[L2 relative — accuracy vs simple baselines on held-out satellite observations]**. Artifacts: `e3_s1_integration_metrics.json`, `fig_e3_s1_by_gap.png`, `fig_e3_s1_paired_delta.png`, updated `state.json`.

## 2026-12-08 — E4 Physics-Informed ET Emulator (PINN) on METRIC ETaDaily (scratch only, L2)

- [x] **E4 ETaDaily PINN emulator trained & evaluated** (`scratch/pinn_eta.py`): geo env, seed 0, git HEAD `7847dd7`. Target = METRIC ETaDaily (declared TARGET ONLY in `scratch/etric_target_provenance.json`; never an input; inputs exclude thermal/LST/CWSI/TVDI and all METRIC products). Process prior: `ETa = ET0 * Kc(SAVI) + offset`, Kc clipped [0.1, 1.3] fitted on train folds; gated MLP residual (|r| ≤ 10 mm/day matching ridge capacity); loss penalises ETa < 0 and ETa > 12 mm/day (p99 of METRIC product). 32 fields, 2020–2025, leave-year-out 2025 holdout (n=1984), 12-field LOFO, paired bootstrap CIs, ridge reference on same features. **Results (2025 holdout):** PINN MAE 1.26, R² 0.833 **beats ridge** MAE 1.39, R² 0.805 and **beats Kc prior** MAE 2.03, R² 0.51. Paired ΔMAE vs Kc prior: 0.76 (CI [0.68, 0.85], better_frac 0.68). LOFO: PINN beats prior on all 12 fields (mean MAE 1.31 vs 1.92). S1 ablation: no measurable gain (S1_gain_MAE = −0.021). Claim **[L2 relative — emulation of a model-derived product; NOT ground-truth ET or stress detection]**. Artifacts: `eta_pinn_metrics.json`, `eta_pinn_predictions_2025.csv`, `fig_eta_pinn_scatter.png`, `fig_eta_pinn_baselines.png`. Provenance: git SHA `7847dd7`, `eta_sha256` `7edb78de...`, `s1_sha256` `4cd6ab...`. Tests: 8/8 passed.

## 2026-12-08 — Fresh full D2–D8 re-run after FAO-56 / calibration changes (G1, owner-authorized)

- [x] **Regenerated `Research/21_G2_Feasibility_Report.md` from current code** (the 2026-12-07 morning report was generated from `61fea6e` and was stale). Command: `cd /home/mahdi/RS/Thesis/PINN && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/d2_d8_harness.py --tensor scratch/results/local_run/stage1_tensor/tensor.npz --csv scratch/results/local_run/timeseries/field_timeseries.csv --out scratch/results/local_run/d2_d8 --report Research/21_G2_Feasibility_Report.md --d3-trials 30 --inject-trials 8` (Python 3.11.18, numba-jit, seeds D3=0 / injection=1, 32/32 fields, 41.31 s wall, git HEAD `82f3367` at generation + three small fixes below, committed with this change). `pytest scratch/ -q`: **47 passed**. Fail-closed smoke first (`--smoke --out scratch/results/local_run/d2_d8_rerun_smoke`): 47 pytest passed, smoke report generated, no thresholds edited.
- [x] **Three evidence/report defects fixed before the final run:** `scratch/report_g2.py` §2 previously claimed all fits use `s_prior=0` (false with default FAO-56 forcing in D2) — now conditional on the recorded forcing mode and explicitly labels the rainfed upper bound and which arms keep zero forcing; `scratch/d2_d8_harness.py` wrote `D2.finite_ci_count` as a JSON string via `default=str` — now `int`; D2 now records `rho_raw_pairs` so the report attributes FAIL to `gamma_sen|phi_sen` (|ρ|=0.930) instead of mislabelling it as κ–α degeneracy (κ|α=0.744). Added `Research/21_ §6` caveat: A2 AUPRC=1.000 on gradual/shock injections saturates the ΔAUPRC arm of AC-20.
- **Fresh machine labels** (frozen thresholds, no self-verdict): D2 FAIL (identifiable max|ρ|=0.930, finite CI 370/370); D3 FAIL (bias 0.003, coverage 1.000 vs [0.88, 0.98], n=30); D4 PASS(owner to ratify) (0 saturated); D6 PASS(owner to ratify) (r=0.993, 1824 pairs); D5/G4 FAIL (masked FAR 0.595, unmasked 0.601, 2.66 alerts/season, 153 controls); D7/D8 FAIL (ΔAUPRC −0.138, Δdelay +12.92 d); phenology negative arm FAIL (FAR 0.890); G5 FAIL (BT proxy, relative gain 0.001); AC-16 PASS(owner to ratify) (max|Δ|=0). Artifacts: `scratch/results/local_run/d2_d8/d2_d8_evidence.json` (git-ignored; tensor sha256 `42e752a4…`, CSV sha256 `1af653a7…`) + `Research/21_G2_Feasibility_Report.md` (generated 2026-12-08T06:37Z). Claim ceiling `[Stage-1 diagnostics — L2 ceiling; G2 owner decision pending; G3 forbidden]`; no gate lowered; G2 verdict and G3 remain owner decisions.

## 2026-12-07 — Four OpenSpec Change Slices + Synthetic-First Implementation (`cycle_reset`, `pissm_full`)

- [x] **OpenSpec changes proposed (all 4):** `stage1-tensor-after-fetch` (blocked on verified Stage-1 manifests), `cycle-reset-segmentation`, `pissm-full-state-space`, `d2-d8-g2-report` (blocked on 1–3 + fetch). Each carries full `proposal.md`/`design.md`/`spec.md`/`tasks.md` with staged contract, L2 boundary, and G-gates explicit; no implementation promoted to production; no thresholds edited.
- [x] **Change 2 implemented:** `scratch/cycle_reset.py` — robust SAVI-drop reset detection (abs + robust-z), optional NDTI-style `SWIR16/red` confirmation, `min_cycle_days` enforcement, explicit `fallback_annual` (low-confidence) and `single_cycle` paths; writes git-ignored `cycles.csv` + report + manifest.
- [x] **Change 3 implemented:** `scratch/pissm_full.py` — daily `(B, φ, s)` integrator (saturating OU stress, senescence gate), bounded `least_squares` fit with `pinv` covariance fallback, `κ×α` product-identifiability reporting, `estimate_s_prior_from_obs` (labelled non-GT proxy), `causal_residual_at` enforcing prefix-only fits. Stage-0 default `s_prior=0`.
- [x] **Tests:** `scratch/test_cycle_pissm_full.py` (sawtooth reset recovery, growth/stress dynamics, product recovery on sparse cadence, AC-16 future-perturbation invariance ε≤1e−6, proxy sign) — **22 pytest passed** overall. CLIs smoke-tested on a synthetic `field_timeseries.csv` fixture (4 candidate cycles recovered from 720 d).
- [x] Stage-1 tensor build completed 2026-12-07 (change 1; entry below). Real-data D2–D8 execution remains pending (change 4) — no model claim made; `G2` not evaluated.

## 2026-12-07 — Light Execution Profile (`AGENTS.md` revision, owner-approved softening)

- [x] **Two-tier guardrails added to `AGENTS.md` (Execution Profiles):** Light profile is now the default for scratch/synthetic/plots/docs/small read-only QC (real pytest/smoke, honest labels, no fabrication, outputs untracked, smallest diff). Heavy profile reserved for Stage-1 fetch and real-data `D2–D8` diagnostics/`G2` reporting. Stop conditions narrowed to integrity/provenance/claim/boundary/data-contract failures; everything else is warn-and-log. Truthfulness Contract unchanged. `scratch/README.md` notes the Light profile.

## 2026-12-07 — G1 Authorization (Option A) + Local Workstation Tooling (`scratch/local_tools/`)

- [x] **Owner granted `G1` (Option A):** explicit authorization for read-only Stage-1 fetch + `D2–D8` diagnostics + signed `G2` report; recorded in `Research/20_G1_Authorization_2026-12-07.md`. `G2` not evaluated, `G3` remains forbidden, L2 ceiling unchanged, production/`thesis_implementation/` untouched. Not executed in the cloud sandbox (no zarr, no Open-Meteo egress).
- [x] **`scratch/local_tools/` implemented (read-only, outputs git-ignored):** `inventory.py` (zarr shapes/attrs/gap stats + optional hash sample), `field_timeseries.py` (per-field masked 2-px-eroded medians → long CSV + summary), `gap_validity.py` (Δt stats, `>45 d` windows, optional PNG), `dual_sensor_scatter.py` (57-pair per-band r/bias/MAE + optional PNGs), `thermal_bt.py` (L30 BT medians + monthly field×month heatmap), `weather_fetch.py` (Open-Meteo Historical + Previous Runs `1–7 d`, fail-closed, provenance+SHA256 manifest — local workstation only), `pissm_fit.py` (reduced Stage-0 κ×α grid + profile-κ χ² CI; product-identifiability caveat encoded), `figure_manifest.py` (local `gallery.html`), `run_local_pipeline.py` (orchestrator). No real data executed in sandbox.
- [x] **Tests:** `scratch/test_local_tools.py` (qa_invalid bits, BT conversion formula, gap stats, URL builders incl. pre-2024-03 Previous-Runs rejection, reduced-fit product recovery, figure manifest) — `pytest` → 15 passed with existing scratch tests.

## 2026-12-07 — Minimal Visual Outputs (`scratch/pissm_visualize.py`)

- [x] **Minimal visual deliverables proposed + implemented:** `scratch/pissm_visualize.py` renders synthetic figures `fig1_timeline_{control,gradual,shock}.png`, `fig2_gap_histogram.png`, `fig3_recovery_diagnostics.png` (κ histogram/bias/κ–α scatter), `fig4_alert_burden.png`, plus `synthetic_metrics.json`. PNGs and `synthetic_metrics.json` are generated locally and now git-ignored (`scratch/results/figures/`) — nothing under `figures/` is committed. `[design-only]` `[synthetic]` — illustrative only, NOT evidence about real fields.
- [x] **Local-ready raw-channel mode:** same script with `--zarr/--roi` reads the local HLS zarr read-only (2-px erosion, HLS fmask validity incl. nodata/cloud/adjacent/shadow/water/snow) and writes per-field `local_timeline_<fid>.png` (L30/S30 SAVI/EVI2, NDMI, S30 RENDVI, L30 BT (K), valid_frac), `fig_local_gap_histogram.png`, `local_timeseries_field_<fid>_{l30,s30}.csv`, `local_summary.csv`. Raw channels only; no fit/stress claim on real fields; interpretation gated behind the owner G1 decision. Not executed in sandbox (real zarr not present).
- [x] **Tests:** `scratch/test_pissm_visualize.py` (synthetic output smoke test + local failure-path test); `pytest scratch/test_pissm_scratch.py scratch/test_pissm_visualize.py -q` → 7 passed (sandbox `/tmp/venv-scratch`, numpy 2.4.6, matplotlib 3.11.2).

## 2026-12-07 — Open Questions Register & Scratch Synthetic Prototype (Supervisor Summary Prep)

- [x] **Open-questions register (`Research/19_Open_Questions_Tentative.md`):** Created living OPEN document with owner tentative answers Q1=both (ERA5-Land+IFS), Q2=Open-Meteo ET0, Q3=nearest, Q4=unknown (absent), Q5=synthetic+local-ready — all explicitly non-definitive/revisable; Q6 (G1), Q7 (supervisor format), Q8 (Stage 2/3) remain open. Does not authorize G1.
- [x] **Preliminary synthetic PISSM prototype (`scratch/`):** `scratch/pissm_scratch.py` + `scratch/test_pissm_scratch.py` (5 pytest passed) + `scratch/README.md`; ran seed 42, 12 trials → `scratch/results/scratch_report.md` (synthetic kappa bias −10.5%, corr −0.81, AC-16 max diff 0.0, control FAR 8.1%, gradual delay median 24.5 d, shock 8.5 d). `[design-only]` `[synthetic]`, NOT G1, NOT real zarr results; code local-ready after G1. Prepared as interim supervisor summary per owner request.

## 2026-12-07 — Local Zarr QC (`§A`), OpenSpec 1.1 Cross-Check & Stage-1/G1 Prep

- [x] **Romero-Izquierdo (2026) registered:** Added to `Research/13_External_Search_Literature_Log.md` and `Papers/COMPREHENSIVE_READING_NOTES.md` as literature/design context only (not PISSM evidence; full-text path cited).
- [x] **Local zarr contract QC (`§A`, read-only):** Created `cycles/local_zarr_qc.py` + `cycles/test_local_zarr_qc.py` (pytest smoke passes) and ran the full script; produced `Research/16_Local_Zarr_QC_Report.md` with measured fmask bits (L30 water 0%, S30 0.32%, snow both), monthly BT `289–312 K` and `2-px` erosion `112–141` px/field, 57 dual dates with shared-band `r = 0.97–0.99`, and `Δt`/`valid_frac` distributions (`L30 Δt>45 d` `0.64%`, S30 `0%`). No diagnostic execution; `G1` still pending.
- [x] **OpenSpec 1.1 sibling cross-check:** Read `../thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md` against `openspec/changes/pinn-identifiability-first-gates/references/external-capability-delta.md`; documented 7 kept/strengthened agreements and 8 deprecated assumptions that must not transfer in `Research/17_OpenSpec11_Sibling_CrossCheck.md`. No file under `../thesis_implementation/` modified.
- [x] **Stage-1 weather fetch plan + G1 request draft:** `Research/18_Stage1_Weather_Fetch_Plan_and_G1_Request.md` records declared sources (`ERA5-Land/IFS` `w_{≤t}`, `Previous Runs` `IFS HRES` `1–7 d` from Mar 2024), provenance-first fetch procedure, owner open questions Q1–Q4, and the read-only `D2–D8` G1 authorization request. No data fetched; no G1 execution performed.

## 2026-12-07 — D2–D8 Diagnostic Harness (G1, owner-authorized; full run owner-executed)

- [x] **Harness implemented + smoke-verified:** `scratch/d2_d8_harness.py` (split manager LOFO 32 + LOYO 6×30 d, D2 identifiable-set |ρ|/finite CIs, D3 zarr-cadence recovery ≥30 trials, D4 saturation census, D6 57-dual-date cross-sensor r, D5/G4 window-level FAR on confirmed resets, D7/D8 S1–S6 injection ladder vs A2 with non-circular AUPRC/Δdelay and phenology negative arm, G5 TOA-BT ΔT branch, AC-16 ≤1e−6), `scratch/report_g2.py` (evidence tables, frozen thresholds side-by-side, explicit `G2: owner decision pending`, no verdict), `scratch/fast_integrator.py` (Numba JIT parity ≤1e−12 vs pure-Python reference). 8 new pytest tests, suite **35 passed** with `RuntimeWarning` as error. Smoke (4 fields, 6 D3 / 2 injection trials) 4.5 s: D2/D4/D6/AC16 machine-PASS(owner to ratify), D3/D5-G4/D7-D8 FAIL — no thresholds lowered. Full 32-field command recorded in `todo.md` Priority 2; **owner runs it** to produce `scratch/results/local_run/d2_d8/d2_d8_evidence.json` (git-ignored) and `Research/21_G2_Feasibility_Report.md` (tracked). Claim ceiling L2; G3 forbidden.

## 2026-12-07 — Stage-1 Tensor Build (G1, owner-authorized)

- [x] **32-field verified Stage-1 tensor built:** Added `scratch/local_tools/stage1_tensor.py` + `scratch/test_stage1_tensor.py` (4 new tests; suite **27 passed** with `RuntimeWarning` as error). Fail-closed verification of all 4 fetch batch manifests (32/32 sha256/coverage/units), Keating `f_T(9/32/45)` and AGDD `clip(Tmean−9,0,36)`, 57 dual L30/S30 dates collapsed with source tags (575 obs dates/field), causal drivers from `era5` only (RH/VPD `absent`, no fill), `s_prior=NaN`, structural split at verified previous-runs boundary `2025-10-01T00:00`. Outputs (git-ignored, never committed): `scratch/results/local_run/stage1_tensor/tensor.npz` (32 fields, 961 arrays), `tensor_manifest.json` (git SHA `9b3f670`, command/env/hashes), `tensor_qa.md`. OpenSpec `stage1-tensor-after-fetch` tasks 1.1–1.6 closed; spec/design updated to actual forecast boundary. Claim level `[Stage-1 inputs — L2 ceiling]`; not G2, G3 forbidden.

## 2026-12-07 — Stage-1 Weather Fetch (G1, owner-authorized)

- [x] **Stage-1 weather fetched, hash-verified, reported (all 32 fields):** Corrected doc-verified Open-Meteo identifiers (`ecmwf_ifs`, `wind_speed_10m*`) after HTTP 400 diagnosis; added chunked batch fetcher `scratch/local_tools/weather_fetch_batch.py` (8 locations/request, `Retry-After`-aware 429 + transient-network retry) on branch `fix/weather-fetch-model-id`, committed as `53f6d7d` + `4e71443` and merged into `main` on 2026-12-07. Four passes completed: `archive_era5` (7 daily vars), `archive_era5_land` (3 temp vars), `archive_ecmwf_ifs` (5 vars), `previous_runs_ecmwf_ifs` (7 vars × 7 leads, `2025-10-01T00:00`→`2025-12-31T23:00`; earlier period `absent`). Verified 32/32 field JSONs + 32/32 per-field manifests + 32/32 sha256 matches + 4 batch manifests per pass; all variables fully non-null; pytest **16 passed**. Outputs git-ignored, **not committed**. Report: `Research/22_Stage1_Weather_Fetch_Report.md`. Claim ceiling **L2**; **no G2 verdict**, **G3 forbidden**.

## 2026-12-06 — Architecture, Pre-Registration, Consultation Deck & OpenSpec `G0`

- [x] **Vision & handover capture:** Captured PI-SSL-GRU vision (`Research/00_Knowledge_Source_PI_SSL_GRU_Vision.md`) and recorded external LLM handover prompts/synthesis (`Research/09_`, `10_`, `11_`).
- [x] **Staged data contract (`AGENTS.md`):** Established verified `Stage 0` (`hls_farms_subset_2020_2025.zarr`), declared `Stage 1` (`Open-Meteo` / station weather), declared `Stage 2` (`Sentinel-1 VV/VH`), and future `Stage 3` (field labels), preserving `L2` ceiling and excluding `METRIC`-as-input, `LAI`, and Landsat C2 L2 `ST_B10`.
- [x] **Early Warning & external literature log:** Registered `[design-only]` staged early-warning architecture (`Research/12_Early_Warning_Proposal.md`) and verified external literature URLs/DOIs including continuous-time SDEs, crop-clock assimilation, and Dual-Filter `CST+SPRT` (`Research/13_External_Search_Literature_Log.md`).
- [x] **Supervisor consultation deck (`Papers/supervisor_consultation.html`):** Rewrote into a concise 16-slide RTL Reveal.js deck tailored for a busy supervisor (complete bibliography, clear State-Space + Physics-Informed explanations, proposals, 6 clean questions without internal repo references, `EnKF`, or lecturing boxes; `node --check` & HTTP 200 verified).
- [x] **Frozen mathematical formulation (`Research/14_PISSM_Mathematical_Formulation.md`):** Locked 3-state continuous-time pixel `PISSM` equations `(B_{p,t}, φ_{p,t}, s_{p,t})` + bounded causal cycle vigor `α_{f,c}`, `Stage 0/1` forcing, 57 dual-sensor `L30/S30` single-epoch collapse, Dual-Filter 1-date discrimination (`CST` + cold-cloud veto + `SPRT/CUSUM`), `SWIR/NDTI` harvest/reset & fallow gating, two-level spatial readout (`≥ 2/8`), `D1` summary table, vectorized CPU parallel-worker blueprint, and internal `Stage 1 EnKF` benchmark documentation.
- [x] **Owner pre-registration & evaluation protocol (`Research/15_Evaluation_Protocol_And_Preregistration.md`):** Locked all owner decisions from `2026-12-06` (`FAR ≤ 5%`, budget `≤ 2.0/season`, `|ρ| ≤ 0.90`, `D3` bias `≤ 15%` & `95% CI ∈ [88%, 98%]`, `D4 ≤ 25%`, `D6 r ≥ 0.85`, `AC-20 ΔAUPRC ≥ +0.03` or `Δdelay ≤ −5 d`, `c(t) ≥ 15`, `Δt > 45 d` unassessable, `ε = 1e−6`, `LOFO+LOYO ±30 d`, `G5`, 1-date Dual-Filter, `SWIR/pending` reset, plus verified `Open-Meteo` anti-leakage split separating `ERA5-Land/IFS` `w_{≤t}` from `Previous Runs` `IFS HRES` `1–7 d` forecasts starting Mar 2024), reconciled `R1–R7`/`F1–F5`/`C1–C5`, proved `D1` scale invariance analytically, drafted staged pixel/zonal tensor schema (`§4`), and specified falsifiable evaluation protocol (`§5`).
- [x] **Partial provenance verification from `cycles/provenance.json`:** Verified `zarr_sha256`, `roi_sha256`, `L30 = 315`, `S30 = 317`, `57` dual dates, `1-px` boundary erosion pixel counts (`172–205` px/field, 0 empty), and `lwir11` calibration plausibility across `10,080` field-scenes (`BT_K ∈ [284.36, 329.47] K`, `0` quarantined, `is_land_surface_temperature: false`).
- [x] **OpenSpec active change aligned & `G0` approved (`openspec/changes/pinn-identifiability-first-gates/`):** Updated `openspec/config.yaml`, `proposal.md`, `design.md`, `specs/physics-model-identifiability-gates/spec.md`, `references/external-capability-delta.md`, and `tasks.md` (`26 / 40` tasks completed across `§1.2–1.5`, `§2`, `§3`, `§4`, `§5.1–5.2` after G1 grant; `G0` marked **APPROVED by Owner**, `G1` granted 2026-12-07).
- [x] **Engineering discipline & memory setup (`AGENTS.md`, `MEMORY.md`, `done.md`):** Added `Ponytail` (`full` mode), CPU/agent parallel-worker rules, and `MEMORY.md` + `done.md`/`todo.md` ledger discipline.

## 2026-12-08 — G2 Owner Decision Recorded (`Research/23_`) + APSIM Deep Dive (`Research/24_`)

- [x] **Owner G2 verdict recorded (`OpenSpec pissm-fao56-forcing-calibration` 7.8):** `Research/23_G2_Owner_Decision_2026-12-08.md` — owner said «آره ثبت کن» after the 2026-12-08 full-run evidence summary. `PISSM-Full` **not admitted**; all FAIL machine gates rejected (D2 γ_sen–φ_sen couple; D3 coverage 1.000 structural; D5/G4 FAR 0.595; D7/D8 ΔAUPRC −0.138 / Δdelay +12.92 d; G5 thermal nil; neg-arm FAR 0.890); D4/D6/AC-16 ratified as machine comparisons only; mandated frozen fallback **`DOY/AGDD + OU → A2`** (`Research/15_` §5.5); `G3` remains **FORBIDDEN**; thresholds unchanged; L2 ceiling; contiguous-estate caveat; documented evaluation-apparatus deficiencies (AC-20 AUPRC saturation; D3 band unsatisfiable on well-specified synthetic; D5 control-definition mismatch; Stage-3 ground truth absent).
- [x] **APSIM deep-dive (`Research/24_APSIM_Deep_Dive.md`):** researched from in-repo Keating-1999 notes + `APSIMInitiative/ApsimX`/`APSIM.DocsFiles` GitHub primary sources (model header docs in `Models/Sugarcane/Sugarcane.cs`, `Examples/Sugarcane.apsimx`, `Tests/Validation/Sugarcane/Observed/All_Observed.txt`, licence, architecture, validation page) + verified bibliography (McCown 1996 Agric. Syst. 50:255; Holzworth 2014 EMS 62:327 DOI 10.1016/j.envsoft.2014.07.009; Holzworth 2018 EMS 103:43 DOI 10.1016/j.envsoft.2018.02.002; ASA 2022 proceedings; `apsimx` CRAN 2.8.271 DOI 10.32614/CRAN.package.apsimx). Conclusion: APSIM is the right **process reference / synthetic-storyline generator** for our gate-repair needs, **not** a drop-in validator; any use is owner-gated, post-Stage-3; no code or gates changed.

## 2026-12-08 — Thesis Re-Scope (`Research/25_`) + M0 Mechanistic Core + Ledgers

- [x] **Owner decision (2026-12-08): thesis core re-scoped** from stress/anomaly detection to **Physics-Informed Modeling of Sugarcane Growth Dynamics and Crop Condition Using Multi-Sensor Satellite Time Series and Meteorological Data**; recorded in `Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md` (owner-attached spec, verbatim) + new OpenSpec change `openspec/changes/physics-informed-growth-model/` (`README/proposal/design/tasks.md`; Phases 0–9; G3 forbidden; no gate changes).
- [x] **M0 mechanistic core implemented & tested:** `scratch/pissm_growth_core.py` + `scratch/test_pissm_growth_core.py` (NumPy; Beer–Lambert/APAR/RUE/f_T/f_W-interval/f_VPD/biomass recursion; half-max AGDD senescence reparameterisation; hierarchical partial pooling of vigor alpha; bootstrap-t CIs; harvest-first two-stage veto; K-draw ensemble smoothing). **17 pytest passed** (`.scratch/venv`, Python 3.11; equations only — no real-data claims; claim boundary `[design-only]`).
- [x] Ledgers + `AGENTS.md` thesis-topic line synced; APSIM deep-dive (`Research/24_`) and G2 verdict (`Research/23_`) stand unchanged.

## 2026-12-08 — Physics-Informed ET Emulator (PINN) on METRIC ETaDaily (`scratch/pinn_eta.py`)

- [x] **Real-data physics-informed ET emulator trained & evaluated** on 32 fields, 2020–2025 HLS+S1+weather (zarr + Stage-1 tensor + declared Stage-2 S1). Target = METRIC ETaDaily (declared TARGET ONLY in `scratch/etric_target_provenance.json`, never an input; inputs exclude thermal/LST/CWSI/TVDI and all METRIC products). Process prior: `ETa = ET0 * Kc(SAVI) + offset`, Kc clipped [0.1, 1.3] fitted on train folds; gated MLP residual (|r| ≤ 10 mm/day matching ridge capacity); loss penalises ETa < 0 and ETa > 12 mm/day (p99 of METRIC product).
- [x] **Evaluation:** leave-year-out 2025 holdout (n=1984), 12-field LOFO, paired bootstrap CIs, ridge reference on same features. **Results (2025 holdout):** PINN MAE 1.26, R² 0.833 **beats ridge** MAE 1.39, R² 0.805 and **beats Kc prior** MAE 2.03, R² 0.51. Paired ΔMAE vs Kc prior: 0.76 (CI [0.68, 0.85], better_frac 0.68). LOFO: PINN beats prior on all 12 fields (mean MAE 1.31 vs 1.92). S1 ablation: no measurable gain (S1_gain_MAE = −0.021). Claim **[L2] — emulation of a model-derived product; NOT ground-truth ET or stress detection**.
- [x] **Artifacts (git-ignored):** `scratch/results/gapfill/eta_pinn_metrics.json`, `eta_pinn_predictions_2025.csv`, `fig_eta_pinn_scatter.png`, `fig_eta_pinn_baselines.png`. Provenance: git SHA `7847dd7`, `eta_sha256` `7edb78de...`, `s1_sha256` `4cd6ab...`. Tests: `pytest scratch/test_gapfill.py scratch/test_pinn_gapfill.py -q` → **8 passed**.
- [x] State updated in `scratch/results/gapfill/state.json` with `eta_pinn` section (R² 0.833, MAE 1.26, paired Δ vs prior 0.76, CI excludes 0).

## 2026-12-10 — RADIANT Experimental Package Scaffold (partial; no scientific acceptance)

- [x] Prior reusable physics-engine/synthetic-exp work committed separately as `81462d8 feat: add reusable physics engine scaffold and synthetic experiments` on active branch `arena/bc672b1d-pinn` before RADIANT implementation began.
- [x] Created spec-driven OpenSpec change `openspec/changes/radiant-experimental/` and isolated package `scratch/experimental_wcfm/radiant/`; updated `ARCHITECTURE.md` with RAD component and open D14 blocker.
- [x] Added software scaffold: config/data contracts (including `METRIC`/`ETaDaily` exclusion, 7 forcing drivers), NOAA solar geometry, bounded daily state/process, event/contamination heads, independent synthetic software twin, optional PROSAIL/SRF integration, two-gate optical emulator, CPU trainer/checkpoints/manifests, evaluators/bootstrap/conformal helpers, output writer and smoke/preflight CLI.
- [x] Verification: repo `.venv` pytest `scratch/experimental_wcfm/radiant/tests` → **11 passed**; `compileall` passed; twin CLI (`--pixels 4 --days 90 --seed 42`) returned synthetic-only OK; targeted RADIANT static audit → 0 findings; `git diff --check` clean. A one-epoch trainer plumbing smoke passed using a test-only decoder (not a PROSAIL emulator/model result). One non-fatal Torch Transformer mask warning remains.
- [x] Honest status recorded in `openspec/changes/radiant-experimental/implementation-status.md`: R0–R4 partial/not passed; R5/R6 blocked; no real-data metric/improvement. No real data were read. No optical emulator was fitted or unlocked, no long training run performed, and no stress/yield claim made.
- [x] Full repository audit was run: 1 pre-existing HIGH R3 at `scratch/train_residual.py:136`, 14 MEDIUM findings elsewhere. Targeted RADIANT audit is clean; independent physics-auditor review unavailable. Per binding gate, RADIANT implementation remains uncommitted pending owner decisions/review and scientific blockers. Latest commit remains `81462d8`; current RADIANT/doc changes are working-tree modifications only.

## 2026-12-10 — MSAVI2 Observation-Proxy Transfer Experiment

- [x] Added the Qi et al. (1994) MSAVI2 formula to the synthetic fAPAR proxy diagnostic, with bounded-reflectance/radicand checks and evaluator-only latent-fAPAR quartile reports.
- [x] Added unit tests and targeted static physics-integrity CI audit. NumPy workflow [48622990955](https://github.com/Mahdikalantari555/PINN/actions/runs/48622990955) passed all tests, compilation, static audit and CLI smoke checks.
- [x] Eight-fold result: MSAVI2 improved primary-generator RMSE (0.2228 ± 0.0503) versus fixed NDVI (0.3034 ± 0.0196), but independent-twin RMSE worsened (0.3316 ± 0.0411) versus fixed NDVI (0.2724 ± 0.0178); worse in all 8 twin folds. It does not solve operator transfer.
- [x] Decision and claim boundary documented in Research/physics_registry/fapar_observation.md and openspec/changes/synthetic-piml-lab/implementation-status.md. No global fAPAR mapping selected; no real-data validation.

## Soil-specific temporal FVC unmixing diagnostic — 2026-12-10

- Added `scratch/synthetic_piml_lab/soil_unmixing.py`: retrospective per-pixel temporal soil/green endmember extraction and clipped two-endmember least-squares FVC projection.
- Added `scratch/synthetic_piml_lab/tests/test_soil_unmixing.py`: primary-generator recovery, independent-twin transfer-failure regression, cloud-mask oracle upper-bound check, degenerate-endmember and input-validation tests.
- Added evidence dossier `Research/physics_registry/soil_specific_fvc_unmixing.md`; updated `ARCHITECTURE.md`, Synthetic Lab README/status, and CI static-audit scope.
- Initial independent-twin test measured RMSE **0.2220709**, exceeding the preregistered diagnostic threshold 0.12. This failure was preserved as a negative-transfer regression test rather than weakening the threshold. The primary-generator test remains below 0.12.
- CI: [Synthetic PIML Lab CPU run 48625105775](https://github.com/Mahdikalantari555/PINN/actions/runs/48625105775) — **PASS**; full NumPy test suite, compile, simulator and CLI smoke steps completed. The static audit is configured to fail on HIGH findings; this does not replace independent physics-auditor review.
- Claim boundary: synthetic FVC diagnostic only. It is not fAPAR/LAI/biomass, not a real HLS observation operator, not prospective/causal, and not approved for KSC data.

## Synthetic cloud QA interface — 2026-12-10

- Extended `ObservationDataset` with model-facing `cloud_qa_mask` and explicit `clear_observation_mask`; acquisition availability remains separate.
- Added configurable cloud-QA omission/commission rates with an independent RNG stream. Tests confirm rates and invariance of process truth/reflectance when QA error settings change.
- FVC QA comparison uses model-facing imperfect QA and evaluator-only cloud truth strictly as an oracle upper bound.
- NumPy CI [48625395702](https://github.com/Mahdikalantari555/PINN/actions/runs/48625395702) — PASS; PyTorch CPU CI [48625395910](https://github.com/Mahdikalantari555/PINN/actions/runs/48625395910) — PASS.
- Boundary: synthetic cloud QA only; not a simulation of HLS Fmask bit semantics.

## HLS v2.0 Fmask QA decoder — 2026-12-10

- Added `scratch/synthetic_piml_lab/hls_qa.py` and tests for bit positions, AOT decoding, nodata, non-mutually-exclusive flags, water/adjacency policy, and malformed values.
- Added evidence dossier `Research/physics_registry/hls_fmask_qa.md` based on the NASA HLS data-products page and April 2026 HLS v2.0 User Guide §§4.2 and 6.4/Table 9.
- Synthetic PIML Lab CPU workflow [48625666423](https://github.com/Mahdikalantari555/PINN/actions/runs/48625666423) — **PASS**, 90 passed / 2 skipped; compile and all existing CLI smokes passed. Static audit: 0 HIGH, 1 MEDIUM (pre-existing fAPAR evaluator warning), 0 waived.
- Boundary: parser only; no real KSC Zarr QA arrays have been read or validated.
## RADIANT preflight + fail-closed train CLI — 2026-12-10

- [x] Owner authorization recorded (`Research/41_RADIANT_Training_Authorization_2026-12-10.md`): split = group+year disjoint; scope = preflight + fail-closed CLI, no real training until Conditions precedent pass.
- [x] `geo`-env verification: `real-preflight` → `READY_FOR_OWNER_AUTHORIZATION` (hashes of Stage-1 tensor `42e752a4…`, field_timeseries `94766bad…`, farm mask, s1_features verified; no labels read); `twin-smoke --pixels 32 --days 365 --seed 42` → synthetic OK; RADIANT pytest → **39 passed**; targeted physics audit → 0 findings.
- [x] Added fail-closed `radiant train` CLI + 7 tests (`tests/test_cli_train_blocked.py`); end-to-end run exit 2 `BLOCKED` (split manifest / SRF / `u2` contract / wiring), no checkpoint, no metric. Wind unit resolved from payload: `wind_speed_10m_max` km/h ≠ `u2` m/s.
- Boundary: R0–R6 still NOT PASSED; no real-data training or metric; claim stays L1 synthetic. Details in `openspec/changes/radiant-experimental/implementation-status.md`.

### Final verification after HLS QA integration (2026-12-10)

- Latest Synthetic Lab NumPy workflow [48625786988](https://github.com/Mahdikalantari555/PINN/actions/runs/48625786988) — **PASS**, 90 passed / 2 skipped; static audit 0 HIGH, 1 MEDIUM, 0 waived; compile and all CLI smokes passed.
- Latest trainable CPU workflow [48625787081](https://github.com/Mahdikalantari555/PINN/actions/runs/48625787081) — **PASS**; static physics audit, trainable tests, compile, CPU training, cross-crop transfer, paired three-arm falsification and wrong-sign control all passed.
- These workflows establish software integrity only. They do not validate actual HLS QA arrays, FVC accuracy, physical validity, or synthetic-to-real transfer.

## HLS L30/S30 band-role and measurement contract — 2026-12-10

- Added `scratch/synthetic_piml_lab/hls_contract.py` and `Research/physics_registry/hls_band_contract.md`.
- Encodes common NBAR mappings and protects product-specific code collisions (e.g. L30 B05 vs S30 B05; L30 B11 vs S30 B11).
- Separates NBAR surface reflectance, TOA reflectance and L30 TOA brightness temperature; records wavelength ranges, BRDF/bandpass adjustment flags, source scale and fill values.
- NumPy CI [48626743713](https://github.com/Mahdikalantari555/PINN/actions/runs/48626743713) — **PASS**, 94 passed / 2 skipped; compile and all CLI smokes passed. Static audit 0 HIGH, 1 MEDIUM, 0 waived.
- PyTorch CPU CI [48626743653](https://github.com/Mahdikalantari555/PINN/actions/runs/48626743653) — **PASS**; trainable tests, CPU training, cross-crop transfer and both physics falsification smokes passed.
- Boundary: metadata contract and synthetic unit tests only. No actual KSC Zarr aliases, scene metadata, scaling or reflectance arrays were read.

## HLS scene adapter — 2026-12-10

- Added `scratch/synthetic_piml_lab/hls_observation.py`, exported `adapt_hls_scene`, and added `Research/physics_registry/hls_observation_adapter.md`.
- Explicit `raw_int16` vs `scaled` input declaration; no scale guessing or double scaling.
- Semantic common-NBAR stack, fill/non-finite masking, optional Fmask intersection, and separate L30 TOA brightness-temperature channels.
- Does not clip reflectance to [0,1]; reports out-of-range values. Missing QA is explicitly represented as unavailable.
- NumPy CI [48627841753](https://github.com/Mahdikalantari555/PINN/actions/runs/48627841753) — **PASS**, 103 passed / 2 skipped; compile and CLI smokes passed. Static audit: 0 HIGH, 1 MEDIUM (existing fAPAR evaluator warning), 0 waived.
- PyTorch CPU CI [48627841730](https://github.com/Mahdikalantari555/PINN/actions/runs/48627841730) — **PASS**, including CPU training, cross-crop transfer and physics falsification smokes.
- This verifies software behavior on synthetic arrays only. It does not validate actual KSC Zarr band aliases, per-scene metadata, scale/offset, fill values or QA arrays.

## FVC/HLS input compatibility fix — 2026-12-10

- Corrected a real integration bug: FVC previously rejected masked NaN fill values and all negative reflectance, despite the HLS adapter preserving those states.
- Now only valid samples must be finite; masked fill values are allowed, and negative reflectance is retained without clipping.
- Added regression coverage. NumPy CI [48628216337](https://github.com/Mahdikalantari555/PINN/actions/runs/48628216337): **PASS**, 104 passed / 2 skipped; static audit 0 HIGH, 1 MEDIUM, 0 waived.

## HLS-to-FVC integration regression — 2026-12-10

- Added an end-to-end synthetic test from adapted L30 scene arrays through semantic blue/red/narrow-NIR selection into soil-specific FVC estimation.
- Fmask cloud and QA-nodata observations are excluded; masked NaN fills do not leak into valid FVC estimates.
- NumPy CI [48628496923](https://github.com/Mahdikalantari555/PINN/actions/runs/48628496923): **PASS**, 105 passed / 2 skipped; compile and CLI smokes passed. Static audit 0 HIGH, 1 MEDIUM, 0 waived.
- This is an interface regression only. The adapter still requires Stage-0 inspection of actual KSC archive metadata before real-data use.


## 2026-12-11 — Real MPC readiness hardening (branch `codex/real-data-readiness`)

- Added `scratch/local_tools/preflight_local_pipeline.py` and fixture coverage for archive inventory, ROI validity/CRS/IDs, HLS Zarr arrays/grid, Stage-0 fail-closed checks, four weather manifests and source/output safety.
- Added atomic output utilities in `scratch/local_tools/common.py` and applied them to field-series CSVs, pixel cubes, Stage-1 NPZ/QA/manifest, A2 score cubes/diagnostics/manifest, and top-level runner reports.
- Integrated runner now rejects non-empty output directories, checks artifact existence/non-empty size and manifest SHA-256 values, and emits `artifact_inventory.json`.
- Preflight reports conservative estimated peak RAM/output size plus available RAM/free disk; estimate assumptions still require comparison with actual KSC ROI/Zarr and first controlled run.
- Converted weather manifest validation's `SystemExit` into a structured preflight blocker.
- Added OpenSpec `openspec/changes/real-mpc-readiness/`; updated `Research/43_A2_AGDD_DAE_Prototype.md` and `todo.md`.
- CI baseline [48740640435](https://github.com/Mahdikalantari555/PINN/actions/runs/48740640435) passed before the latest hardening pass. Latest hardening changes still require a fresh green CI run.
- No real MPC archive was accessed; no A2 scientific validation or readiness claim is made.


- Follow-up hardening: preflight now validates Zarr optical band counts, data/Fmask dimensional agreement, Fmask grid alignment, and strictly increasing unique per-sensor acquisition dates. Resource estimates use the conservative L30+S30 union-date upper bound.
- The complete atomic-output/artifact-inventory/resource-estimate pass passed CPU CI [48742212274](https://github.com/Mahdikalantari555/PINN/actions/runs/48742212274): Synthetic Lab 112 passed / 2 skipped; Stage-0 25 passed / 1 skipped; Stage-1/runner 72 passed; preflight 15 passed; compile and CPU smoke passed.
- Additional Zarr time-axis/Fmask-grid tests were committed after that run; a final CI pass for the latest branch head remains required.

- Final latest-head CI [48742539184](https://github.com/Mahdikalantari555/PINN/actions/runs/48742539184) passed: 112 Synthetic Lab (+2 skipped), 25 Stage-0 (+1 skipped), 72 Stage-1/runner, 17 preflight; compile and all CPU smoke steps passed. Includes strict Zarr time-axis uniqueness and Fmask-grid regression tests.


## 2026-12-12 — CPGNet model core and synthetic laboratory (software status only)

- [x] Add sensor-aware masked encoder, interval-aware GRU state transition, latent proxy state, continuous phenology head and anomaly ranking output under `cpgnet/`.
- [x] Add candidate differentiable RUE/APAR kernel with mandatory explicit units, parameter bounds, reference note and fixed proxy conversion scale. **Not approved for real MPC training.**
- [x] Separate prior prediction from current-observation assimilation; anomaly innovation is computed prequentially before updating the hidden state.
- [x] Add missing observation/forcing masks, sensor IDs, cycle-free / cycle-aware / cycle-dependent comparator modes and independent NumPy synthetic generator.
- [x] Add CPU tests and synthetic comparison harness; local verification in the implementation container: 17 passed, compileall passed, CPU smoke benchmark finite.
- [x] Record five-seed exploratory comparison and scientific limitations in `Research/44_CPGNet_Implementation_Report.md`.
- **Not completed:** MPC archive adapter, real archive execution, physics-kernel approval, uncertainty/parameter recovery, cross-crop validation. No real-data or stress-accuracy claim is supported.

- [x] Add C1–C5 runtime physics-contract tests and prequential current-observation non-leakage tests; local suite now 19 passed.
- [x] Add CPGNet component table, process equation/units, data flow and open defect register to ARCHITECTURE.md.
- [x] Expand RUE/APAR registry with inspected FAO WaPOR, NASA MOD17 ATBD and independent RSE review evidence; explicitly retain unapproved status.

- [x] GitHub Actions CPGNet CPU workflow passed (run 48879644353): 19 pytest tests, static physics audit across 7 files with 0 findings, synthetic smoke finite (loss 0.37462 to 0.29884, 6,239 parameters, 0.222 s).

- [x] Add array-level HLS/S1 sequence adapter with irregular-date alignment, same-day modality ordering, forcing applied once per date, missing-forcing masks and pixel-chunk support; 4 adapter tests included (23 total local tests).

- [x] Final CPGNet CI after array-level HLS/S1 adapter: run 48880229059 passed 23 tests, static audit 0 findings across 8 Python files, and CPU synthetic smoke (6,239 params, finite outputs).

- [x] Add read-only HLS L30/S30 Zarr group pixel extractor: QA masks, ROI pixel selection, common spectral indices, optional S30 red-edge, same-day fusion and strict scaled-reflectance contract. Synthetic fixture tests included; actual archive remains unverified.

- [x] Add HLS L30/S30 Zarr group extractor with QA/ROI masks, per-pixel spectral indices, same-day sensor fusion and strict scaled-reflectance input contract; CI run 48880666857 passed 26 tests and static audit found 0 findings across 9 files.

- [x] Add Sentinel-1 RTC VV/VH linear Gamma-nought array adapter with explicit units/scale/offset/NoData, quality mask and dB/ratio features; same-grid integration test added.

- [x] Final CPGNet HLS/S1 adapter CI: run 48881040364 passed 30 tests; static audit 0 findings across 10 Python files; CPU smoke loss 0.37462 -> 0.29884, 6,239 parameters, 0.294 s.

## RADIANT repair checkpoint — 2026-12-12

- Implemented H1 magnitude-gated gradient sign criterion (|reference derivative| >= 1e-3) with explicit eligible/excluded counts; other gate thresholds are unchanged.
- Corrected HLS Fmask semantics and fail-closed checks for S30 SZA, raster CRS/transform/dimensions, explicit group IDs, weather provenance, and same-day duplicate handling.
- Corrected S30 shared NIR from broad B08 to narrow B8A (nir08a) in tokenization and field time-series extraction.
- Added per-platform MTL IDs, five-platform decoder routing, shared-six-band SRF selection, gated checkpoint export/loader, and real-training guard requiring all five passing platform decoders.
- Corrected Stage-1 wind request to daily 10 m mean in m/s and FAO-56 u2 derivation.
- Added non-authorized RadiantSplit draft and leakage-safe calendar/persistence baselines.
- CI on the preceding implementation tree: RADIANT 76 tests passed, package and R0/sign-summary runner compile passed, synthetic twin smoke passed, independent scalar-ledger audit passed; Stage-1 contract tests passed (24 tests).
- Still pending: real SRF R0 v3 rerun, actual 32-field weather re-fetch, real MPC archive confirmation, low-LAI soil-identifiability validation, actual five-sensor sign-summary outputs, independent physics re-audit, and locked real-data split.


## Current code-level audit closure — 2026-12-12

- H1/H2/M4 code repairs implemented and covered by tests.
- M1: bounded per-pixel soil brightness [0.5, 2.0] with prior (mean 1.0, scale 0.35); real identifiability still pending.
- M2: git SHA, status hash, diff/untracked-content hash recorded; real runs reject dirty trees.
- M3: architecture, physics registry, TODO and completion ledger reconciled; original audit is clearly marked historical NOT READY.
- M5: per-sensor R0 reports and five-sensor sign-summary script preserve the approved 1e-3 threshold and eligible/excluded counts; real report JSON pending R0 v3.
- M6: C5 test covers both disjoint and overlapping group-key cases.
- Real training remains blocked pending R0 v3, actual weather re-fetch, archive confirmation, real split lock and independent re-audit.


## RADIANT training-readiness review — 2026-12-12

- R0 v3 on five sensors at unchanged thresholds: all gates pass (max band RMSE 0.0041–0.0047, correlation 0.9992, relMAE ≤ 0.0093, magnitude-gated sign 0.971–0.972); `ALL_FIVE_SENSOR_SIGN_GATES_PASSED`. NBAR-submanifold check passes for all five with a thin sign margin (0.951–0.958). Evidence and caveats in `Research/physics_registry/radiant_hls_observation_v1.md`.
- Corrected 32-field weather archive fetched and verified (u2 contract PASS); ET0 cross-checked against FAO-56 Eq. 6 on 32 of 32 fields under a rule fixed before the run (PASS); Stage-1 tensor rebuilt; earlier archive untouched (270 of 270 files identical).
- Split embargo measured on complete polygons: 250 m fails on the owner's blocks (24 of 371 pairs, minimum 8.92 m); proposals for a 1.0 m non-touching rule (32 farms) and for 250 m with six buffer farms (26 farms). Still a proposal: `owner_authorized=false`, `locked=false`. Spatial dependence diagnostic shows dependence that is not organised by distance.
- **Defects found and fixed:** masked-observation loss compared zeros with the observation since `c401061` and a hidden token's reflectance reached the contamination head (RAD-10, RAD-11); gate-passed decoders were trainable (RAD-12); whole scenes were rejected for sparse out-of-range SWIR pixels (RAD-13); stale nested flags in R0 reports (RAD-16). Model version `radiant-0.2-experimental`.
- Real-training wiring (`radiant/real_data.py`, `run_real_training.py`), matched-baseline harness (`radiant/matched_eval.py`, `run_matched_baselines.py`), explicit owner lock step (`lock_split_proposal.py`), evidence hash check (`verify_evidence_hashes.py`: 40 of 40) and the identifiability and decoder-family diagnostics are implemented and tested.
- Internal audits: static physics rules applied to every touched RADIANT file (no open finding), scalar-ledger audit PASS, 205 tests (113 RADIANT package, 80 aux and Stage-1, 12 FAO-56): 200 pass in a clean checkout and 5 are skipped there because they read the owner-local SRF files.
- **Independent physics-auditor review (2026-12-12, commit `1101853`): NOT READY.** 2 HIGH, 6 MEDIUM, 14 LOW. Report: `Research/physics_registry/radiant_auditor_review_2026-12-12.md`, committed unchanged. Blocking findings are open: RA-H1 the objective is NaN on every real chunk; RA-H2 band masking can strip every band of a token and the context is then refused; RA-M1 the run manifest lacks learning rate, patience, epoch limit, command line, input paths and peak memory (ARCHITECTURE RAD-20…RAD-22). Per owner instruction they were recorded, not fixed, in this change.
- Review of the final diff before the pull request found and fixed three more defects: six tests read the owner-local SRF files and failed in a clean checkout (RAD-17); the resume checkpoint could pair a newer best value with older best weights (RAD-18); a scored checkpoint was not bound to the locked split (RAD-19). These commits (`ccd6a21`, `877392d`, `8403c11`) are outside the auditor's verdict.
- **Not done, by design:** no real-data training, no baseline or model score on any held-out partition. Both require the owner's explicit lock of the split and, after the auditor's findings RA-H1, RA-H2 and RA-M1 are fixed, a fresh READY TO TRAIN verdict.


## RADIANT auditor-blocker remediation (2026-12-12; PR #14)

- Implemented RA-H1: sanitize masked optical and SAR targets before likelihood arithmetic; make `_masked_mean` safe for NaN sentinels at zero weight. Regression tests cover `radiant_objective` and `_batch_loss` with invalid-token NaNs.
- Implemented RA-H2: band masking is per-token and never removes the final valid optical band. Regression test checks 100 deterministic seeds.
- Implemented RA-M1: persist learning rate, patience, epoch limit, command line, resolved input paths, thread count and peak RSS in `run_manifest.json`.
- GitHub Actions run 48968777303 passed: RADIANT 117 passed; aux/Stage-1 75 passed and 5 skipped (owner-local SRF assets); FAO-56 12 passed; compile, synthetic twin smoke and internal scalar-ledger audit passed.
- Owner selected Variant B (32 farms, 1.0 m non-touching rule) based on separate physical farm boundaries and distinct growth timing. This is selection only: the proposal remains `owner_authorized=false`, `locked=false`; boundary-pair reflectance was not inspected.
- No real-data training or baseline scoring was run. Fresh independent physics-auditor review and real-shaped all-chunk loss smoke remain mandatory.
