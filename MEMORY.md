# MEMORY.md — PINN Research Workspace Memory
**Latest 2026-12-10 RADIANT authorization + fail-closed train CLI:** Owner recorded authorization `Research/41_RADIANT_Training_Authorization_2026-12-10.md` (split = group+year disjoint — pixel-only same-field split rejected as at most L1 in-model) and chose fail-closed CLI scope: no real training until Conditions precedent (R0 SRF/emulator, u2 dossier — Stage-1 wind verified as `wind_speed_10m_max` km/h ≠ u2 m/s, SAR incidence from MTL, locked split, same-harness baselines, independent `physics-auditor` READY TO TRAIN) are met. Added `radiant train` gate-check CLI (exit 2 BLOCKED, no checkpoint/metric), fixed preflight MD status line, 7 new tests. Verified in `geo`: 39 pytest passed, twin-smoke (32×365) OK, targeted physics audit 0 findings, real-preflight `READY_FOR_OWNER_AUTHORIZATION` (preflight only, not training approval). R0–R6 remain NOT PASSED; claim today stays L1 synthetic; no real-data metric exists.

**Latest 2026-12-10 water/stock conservation patch:** On `main`, irrigation events are now a 25 mm input flux included in the root-zone water budget (instead of a post-step theta increment); residual discrepancy corrections are masked away from standing biomass, root-zone water and residue stocks. Added regression tests for irrigation water balance and stock invariance; not executed in this GitHub-only session. R1 remains NOT PASSED; irrigation amount and harvest/residue fractions remain provisional. Commits: `5b7e5b0`, `9fdc689`, `3c866bd`, `1d3582b`.


**Latest 2026-12-10 causal-training audit:** On `main`, removed terminal `future` masking from trainer sampling because the model rollout still receives realized daily weather; renamed the held-out acquisition loss/weight to `masked_observation` / `masked_observation_weight`, so it is not misrepresented as forecast skill. Added tests for allowed training masks and objective naming; tests remain unexecuted in this GitHub-only session. Event detection remains experimental: event sparsity is not event supervision, and planting/unknown have no process jump. R2 remains NOT PASSED. Recent commits: `4bddcb3`, `181dc14`, `47291a3`, `5a02a94`, `a899d6f`, `bc78ec0`, `f7adda0`, `b17c088`, `eedbf25`, `e1ee236`, `1f2129f`.



**Latest 2026-12-10 follow-up:** Added CPU GitHub Actions workflow `.github/workflows/radiant-cpu-tests.yml` for RADIANT pytest, compileall and twin smoke; GitHub currently shows no workflow run for the latest push, so tests remain unverified. RADIANT senescence now transfers live biomass into the simplified dead/brown pool; first-order decay is explicit. The residual head is now conditioned on the evolving physical state, daily weather and encoder context instead of a zero placeholder; a regression test was added, but no runtime execution has occurred. Continuous and event mass-balance diagnostics plus tests were added. Attached senescent tissue and surface trash remain aggregated, and pool caps can still break closure. Canopy-removal and residue-return fractions are explicit bounded config parameters; defaults are provisional, not crop-calibrated. APSIM-Sugarcane tracks separate leaf/cabbage/stem/root/sucrose and residue pools, so the current aggregate-biomass transfer is only bookkeeping, not a crop-specific harvest model. Root-zone actual ET is capped by available water above the 0.02 lower bound after infiltration, with a continuous-step water-balance diagnostic. The duplicate residual penalty previously called both dynamics and residual is removed; dynamics_weight must remain zero until an independent process-closure loss exists. Regression tests were added but **not executed** in this GitHub-only session. R1/R2 remain NOT PASSED; R1.3 remains NOT PASSED. Research rationale: Research/physics_registry/radiant_event_biomass_evidence.md. Do not claim scientific acceptance or READY TO TRAIN.






**Last updated:** 2026-12-10 (RADIANT experimental package scaffold; gates blocked)

**2026-12-10 RADIANT experimental change:** Prior implementation was committed separately as `81462d8` on `arena/bc672b1d-pinn`; OpenSpec change `openspec/changes/radiant-experimental/` now contains RADIANT requirements/design/tasks/status and code is isolated under `scratch/experimental_wcfm/radiant/`. Implemented bounded daily process/model, independent synthetic software twin, 7-variable token/weather contract, optional PROSAIL oracle + gated emulator, mask/objective/trainer/output/evaluation/conformal scaffolding. Verified **11 pytest passed** in repository `.venv`, compileall, twin CLI smoke, and a targeted integrity audit with 0 findings. A one-epoch plumbing smoke used a test-only decoder (not an emulator). Full repository audit still finds 1 pre-existing HIGH `R3` in `scratch/train_residual.py:136` plus 14 MEDIUM findings; these are outside this change. **R0–R4 are partial/not passed; R5/R6 blocked; no real-data holdout improvement exists.** No official HLS SRFs, archive authorization/provenance, spatial block/embargo, numeric owner thresholds, independent physics-auditor verdict or Stage-3 labels. The experimental RADIANT package is now present on `main`; subsequent event, water-balance and loss-accounting corrections are recorded in the latest follow-up above. R0–R4 remain partial/not passed and R5/R6 blocked; no real-data holdout improvement exists. See `openspec/changes/radiant-experimental/implementation-status.md` and `ARCHITECTURE.md` RAD/D14.

**2026-12-09 physics-integrity gate:** review found `train_real_pinn.py` defects (target y inside APAR, f_W/f_VPD/s_vig = 1, [0,1] state vs g m⁻² d⁻¹ RHS on a row-index clock, learnable physics gain, encoder blind to observations, eval on training data) and `train_residual.py` physics dead (`loss = rec`). Added binding gate (AGENTS.md), `scratch/audit/` (R1–R8 static, C1–C5 runtime, 9 tests), `skills/physics-integrity-audit/`, `agents/physics-auditor.md`, living `ARCHITECTURE.md` (defect register D1–D13), `Research/34_` fix plan F0–F10. **No retraining of RP until F1–F5 close and the auditor says READY TO TRAIN.** Research/33 opportunities 2–5 added.

**2026-12-12 gap-fill experiment (scratch-only, [L2 relative]):** E1 calendar baseline MAE 0.01916 (scratch/results/gapfill/metrics.json). **E3 complete — HGB+S1 beats calendar**: MAE 0.01465 vs 0.01916, paired Δ=+0.0045 (CI [0.0039, 0.0052], better_frac 0.584). ≤15d gap: HGB MAE 0.0145 vs cal 0.0190 (significant); 16-30d: HGB 0.0242 vs cal 0.0259 (CI includes 0). Ridge+S1 worse (MAE 0.0215). LOFO ridge+S1 MAE 0.0218 ± 0.0019. **First learned model to beat simple calendar interpolation baseline.** Claim [L2 relative]. **E4 complete — PINN ETaDaily emulator beats ridge**: MAE 1.26 vs 1.39, R² 0.833 vs 0.805 and beats Kc prior MAE 2.03, R² 0.51. Paired Δ vs prior 0.76 (CI [0.68, 0.85]). LOFO: PINN beats prior on all 12 fields (mean 1.31 vs 1.92). S1 adds no gain. Claim [L2 relative — emulation of model product]. **E5 complete — GDD monotonic prior NEGATIVE**: isotonic AGDD MAE 0.210 (R² -0.62); ridge monotone MAE 0.383 (R² -3.54); HGB+iso feature MAE 0.0204 (vs cal 0.0192, Δ=-0.0012, CI [-0.00167, -0.00079], better_frac 0.48). LOFO: isotonic MAE 0.202 vs cal 0.025. The monotonic NDVI-AGDD prior is misspecified due to senescence/harvest/inter-field variability. **Honest negative result; no threshold lowered.** All gap-fill experiments complete. Artifacts: `e3_s1_integration_metrics.json`, `fig_e3_s1_by_gap.png`, `fig_e3_s1_paired_delta.png`, `eta_pinn_metrics.json`, `eta_pinn_predictions_2025.csv`, `fig_eta_pinn_scatter.png`, `fig_eta_pinn_baselines.png`, `e5_physics_prior_metrics.json`, `fig_e5_prior_by_gap.png`, `fig_e5_prior_paired_delta.png`, updated `state.json`.

**2026-12-08 re-scope update:** The **owner's thesis core changed** from early-warning anomaly detection to **Physics-Informed Modeling of Sugarcane Growth Dynamics and Crop Condition Using Multi-Sensor Satellite Time Series and Meteorological Data** (owner message 2026-12-08). Recorded verbatim in `Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md` + new OpenSpec change `openspec/changes/physics-informed-growth-model/` (Phases 0–9). M0 mechanistic core implemented & **17 pytest passed** (`scratch/pissm_growth_core.py`, NumPy, equations only). The 2026-12-08 `G2` verdict (`Research/23_`: `PISSM-Full` not admitted; fallback `DOY/AGDD + OU → A2`; thresholds untouched; L2 ceiling; `G3` forbidden) **stands unchanged** — the re-scope is forward-looking; any real-data evaluation of the new core requires an owner-signed new/amended pre-registration (Phase 8). APSIM stays a process *reference/generator* only (`Research/24_`). Claims remain L2; no production code exists or is authorised.
**Active Branch / Scope:** `PINN` research & gated experimentation (`Khuzestan` sugarcane, 32-field HLS subset). Maximum scientific claim ceiling: **L2** until `Stage 3` field records exist.

**2026-12-07 update:** Local zarr `§A` QC complete (read-only; `Research/16_`, `cycles/local_zarr_qc.py` + pytest smoke). OpenSpec 1.1 sibling cross-check documented (`Research/17_`). Stage-1 weather plan recorded (`Research/18_`); Stage-1 weather **fetched + verified** for all 32 fields (`Research/22_`, batched, 16 pytest passed; outputs git-ignored, not committed). Open-questions register created (`Research/19_`; Q1–Q5 tentative). **Owner granted `G1` Option A on 2026-12-07 — recorded in `Research/20_G1_Authorization_2026-12-07.md` (`D2–D8` + Stage-1 fetch authorized read-only; `G2` not evaluated; `G3` still forbidden).** Preliminary synthetic PISSM prototype + minimal visual outputs in `scratch/` (`[design-only]`). Local workstation tooling written in `scratch/local_tools/` (read-only; git-ignored outputs); guardrails softened to Light/Heavy (`AGENTS.md`). **Four OpenSpec slices proposed (`stage1-tensor-after-fetch`, `cycle-reset-segmentation`, `pissm-full-state-space`, `d2-d8-g2-report`); changes 2–3 implemented synthetic-first in `scratch/cycle_reset.py` + `scratch/pissm_full.py`; change 1 **implemented**: 32-field tensor built from verified manifests (`scratch/local_tools/stage1_tensor.py`; 961 arrays, boundary `2025-10-01T00:00`, `s_prior=NaN`); change 4 **harness implemented + smoke-verified**: `scratch/d2_d8_harness.py` + `scratch/report_g2.py` + `scratch/fast_integrator.py` (Numba JIT parity ≤1e-12), D2–D8/G4/G5/AC-16, frozen thresholds only, no self-verdict; **full 32-field run is owner-executed** (exact command in `todo.md` Priority 2). Suite: **35 pytest passed** (RuntimeWarning-as-error). Smoke gates: D2/D4/D6/AC16 machine-PASS(owner to ratify); D3/D5-G4/D7-D8 FAIL — reported honestly, no thresholds lowered. `Research/21_` superseded by the 2026-12-08 re-run (see below).**

**2026-12-08 update:** After commit `82f3367` (FAO-56 forcing, student-t IRLS, per-cycle rebase, harvest-masked D5), the **full 32-field D2–D8 harness was re-run** in the `geo` env (47 pytest passed; 41.31 s; git HEAD `82f3367` plus three small working-tree fixes: conditional `s_prior`/forcing wording in `report_g2.py`, `finite_ci_count` as int, `rho_raw_pairs` for honest FAIL attribution + AC-20 AUPRC-saturation caveat). Fresh `Research/21_G2_Feasibility_Report.md` and `scratch/results/local_run/d2_d8/d2_d8_evidence.json` now supersede the 2026-12-07 (`61fea6e`) report. Machine gates: **D2 FAIL** (ident max|ρ|=0.930, driven by γ_sen–φ_sen not κ–α), **D3 FAIL** (coverage 1.000), **D5/G4 FAIL** (FAR 0.595 masked / 0.601 unmasked), **D7/D8 FAIL** (ΔAUPRC −0.138, Δdelay +12.92 d), **G5 FAIL**; D4/D6/AC-16 PASS(owner to ratify). Thresholds untouched; L2 ceiling; **G2 owner decision recorded 2026-12-08 (`Research/23_G2_Owner_Decision_2026-12-08.md`): `PISSM-Full` NOT ADMITTED; frozen fallback `DOY/AGDD + OU → A2` applies; all FAIL gates rejected; D4/D6/AC-16 ratified as machine comparisons only; `G3` still FORBIDDEN.** Fixes and regenerated report are committed on `main` with this re-run change. **APSIM deep-dive recorded in `Research/24_APSIM_Deep_Dive.md`** (2026-12-08; process reference / synthetic-storyline generator only; any use owner-gated and post-Stage-3; no code/gates touched).

---

## 1. Thesis Vision & Core Direction (Owner-Approved 2026-12-06)

- **Core Model Family:** CPU-light **Physics-Informed State-Space Model (`PISSM`)** — continuous-time 3-state pixel dynamics `(B_{p,t}, φ_{p,t}, s_{p,t})` + bounded causal cycle vigor `α_{f,c} ∈ [0.65, 1.35]` (`Research/14_`).
- **Explicitly Rejected Naming/Approaches:**
  - Never use discrete **"Regime-Switching" (`رژیم سوئیچینگ`)** framing; use continuous dynamics + physical `SWIR` harvest/reset impulse instead.
  - Never require **`LAI`**, **`METRIC`** as input, or **Landsat C2 L2 `ST_B10`** (stay strictly on MPC HLS).
  - Never enforce rigid `≥ 2` consecutive pass rules over irregular cloud gaps; allow valid **1-date transient water stress** via Dual-Filter (`Huber/Student-t` tracking + unweighted directional `CST_stress` + `SPRT/CUSUM` + cold-cloud veto).
  - Never include **`EnKF`** comparison inside supervisor-facing materials (`EnKF-FAO56` stays recorded solely as an internal `Stage 1` research comparator in `Research/14_` & `15_`).
  - Never separate causal stress types (`water` vs `salinity`) in this phase; output pixel- and field-level `anomaly_score` (`median`, `q85`, `affected_area_frac`) + `Early Warning` risk alongside timelines.

---

## 2. Staged Data Contract (`AGENTS.md`)

| Stage | Source & Status | Enabled Capabilities |
|---|---|---|
| **Stage 0** *(verified)* | `hls_farms_subset_2020_2025.zarr` (`L30` 315, `S30` 317, `57` dual dates, `lwir11` TOA BT `284.36–329.47 K`, `112–141` **2-px** eroded px/field; 1-px `≈200`); direct QC `Research/16_` | Optical `SAVI/EVI2/NDMI`, `S30 NDRE`, `G5`-gated `L30 ΔT`, Dual-Filter `CST+SPRT`, two-level spatial readout (`≥ 2/8` coherence), `causal_nowcast_early` |
| **Stage 1** *(fetched 2026-12-07, `Research/22_`)* | `Open-Meteo Historical Weather` (`era5` 7 daily vars; `era5_land` 3 temp vars; `ecmwf_ifs` 5 vars; `2020-01-01 → 2025-12-31`) + **`Previous Runs` (`ecmwf_ifs`, 7 vars × 1–7 d leads, only `2025-10-01T00:00 → 2025-12-31T23:00`; earlier dates `absent`)** + live Forecast API | `AGDD` (`9/32/45°C`), `f_T`, `FAO-56` `s_prior`, `causal_nowcast_early` (`2020–2025`), leak-free `true_forecast_risk` (`2025-10-01+` only; earlier = `absent`/`nowcast`), optional `IMW LST → CWSI_LST` (`no METRIC`) |
| **Stage 2** *(declared)* | `Sentinel-1 GRD` (`VV`, `VH`, `VH/VV`) strictly per-orbit | Sub-canopy waterlogging / moisture shifts across cloud gaps |
| **Stage 3** *(absent)* | Field harvest, irrigation, `ECe`, biomass/yield logs | Unlocks `L3/L4` ground-truth validation (keeps ceiling at `L2` until acquired) |

---

## 3. Frozen Pre-Registration & Gate Status (`G0` Approved 2026-12-06)

- **Gate Status (`openspec/changes/pinn-identifiability-first-gates/`):**
  - **`G0` (Specification & Pre-registration):** **APPROVED by Owner (2026-12-06)** — `26 / 40` OpenSpec tasks done (`§1.2–1.5`, `§2`, `§3`, `§4`, `§5.1–5.2` with G1 grant recorded in `Research/20_`); `G1` granted 2026-12-07, `G2` not evaluated, `G3` forbidden.
  - **`G1` (Diagnostic Execution on Local `zarr`):** **GRANTED by Owner (2026-12-07, Option A)** — recorded in `Research/20_G1_Authorization_2026-12-07.md`; Stage-1 weather fetch **DONE** (`Research/22_`); tensor **DONE** (`scratch/results/local_run/stage1_tensor/`); D2–D8 harness **DONE + smoke-verified**, full run **re-executed 2026-12-08** with current FAO-56/calibration code (fresh `Research/21_`); `G2` not evaluated (owner decision pending).
  - **`G2` (Feasibility):** **DECIDED 2026-12-08 — `PISSM-Full` not admitted** (`Research/23_`); fallback `DOY/AGDD + OU → A2`. **`G3` (Production Implementation):** **FORBIDDEN**.
- **Owner-Locked Thresholds (`Research/15_` §1):**
  - `FAR ≤ 5%` (alert budget `≤ 2.0 / field-season`); `D2 |ρ| ≤ 0.90`; `D3` relative bias `≤ 15%` & `95% CI` coverage `[88%, 98%]`; `D4` saturation `≤ 25%`; `D6` cross-sensor `L30/S30` `r ≥ 0.85`; `AC-20 / D8` vs `A2`: `ΔAUPRC ≥ +0.03` or `Δdelay ≤ −5 d`; `c(t) ≥ 15` valid fields; `Δt > 45 d` flagged `unassessable_gap`; `AC-16` causal tolerance `ε = 1e−6`; `LOFO + LOYO (±30 d buffer)` with paired `L30/S30` holdout; `G5` thermal admission (`ΔAUPRC ≥ 0` + `≥ 5%` MDM or `≤ −2 d` lead); harvest reset (`ΔSAVI + SWIR/NDTI + φ_min + pending 2-date / ≥ 35% swath`); `τ_c` fallback (`DOY/AGDD + OU → A2`).

---

## 4. Key Deliverables & Workspace Map

- **`Papers/supervisor_consultation.html`:** Concise 16-slide Persian RTL deck tailored for busy supervisor (zero repo internals, zero `EnKF`, no lecturing boxes, clear explanation of State-Space + Physics-Informed, complete bibliography, interactive feedback + TXT export).
- **`Research/12_Early_Warning_Proposal.md`:** Staged Early Warning design (`causal_nowcast_early` vs `true_forecast_risk`, pre-visual thermal/SWIR/Red-Edge, optional `IMW`).
- **`Research/13_External_Search_Literature_Log.md`:** Verified external search references with URLs/DOIs (incl. §5 continuous-time SDEs, crop-clock EnKF, Dual-Filter `CST+SPRT`).
- **`Research/14_PISSM_Mathematical_Formulation.md`:** Frozen continuous-time 3-state equations, `D1` table, vectorized NumPy + bounded `ProcessPoolExecutor` (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) blueprint, `EnKF` internal comparator note.
- **`Research/15_Evaluation_Protocol_And_Preregistration.md`:** Locked thresholds, `R1–R7/F1–F5/C1–C5` & `cycles/provenance.json` audit, analytical `D1` scale-invariance proof, pixel/zonal schema, and `LOFO/LOYO` evaluation protocol.
- **`Research/16_Local_Zarr_QC_Report.md` + `cycles/local_zarr_qc.py`:** Reproducible read-only QC; measured fmask (L30 water 0%, S30 0.32%; snow both), monthly BT `289–312 K`, 57 dual dates (shared-band `r = 0.97–0.99`, S30 slightly lower reflectance), `L30 Δt>45 d` frac `0.64%` / S30 `0%`, `valid_frac` all `1.000` after erosion. pytest smoke passes.
- **`Research/17_OpenSpec11_Sibling_CrossCheck.md`:** 7 agreements kept/strengthened; 8 deprecated assumptions that must not transfer (exact cycles/`t_start`, 7 fitted RUE params, physical-NDVI output, daily-integrated dynamics, DOY/GDD-primary baseline, fixed E1–E5, fixed 1450 °C·d senescence). No cross-repo edit.
- **`Research/18_Stage1_Weather_Fetch_Plan_and_G1_Request.md`:** Provenance-first Stage-1 fetch plan + read-only `D2–D8` G1 authorization request; no data fetched, G1 pending at time of writing.
- **`Research/22_Stage1_Weather_Fetch_Report.md` (2026-12-07):** Stage-1 weather **fetched and verified for all 32 fields** under G1. Four Open-Meteo passes: `archive_era5` (7 daily vars), `archive_era5_land` (3 temp vars), `archive_ecmwf_ifs` (5 vars), `previous_runs_ecmwf_ifs` (7×7 lead vars, covered window `2025-10-01T00:00`→`2025-12-31T23:00`; earlier dates `absent`). Doc-verified model id `ecmwf_ifs` (legacy `ecmwf_ifs_hres` → HTTP 400) and `wind_speed_10m*`; batched 8 locations/request with 429/timeout retry. 32/32 field JSONs + manifests + sha256 per pass, 4 batch manifests; pytest **16 passed**. Committed on `fix/weather-fetch-model-id` (`53f6d7d`, `4e71443`) and merged to `main` (`9b3f670`, pushed 2026-12-07); weather outputs git-ignored, **never committed**. Claim ceiling **L2**; `G2` not evaluated, `G3` forbidden. **Do not re-fetch.**
- **`Research/19_Open_Questions_Tentative.md`:** Living OPEN register (Q1–Q5 tentative owner answers 2026-12-07, Q6–Q8 open); revisable, never frozen.
- **`scratch/local_tools/stage1_tensor.py` (2026-12-07):** Fail-closed tensor builder — verifies 4 fetch manifests (sha256/coverage/units, 32/32), Keating `f_T(9/32/45)` + AGDD `clip(T−9,0,36)`, 57 dual L30/S30 collapse with source tags, structural `causal_nowcast_early`/`true_forecast_risk` split at verified `2025-10-01T00:00`, `s_prior=NaN`. Outputs `tensor.npz` (32 fields, 961 arrays) + `tensor_manifest.json` + `tensor_qa.md` under git-ignored `scratch/results/local_run/stage1_tensor/`. 4 new pytest tests (27 total, warnings-as-errors clean). `[Stage-1 inputs — L2 ceiling]`, not G2.
- **`scratch/`:** Preliminary synthetic PISSM prototype (`pissm_scratch.py` + pytest, 5 passed) — AC-16 passes, synthetic kappa bias −10.5%, FAR 8.1% on controls; `[design-only]`, not G1, local-ready after G1.
- **`todo.md` & `done.md`:** `todo.md` holds **only future/pending tasks**; completed items move to `done.md` with date and artifact path.
- **`AGENTS.md`:** Binding truthfulness, staged contract, `Ponytail` discipline, smart CPU/agent parallelism, and `MEMORY.md` / `done.md` / `todo.md` maintenance rules.

---

## 5. Known Traps & Hardware Limits

- **Hardware (`i7-12700H`, 23 GiB RAM, CPU-only):** Vectorize NumPy first; cap `ProcessPoolExecutor` workers (`≤ 6–8`) with `OMP/OPENBLAS/MKL_NUM_THREADS=1`; stream chunked zarr slices.
- **Sandbox vs Local Workstation:** `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`, `../thesis_implementation/`, and `../thesis_research/memory/` reside on the owner's local machine (not mounted in this cloud sandbox).
- **Data Traps:** `lwir11` is TOA BT (not LST); `cycles/` boundaries are unvalidated; 57 `L30/S30` dual dates must collapse without double-counting; all 32 fields are contiguous in one estate (`LOFO` geographic independence limit).
- **QC-confirmed facts (`Research/16_`, 2026-12-07):** fmask stored as **uint8** (provenance.json said float32 — corrected); `L30` water bit absent, `S30` water `0.32%`, snow in both; `2-px` erosion `112–141` px/field (1-px `≈172–205`); shared-band dual-sensor `r = 0.97–0.99` with S30 slightly lower reflectance; `L30` max gap `57 d` (`Δt>45 d` frac `0.64%`), S30 max `35 d` (`0%`).


## 2026-12-10 — Curated skills and first RADIANT repair slice
- Added curated research/engineering skills under `skills/`: remote sensing, geospatial analysis, scientific computing/data management, ML for science, reproducibility, experiment design, benchmark selection, reproducibility audit, and fast-anything. Upstream license texts and routing guide included. No package dependencies installed.
- Implemented structural soil-water parameter ordering in RADIANT: `theta_wp < theta_fc` is now guaranteed by conditional parameterization. Evidence dossier: `Research/physics_registry/radiant_soil_water_params.md`.
- Added a fail-closed true-forecast contract: future weather now requires explicit forecast-source metadata and per-day issue-time metadata; unknown-vintage/reanalysis forcing is rejected.
- Commits: `289d0b6` (skills), `298c47c` (soil-water ordering), `b3d9210` (forecast-vintage guard).
- Validation status: tests were added but not executed in the owner's geo environment; no GitHub Actions workflow is configured. Do not mark the repair OpenSpec tasks complete or run training until local tests, static physics audit, and independent physics-auditor review pass.

## 2026-12-11 — Git commit and push policy

Adopted owner preference: use **atomic, logically grouped commits** rather than committing every small edit or bundling unrelated work into one oversized commit.

- Group implementation with the tests that validate it when they form one coherent unit.
- Split independent capabilities, refactors, documentation, and fixes into separate focused commits.
- Before each commit, inspect the complete diff, check for unrelated/user-owned changes, run relevant tests and checks, and fix regressions.
- Use Conventional Commits (for example: `feat(physics): add phenology-aware constraints`, `fix(training): prevent temporal leakage`, `test(simulator): add synthetic drought scenarios`).
- Push after a coherent development batch or milestone; do not push after every tiny edit.
- Prefer the repository's `main` branch for routine work. Use a separate branch only for sensitive/high-risk work or when explicitly requested.
- Never force-push, rewrite shared history, or discard user changes without explicit authorization.
- At session end, report implemented scope, tests and outcomes, commit hashes/messages, push status, and remaining tasks/blockers.
- Keep unfinished work in `todo.md`; record completed work in `done.md` with date and artifact path.


## 2026-12-12 — CPGNet research implementation

- New track: CPGNet, hybrid physics-guided, crop-identity-free-by-design and cycle-independent temporal state model; separate from RADIANT and A1/A2/WISE/PISSM.
- Implemented under cpgnet/: sensor-aware masked encoder, interval GRU, prior/prequential innovation score, latent phenology descriptors, anomaly ranking, candidate RUE/APAR kernel, synthetic generator and architecture comparisons.
- Current outputs are normalized latent proxies; do not call them measured biomass, crop stage, soil water, or diagnosed stress.
- Candidate RUE/APAR kernel is not approved for real MPC training. APAR/fAPAR operator and temperature response remain unapproved; RUE/fAPAR/radiation/proxy scale are potentially confounded.
- Local software verification: 26 tests pass; compileall passes; exact repository CI static audit reports zero findings across 9 CPGNet Python files; CPU synthetic smoke finite. CI run 48880666857 passed.
- Five-seed synthetic results show only a modest, variable AUPRC advantage for hybrid cycle-free; no claim of superiority, real-field skill, or cross-crop transfer.
- 2025 remains sealed. No MPC adapter or real archive run has been implemented.
- Main open tasks live in todo.md; implementation evidence in Research/44_CPGNet_Implementation_Report.md; equations and defects in ARCHITECTURE.md.

- Added array-level CPGNet adapter for QA-masked/harmonized HLS and S1 pixel chunks (23 tests and CI pass). It aligns irregular acquisitions, applies APAR/temperature interval forcing once per unique date, and emits masks/sensor IDs. It is not a Zarr/ROI/weather loader and does not derive APAR/fAPAR; actual MPC integration remains open.

- Added read-only HLS L30/S30 Zarr group extractor for per-pixel features, Fmask/ROI masking, same-day fusion and S30 red-edge handling. Actual archive has not been opened; path/ROI orchestration, weather loader and S1 RTC reader remain open.

- Added Sentinel-1 RTC array adapter: VV/VH linear Gamma-nought only, explicit scale/offset/NoData, quality mask, derived dB and ratio features. Requires same-grid input; no local RTC file reader or resampling yet. Local suite is 30 tests; latest CI run pending.

- Latest CI run 48881040364 passed 30 tests, static audit 0 findings across 10 CPGNet Python files, and CPU synthetic smoke. S1 adapter was included; actual S1 archive metadata/grid still unverified.
