# MEMORY.md — PINN Research Workspace Memory

**Last updated:** 2026-12-08 (re-scope)  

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
