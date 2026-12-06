# MEMORY.md — PINN Research Workspace Memory

**Last updated:** 2026-12-06  
**Active Branch / Scope:** `PINN` research & gated experimentation (`Khuzestan` sugarcane, 32-field HLS subset). Maximum scientific claim ceiling: **L2** until `Stage 3` field records exist.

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
| **Stage 0** *(verified)* | `hls_farms_subset_2020_2025.zarr` (`L30` 315, `S30` 317, `57` dual dates, `lwir11` TOA BT `284.36–329.47 K`, `172–205` 1-px eroded px/field) | Optical `SAVI/EVI2/NDMI`, `S30 NDRE`, `G5`-gated `L30 ΔT`, Dual-Filter `CST+SPRT`, two-level spatial readout (`≥ 2/8` coherence), `causal_nowcast_early` |
| **Stage 1** *(declared)* | `Open-Meteo Historical Weather` (`ERA5-Land/IFS`, `FAO-56 PM ET0`, `tcwv`, `2020–2025`; replaceable by Amir Kabir station) + **`Previous Runs / Single Runs` (`ECMWF IFS HRES` `1–7 d` leads, Mar 2024+)** + live Forecast API | `AGDD` (`9/32/45°C`), `f_T`, `FAO-56` `s_prior`, `causal_nowcast_early` (`2020–2025`), leak-free `true_forecast_risk` (`Mar 2024+` only; `2020–2023` = `nowcast` or `forecast_proxy_perturbed`), optional `IMW LST → CWSI_LST` (`no METRIC`) |
| **Stage 2** *(declared)* | `Sentinel-1 GRD` (`VV`, `VH`, `VH/VV`) strictly per-orbit | Sub-canopy waterlogging / moisture shifts across cloud gaps |
| **Stage 3** *(absent)* | Field harvest, irrigation, `ECe`, biomass/yield logs | Unlocks `L3/L4` ground-truth validation (keeps ceiling at `L2` until acquired) |

---

## 3. Frozen Pre-Registration & Gate Status (`G0` Approved 2026-12-06)

- **Gate Status (`openspec/changes/pinn-identifiability-first-gates/`):**
  - **`G0` (Specification & Pre-registration):** **APPROVED by Owner (2026-12-06)** — `25 / 40` OpenSpec tasks done (`§1.2–1.5`, `§2`, `§3`, `§4`, `§5.1`).
  - **`G1` (Diagnostic Execution on Local `zarr`):** **NOT GRANTED** (awaiting separate owner authorization).
  - **`G2` (Feasibility) / `G3` (Production Implementation):** **NOT EVALUATED / FORBIDDEN**.
- **Owner-Locked Thresholds (`Research/15_` §1):**
  - `FAR ≤ 5%` (alert budget `≤ 2.0 / field-season`); `D2 |ρ| ≤ 0.90`; `D3` relative bias `≤ 15%` & `95% CI` coverage `[88%, 98%]`; `D4` saturation `≤ 25%`; `D6` cross-sensor `L30/S30` `r ≥ 0.85`; `AC-20 / D8` vs `A2`: `ΔAUPRC ≥ +0.03` or `Δdelay ≤ −5 d`; `c(t) ≥ 15` valid fields; `Δt > 45 d` flagged `unassessable_gap`; `AC-16` causal tolerance `ε = 1e−6`; `LOFO + LOYO (±30 d buffer)` with paired `L30/S30` holdout; `G5` thermal admission (`ΔAUPRC ≥ 0` + `≥ 5%` MDM or `≤ −2 d` lead); harvest reset (`ΔSAVI + SWIR/NDTI + φ_min + pending 2-date / ≥ 35% swath`); `τ_c` fallback (`DOY/AGDD + OU → A2`).

---

## 4. Key Deliverables & Workspace Map

- **`Papers/supervisor_consultation.html`:** Concise 16-slide Persian RTL deck tailored for busy supervisor (zero repo internals, zero `EnKF`, no lecturing boxes, clear explanation of State-Space + Physics-Informed, complete bibliography, interactive feedback + TXT export).
- **`Research/12_Early_Warning_Proposal.md`:** Staged Early Warning design (`causal_nowcast_early` vs `true_forecast_risk`, pre-visual thermal/SWIR/Red-Edge, optional `IMW`).
- **`Research/13_External_Search_Literature_Log.md`:** Verified external search references with URLs/DOIs (incl. §5 continuous-time SDEs, crop-clock EnKF, Dual-Filter `CST+SPRT`).
- **`Research/14_PISSM_Mathematical_Formulation.md`:** Frozen continuous-time 3-state equations, `D1` table, vectorized NumPy + bounded `ProcessPoolExecutor` (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) blueprint, `EnKF` internal comparator note.
- **`Research/15_Evaluation_Protocol_And_Preregistration.md`:** Locked thresholds, `R1–R7/F1–F5/C1–C5` & `cycles/provenance.json` audit, analytical `D1` scale-invariance proof, pixel/zonal schema, and `LOFO/LOYO` evaluation protocol.
- **`todo.md` & `done.md`:** `todo.md` holds **only future/pending tasks**; completed items move to `done.md` with date and artifact path.
- **`AGENTS.md`:** Binding truthfulness, staged contract, `Ponytail` discipline, smart CPU/agent parallelism, and `MEMORY.md` / `done.md` / `todo.md` maintenance rules.

---

## 5. Known Traps & Hardware Limits

- **Hardware (`i7-12700H`, 23 GiB RAM, CPU-only):** Vectorize NumPy first; cap `ProcessPoolExecutor` workers (`≤ 6–8`) with `OMP/OPENBLAS/MKL_NUM_THREADS=1`; stream chunked zarr slices.
- **Sandbox vs Local Workstation:** `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`, `../thesis_implementation/`, and `../thesis_research/memory/` reside on the owner's local machine (not mounted in this cloud sandbox).
- **Data Traps:** `lwir11` is TOA BT (not LST); `cycles/` boundaries are unvalidated; 57 `L30/S30` dual dates must collapse without double-counting; all 32 fields are contiguous in one estate (`LOFO` geographic independence limit).
