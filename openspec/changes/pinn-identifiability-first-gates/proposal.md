# PINN Identifiability-First Research Gates (`PISSM` Staged Contract)

**Change ID:** `pinn-identifiability-first-gates`  
**Repository:** `PINN` (`/home/mahdi/RS/Thesis/PINN`)  
**Reference research documents:** `Research/05_...` through `Research/15_Evaluation_Protocol_And_Preregistration.md`  
**Status:** **`G0` Spec & Pre-Registration APPROVED by Owner (2026-12-06). `G1` diagnostic execution GRANTED by Owner (2026-12-07, Option A — `Research/20_G1_Authorization_2026-12-07.md`); production implementation (`G3`) remains forbidden.**

**Data contract (Staged Contract — owner revision 2026-12-06, `AGENTS.md`):**
- **Stage 0 (Verified):** `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr` alone (`L30` 315, `S30` 317, 57 dual-sensor dates, `lwir11` TOA BT).
- **Stage 1 (Declared Weather Extension):** `Open-Meteo Historical Weather` (`ERA5-Land / IFS`: `Tmax/Tmin/Tmean`, `RH/VPD`, radiation, wind, precip, `tcwv`, `FAO-56 PM ET0` for `w_{≤t}` across 2020–2025; replaceable by Amir Kabir station data) + **`Open-Meteo Previous Runs / Single Runs` (`ECMWF IFS HRES` 1–7 d leads from March 2024+)** + live Forecast API for leak-free `true_forecast_risk` (`2020–2023` stays `causal_nowcast_early` or explicit `forecast_proxy_perturbed`). Also enables optional secondary `IMW LST → CWSI_LST` (staying on MPC HLS `lwir11`; **no METRIC**).
- **Stage 2 (Declared Sentinel-1 Extension):** Event-time per-orbit `S1 GRD VV/VH` when explicitly verified.
- **Stage 3 (Future Field Data):** Harvest/irrigation/ECe/yield records (currently `absent`; keeps claim ceiling at **L2** until acquired).

## Repository boundary

This change lives in `PINN` only. No file in `thesis_implementation/` or `thesis_research/` is modified by it. The existing `physics-hybrid-growth-anomaly-study` capability in `thesis_implementation/openspec/specs/` remains an external reference (`references/external-capability-delta.md`).

## Why

The previous physics-hybrid study (Finding 29, `8e99f51c`, `E1–E7`) showed a process-shaped RUE prior can match or slightly improve causal L2 sensitivity over GRU, yet failed on early-warning gradual stalls (`E3`: `0.116 / 65d` vs `0.565 / 39d` for `E1_gdd_phase`) and soft physics loss had zero ablation impact (`E4: Δ=0.0000`). Review of Specification v2 (`Research/07`) and the Phenology Acceptance Gate (`Research/08`) exposed structural scale ambiguity (`F1`), weather/VPD confounding (`F2`), senescence-vs-harvest confounding (`F3`), missing gap-uncertainty propagation (`F5`), daily-vs-sparse likelihood errors (`C1–C5`), and `AC-01–AC-20` / `R1–R7` requirements.

Owner decisions on `2026-12-06` consolidated the research direction into a CPU-light **Physics-Informed State-Space Model (`PISSM`)** (`Research/14_PISSM_Mathematical_Formulation.md`) with:
1. Continuous-time 3-state pixel dynamics `(B_{p,t}, φ_{p,t}, s_{p,t})` across irregular `Δt`, plus population-regularized `κ` and bounded causal cycle-vigor modifier `α_{f,c}`;
2. Dual-Filter monitoring (`Huber/Student-t` robust tracking + unweighted directional `CST_stress` + `SPRT/CUSUM` + cold-cloud veto) enabling valid **1-date transient stress** without `≥2`-pass blindness;
3. Two-level spatial readout (self-trajectory residual first; `≥2/8` neighborhood coherence filter without cancelling whole-field drought);
4. Staged `Early Warning` (`causal_nowcast_early` vs `true_forecast_risk`) and explicit `SWIR/NDTI + φ_min + pending` harvest/reset impulse (no discrete "regime-switching" framing).

## Architecture decisions recorded

| Topic | Decision |
|---|---|
| Development strategy | Sequential, gated (`G0 → G1 → G2 → G3`) |
| Model paradigm | Staged `PISSM` (candidate 1) + `PISSM + BOCPD` (candidate 2), compared against `A2` (`Zhao 2025`) and internal `Stage 1 EnKF` benchmark (`Research/14` §5) |
| Implementation policy | Strict (diagnostics isolated from production; no production changes) |
| Primary scientific target | Pixel- and field-level growth/stress `anomaly_score` + `Early Warning` timeline |
| Cycle extraction | Probabilistic / SWIR-gated reset impulse; exact SOS/POS/EOS not a prerequisite |
| Neural architecture | Avoided for core M0 (CPU-light biophysical state-space first) |
| Validation | Fail-closed `D1–D8` + `G0–G5` research gates; `L2` ceiling until Stage 3 |

## What Changes

- Defines the staged `physics-model-identifiability-gates` capability covering both `Stage 0` (`zarr` alone) and `Stage 1` (declared `Open-Meteo` / station weather).
- Reparameterizes growth dynamics around identifiable `κ = ε_RUE × fPAR_max` plus bounded causal cycle vigor `α_{f,c}` (`D1` scale proof recorded in `Research/15`).
- Enforces sparse acquisition likelihood (`L_d = 1` on missing days), gap-proportional uncertainty (`Q·Δt`, saturating OU), and joint same-day `L30/S30` covariance (no double counting across the 57 dual dates).
- Separates `causal_nowcast_early` (`y_{1:t}, w_{≤t}`) from `true_forecast_risk` (`x_{t|t}` + published forecast `w_fcst`), with `AC-16` future-perturbation invariance `ε = 1e-6`.
- Freezes all owner pre-registration thresholds (`FAR ≤ 5%`, `|ρ| ≤ 0.90`, `D3` `95% CI` `[88%, 98%]` & bias `≤ 15%`, `D4 ≤ 25%`, `D6 r ≥ 0.85`, `AC-20 ΔAUPRC ≥ +0.03` or `Δdelay ≤ −5d`, `c(t) ≥ 15`, `Δt > 45d` unassessable) in `Research/15_Evaluation_Protocol_And_Preregistration.md`.

## New Capabilities

- `physics-model-identifiability-gates`: structural identifiability, sparse continuous-time uncertainty, dual-filter 1-date early warning, staged protocol governance, and pre-registered research gates.

## Modified Capabilities

None in this repository. (`thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md` stays unmodified as external historical reference.)

## Non-Goals

- No immediate code implementation (`G1` execution authorization still pending).
- No replacement of production detectors, checkpoints, frozen splits, or `cycles/` tables.
- No `LAI`, `METRIC`, or Landsat C2 L2 `ST_B10` dependencies.
- No causal water-vs-salinity attribution or unvalidated biomass/yield claims.

## Scientific Claim Boundary

Maximum claim ceiling remains **L2** until `Stage 3` independent field records arrive. `PISSM` emits relative canopy/stress anomaly scores and early-warning risk timelines; model-derived `Ks` / `IMW CWSI_LST` in `Stage 1` remain L2 proxies, never ground truth.

## Authorization gates

| Gate | Meaning | Status in this change |
|---|---|---|
| **`G0`** — Specification & Pre-registration | Approve proposal, staged spec, `14_PISSM` equations, `15_` protocol & pre-registered numbers | **APPROVED by Owner (2026-12-06)** |
| **`G1`** — Diagnostic execution authorization | Owner approval to run `todo.md §B` local zarr QC & `D2–D8` diagnostic scripts | **GRANTED by Owner (2026-12-07, Option A — see `Research/20_`)** |
| **`G2`** — Feasibility acceptance | `D1–D8` evaluation pass and uncertainty acceptance | **Not evaluated** |
| **`G3`** — M0/PISSM implementation | Separate implementation change after `G2` | **Forbidden** |

## Pre-registered Values Locked by Owner (`2026-12-06`, `Research/15` §1)

| Item | Frozen Owner Value |
|---|---|
| `D2` max parameter correlation | `|ρ| ≤ 0.90` + finite 95% profile-likelihood CI |
| `D3` recovery & CI coverage | Relative bias `≤ 15%`; empirical 95% CI coverage `∈ [88%, 98%]` |
| `D4` saturated-day ceiling | `≤ 25%` of active-season observation days |
| `D6` cross-sensor `L30/S30` agreement | `r ≥ 0.85` (57 dual dates held out together) |
| `AC-20 / D8` minimum effect vs `A2` | `ΔAUPRC ≥ +0.03` OR `Δdelay ≤ −5 d` |
| `FAR` & alert budget | `FAR ≤ 5%` on negative controls; `≤ 2.0` alerts / field-season |
| Cohort `c(t)` floor & max gap | `≥ 15` valid fields; `Δt > 45 d` flagged `unassessable_gap` |
| `AC-16` causal invariance & splits | `ε = 1e-6`; `LOFO + LOYO` (`≥ 30 d` buffer) |
| `G5` thermal admission | `ΔAUPRC ≥ 0.0` AND (`≥ 5%` lower MDM or `≤ −2 d` lead) |
| Reset & 1-date rules | Dual-filter `CST` + cold-cloud veto + `≥ 2/8` neighbors; `SWIR/NDTI` + `φ_min` + `pending` 2-date / `≥ 35%` swath |
