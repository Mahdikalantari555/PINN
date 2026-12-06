# Design (`PISSM` Staged Identifiability-First Gates)

## Context

This research-gate specification governs the `PINN` repository (`Research/05–15`). Following `G0` approval (`2026-12-06`), the staged data contract separates:
- **Stage 0 (verified):** `hls_farms_subset_2020_2025.zarr` (`L30` 315, `S30` 317, 57 dual dates, `lwir11` TOA BT, `100×164` 30 m grid across 32 contiguous fields);
- **Stage 1 (declared extension):** `Open-Meteo` (`ERA5-Land/IFS`: `Tmax/Tmin/Tmean`, `RH/VPD`, radiation, wind, precip, `tcwv`, `FAO-56 PM ET0`), replaceable by Amir Kabir station data when available;
- **Stage 2 (declared extension):** Event-time per-orbit Sentinel-1 `VV/VH`;
- **Stage 3 (absent):** Field labels (harvest, irrigation, `ECe`, yield).

Without Stage-3 labels, claim ceiling remains **L2**. Previous 490-field findings (`E1–E7`, Finding 29) remain historical context only.

## Goals / Non-Goals

**Goals:**
- Define the continuous-time 3-state pixel `PISSM` formulation (`Research/14`) and `D1–D8` falsifiability protocol (`Research/15`) across Stage 0 and Stage 1.
- Separate identifiable parameter combinations (`κ`, `α_{f,c}` prior-bounded, `σ_{s,∞}`, `Q_B`) from non-identifiable physiological rates (`ε_RUE`, `stage-0 k_VPD`, harvest-confounded `γ_sen`).
- Enable irregular-`Δt` 1-date transient water stress detection without unmasked-cloud corruption using Dual-Filter + two-level spatial coherence.
- Enforce strict separation between `causal_nowcast_early` and `true_forecast_risk`, and explicit harvest/fallow suppression.

**Non-Goals:**
- No production implementation, checkpoint change, split mutation, or `cycles/` table overwrite (`G1/G3` gated).
- No neural network PINN/LSTM core for M0; no `LAI`, no `METRIC`, no Landsat C2 L2 `ST_B10`.
- No water-vs-salinity causal classification; no `EnKF` framing inside supervisor deliverables (`EnKF` stays an internal `Stage 1` benchmark comparator in `14_`/`15_` only).

## Decisions

### 1. Identifiability before complexity (`D1–D3` gate)
`PISSM` (`Research/14`) and `PISSM + BOCPD` are benchmarked against `A2` (`Zhao 2025` stage-aligned baseline) and internal `Stage 1 EnKF` only after `D1` (analytical, passed in `15_ §3`) and `D2–D3` (diagnostic under `G1`) confirm finite parameter intervals and recovery bias `≤ 15%` with `95% CI` coverage in `[88%, 98%]`.

### 2. Relative 3-state biophysical vector & causal cycle capacity
Pixel state is $\mathbf{x}_{p,t} = [B_{p,t}, \phi_{p,t}, s_{p,t}]^\top$:
- $B_{p,t} \in [0, 1]$: relative canopy vigor (anchored to training percentiles of `SAVI/EVI2`, not `LAI` or biomass);
- $\phi_{p,t} \ge 0$: physiological age (`effective days` in Stage 0; `AGDD` with Keating $9/32/45^\circ\text{C}$ in Stage 1);
- $s_{p,t} \in [0, 1]$: Ornstein–Uhlenbeck latent stress attenuation driven toward `0` (`Stage 0`) or exogenous FAO-56 root-zone deficit $s^{\text{prior}}$ (`Stage 1`).

Intrinsic rate $\kappa = \varepsilon_{\text{RUE}}\cdot\mathrm{fPAR}_{\max}$ is population-pooled so per-field drift cannot swallow chronic stress. Plant-vs-Ratoon vigor differences without variety/ratoon labels are absorbed by a tightly bounded cycle vigor factor $\alpha_{f,c} \in [0.65, 1.35]$ ($\log \alpha_{f,c} \sim \mathcal{N}(0, 0.12^2)$) updated **strictly causally** during unstressed early growth only.

### 3. Staged `k_VPD` and `IMW CWSI_LST` handling
- In **Stage 0**, `f_T ≡ 1`, `f_W ≡ 1`, `s_prior ≡ 0`, and `k_VPD` is absent. Thermal enters strictly as cohort-relative `L30 ΔT` gated by `G5`.
- In **Stage 1**, `f_T(T)` uses Keating cardinal bounds, `k_VPD` is literature-fixed with sensitivity analysis unless `D2` confirms `|ρ| ≤ 0.90` and finite profile CI, and `IMW LST → CWSI_LST` (`Wang 2015` + `Open-Meteo T2/tcwv`, `≥ 2 px` erosion) runs strictly as an optional secondary branch subject to `G5`.

### 4. Continuous-time gap propagation, 57 dual-sensor collapse & censoring
Missing days emit likelihood `L_d = 1` (never interpolated observations). Uncertainty propagates across $\Delta t_k$ via `Q_B·Δt`, `Q_φ·Δt`, and bounded `OU` stress variance $\sigma_{s,\infty}^2(1 - e^{-2\Delta t_k/\tau_s})$. Intervals exceeding `45 d` are flagged `unassessable_gap`. On the 57 dual-sensor `L30/S30` dates, observations collapse into one joint update (`R_dual`, $\rho \in [0.5, 1.0]$) without double counting.

### 5. Dual-Filter 1-date stress vs unmasked cloud + two-level spatial readout
- **Tracking update:** `Huber/Student-t` inflation protects $B_{p,t}$ from unmasked cloud spikes.
- **Monitoring statistic:** Unweighted directional Chi-squared `CST_stress` (`NDMI` + `S30 NDRE` + `SAVI` + `L30 ΔT > 0`) paired with a cold-cloud/blue-spike veto and `Δt`-decaying `SPRT/CUSUM` (`C_{p,k}`).
- **Two-level spatial readout:** Pixel anomaly scored against self-trajectory first (preserving field-wide stress); neighborhood coherence `≥ 2/8` interior pixels attenuates isolated 1-px noise (`ψ → ψ_min`). Field output reports median, `q_85`, and `affected_area_frac`.

### 6. Explicit harvest/reset impulse & `τ_c` fallback
Resets never fire from residuals alone (`C5`). They require `ΔSAVI < −δ_harv` + `SWIR/NDTI` residue signature + `φ ≥ φ_min,harv` + (`2-date pending` confirmation OR `≥ 35%` field swath). Ambiguous `τ_c` triggers fallback to `DOY/AGDD + OU` baseline, then `A2`.

### 7. Causal invariance & forecast protocol separation (`AC-05`, `AC-16`)
`G(Y_{1:T}, W_{1:T}, t) = G(Y_{1:t-1}, W_{1:t}, t)` up to owner-locked `ε = 1e-6`. Early-warning output declares `causal_nowcast_early` (`w_{≤t}` via `ERA5-Land/IFS`/station) vs `true_forecast_risk` (`w_fcst_{t+1:t+h}` strictly via `Open-Meteo Previous Runs / Single Runs` `ECMWF IFS HRES` 1–7 d leads from March 2024+ or live Forecast API; never `ERA5` or `0h`-stitched series; `2020–2023` labeled `causal_nowcast_early` or `forecast_proxy_perturbed`).

## Risks / Trade-offs
- [32 contiguous fields in one estate] → weak geographic independence; `LOFO + LOYO (≥ 30 d buffer)` mandatory and geographic limits explicitly stated.
- [`L30 lwir11` 100 m edge mixing & high summer `tcwv`] → `≥ 2 px` interior erosion; `ΔT` cohort baseline first, `IMW` optional secondary only, gated by `G5`.
- [Chronic ratoon vs stress confounding] → tight causal `α_{f,c}` prior + `τ_c` fallback ladder + explicit documentation.
- [All diagnostic data checks require local machine zarr] → `todo.md §B` and `§5` diagnostics clearly gated behind `G1` owner execution authorization.

## Execution & Rollback Plan
`G0` is approved (`2026-12-06`). Next steps: (1) Owner authorizes `G1` read-only QC (`todo.md §B`) on local workstation; (2) Execute `D2–D8` on training/calibration splits; (3) Review `G2` feasibility report; (4) Only upon `G2` pass, open a separate `G3` implementation change. Rollback at `G0–G2` affects research documents only; zero runtime state exists.
