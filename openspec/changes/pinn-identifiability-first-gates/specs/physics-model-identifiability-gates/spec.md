# physics-model-identifiability-gates Specification

## Purpose

Define falsifiable research requirements for deciding whether the staged Physics-Informed
State-Space sugarcane model (`PISSM`, across verified `Stage 0` HLS zarr and declared `Stage 1`
weather extensions) is structurally identifiable, practically estimable, uncertainty-aware,
and scientifically defensible without `LAI`, `METRIC`, or Landsat C2 L2 `ST_B10`. This
capability governs research gates `G0–G2` only; it does not authorize production implementation.

## ADDED Requirements

### Requirement: Reduced parameter identifiability

The research framework SHALL distinguish identifiable parameter combinations from individually
unidentifiable physiological parameters. Intrinsic canopy growth SHALL use reduced parameter
`κ = ε_RUE × fPAR_max` regularized at population level, paired with a causally updated,
prior-bounded cycle-vigor modifier `α_{f,c} ∈ [0.65, 1.35]` (`log α_{f,c} ~ N(0, 0.12^2)`
updated strictly during unstressed early growth) to capture Plant-vs-Ratoon vigor differences
without absorbing acute intra-cycle stress. It SHALL NOT report `ε_RUE` as independently measured.

#### Scenario: Scale ambiguity

- **WHEN** the latent growth state `B` is rescaled by `c > 0`
- **THEN** the transformation `(κ, h_m, Q_B)` leaves observations invariant until `B ∈ [0, 1]`
  is quantile-anchored on training data, and only identifiable combinations are reported.

### Requirement: Explicit parameter confounding (`Stage 0` vs `Stage 1`)

The framework SHALL evaluate parameter identifiability and confounding for `k_VPD`, senescence
`γ_sen`, harvest termination, observation maps, and process noise:
- In **Stage 0** (`zarr` alone), `f_T ≡ 1`, `f_W ≡ 1`, `s_prior ≡ 0`, and `k_VPD` SHALL remain excluded.
- In **Stage 1** (`Open-Meteo` / station weather), `k_VPD` SHALL be literature-fixed with sensitivity
  analysis unless `D2` training profile likelihoods confirm finite 95% CIs and pairwise `|ρ| ≤ 0.90`.

#### Scenario: Senescence and harvest confounding (`D5`)

- **WHEN** termination rate `γ_sen` shifts materially between models with and without explicit
  harvest/reset evidence
- **THEN** `γ_sen` SHALL be recorded as phenomenological/unidentifiable rather than physiological senescence.

### Requirement: Sparse-observation continuous-time dynamics & dual-sensor collapse

The model SHALL propagate 3-state continuous dynamics `(B_{p,t}, φ_{p,t}, s_{p,t})` across
irregular inter-image spacing `Δt_k` while evaluating observation likelihoods strictly at actual
valid acquisition timestamps `t_k` (`L_d = 1` on non-acquisition days). Process uncertainty SHALL
propagate monotonically (`Q_B·Δt`, `Q_φ·Δt`, saturating OU variance `σ_{s,∞}^2(1 − e^{−2Δt/τ_s})`).
Intervals with `Δt > 45 d` SHALL be flagged `unassessable_gap`. Same-day dual-sensor `L30/S30`
acquisitions (57 dates) SHALL collapse into one joint update without pseudo-replication and
always be held out together in validation splits.

#### Scenario: Missing acquisition

- **WHEN** no valid satellite observation exists on a day
- **THEN** latent state and uncertainty propagate over `Δt` without fabricating observations.

### Requirement: Constrained multi-channel observation functions (no `LAI`)

Observation functions (`SAVI`, `EVI2`, `NDMI`, `S30 NDRE`, and `G5`-gated `L30 ΔT` / optional
Stage-1 `IMW CWSI_LST`) SHALL be constrained to monotonic bounded parametric families fitted on
training folds only, reporting channel-wise residual and Fisher information. No `LAI`, biomass,
or `METRIC` product SHALL be assumed or treated as independent truth.

### Requirement: Dual-Filter 1-date transient stress vs unmasked cloud

Rather than enforcing a rigid `≥ 2` consecutive pass gate across long `Δt` gaps, the model SHALL
separate a `Huber/Student-t` robust tracking filter (protecting `B_{p,t}` from unmasked cloud
spikes) from an unweighted directional monitoring innovation (`CST_stress` + `Δt`-decaying
`SPRT/CUSUM`). A 1-date stress alert SHALL require directional consistency (`NDMI/NDRE/SAVI`
drop and `ΔT > 0` when `L30` is present), cold-cloud/aerosol veto clearance, and two-level
spatial coherence (`≥ 2/8` coherent interior neighbors, preserving field-wide drought while
attenuating isolated 1-px noise).

### Requirement: Explicit harvest/reset impulse and `τ_c` fallback

Harvest/reset transitions SHALL NOT trigger from growth residuals alone; resets require joint
`ΔSAVI < −δ_harv`, `SWIR/NDTI` residue evidence, `φ ≥ φ_min,harv`, and either `2-date pending`
confirmation or `≥ 35%` within-field swath coherence. Ambiguous `τ_c` cycles SHALL trigger
fallback to `DOY/AGDD + OU` baseline or the empirical `A2` comparator.

### Requirement: Causal nowcast and forecast separation (`AC-05`, `AC-16`)

Every early-warning output SHALL be explicitly tagged:
- `causal_nowcast_early`: uses `y_{1:t}` and weather `w_{≤t}` (`ERA5-Land/IFS`/station; pre-visual stomatal/SWIR/Red-Edge cues);
- `true_forecast_risk`: propagates `x_{t|t}` using genuine fixed-lead issued forecast weather `w_fcst_{t+1:t+h}` (`Open-Meteo Previous Runs / Single Runs` `ECMWF IFS HRES` March 2024+ or live Forecast API; never `ERA5` or `0h`-stitched archives; `2020–2023` labeled `causal_nowcast_early` or `forecast_proxy_perturbed`).
Future-perturbation invariance `||G(Y_{1:T}, W_{1:T}, t) − G(Y_{1:t−1}, W_{1:t}, t)||_∞ ≤ 1e−6`
SHALL hold across pre-registered dates under `LOFO` + `LOYO (≥ 30 d buffer)`.

### Requirement: Falsifiable feasibility diagnostics (`D1–D8`, `G0–G5`)

Pre-registered owner thresholds (`FAR ≤ 5%`, alert budget `≤ 2/season`, `|ρ| ≤ 0.90`, `D3` bias
`≤ 15%` & `95% CI` coverage `[88%, 98%]`, `D4 ≤ 25%`, `D6 r ≥ 0.85`, `AC-20 ΔAUPRC ≥ +0.03` or
`Δdelay ≤ −5 d` vs `A2`, `c(t) ≥ 15` valid fields, `G5` thermal admission margin) SHALL govern
`G1/G2` evaluation (`Research/15_Evaluation_Protocol_And_Preregistration.md`).

### Requirement: Research claim governance & strict authorization

Maximum supported claim remains **L2** without `Stage 3` field labels. Failed `D2/D3` gates
trigger simplification/fallback rather than parameter inflation. `G0` is approved (`2026-12-06`);
`G1` diagnostics require separate owner execution approval; `G3` production implementation
remains blocked.
