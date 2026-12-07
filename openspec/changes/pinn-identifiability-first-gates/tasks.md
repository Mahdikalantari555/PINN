# Tasks (`pinn-identifiability-first-gates` — Staged `PISSM` Contract, `G0` Approved)

## 1. Source and Specification Audit

- [ ] 1.1 Cross-check local `../thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/` directly on the owner workstation against `references/external-capability-delta.md` (partial: delta & `Research/01_`/`README.md` evidence reconciled inside `PINN`; local sibling repo directory absent in cloud sandbox).
- [x] 1.2 Reconcile Specification v2 (`06_`), Technical Review v2 (`07_`), Phenology Acceptance Gate (`08_`), Synthesis (`11_`), and `PISSM` (`14_`), referencing every `R1–R7`, `F1–F5`, and `C1–C5` item (`Research/15_Evaluation_Protocol_And_Preregistration.md` §2.1).
- [x] 1.3 Record all conflicting assumptions between the previous 7-parameter RUE study and `PISSM`/M0 in `references/external-capability-delta.md` (cycle dependence, `t_start`, 7-parameter fitting, NDVI-as-state, staged weather).
- [x] 1.4 Verify provenance of acquisition dates, optical channels, and thermal band (`cycles/provenance.json`, `cycles/extract_cycles.py`, `AGENTS.md`: `zarr_sha256`, `roi_sha256`, `315 L30`, `317 S30`, `57` dual dates, `10080` `lwir11` TOA BT stats, 1-px erosion counts `172–205`, no `scene_inventory.parquet` dependency; raw zarr `fmask` water-bit & gap distribution checks staged in `todo.md §B`).
- [x] 1.5 Preserve Finding 29 (`8e99f51c`, `E1–E7`) explicitly as historical L2 evidence rather than physiological identification (`Research/15_` §2.2, `proposal.md`, `references/external-capability-delta.md`).

## 2. Mathematical Identifiability (`D1`)

- [x] 2.1 Derive latent-state scale invariance ($B' = c B$) and transformation table in `Research/15_` §3.1; verify identifiable combinations (`κ`, anchored $b_m B^{\beta_m}$, noise-normalized channels, bounded `α_{f,c}`).
- [x] 2.2 Define reduced parameterization around `κ = ε_RUE · fPAR_max` + bounded causal cycle vigor `α_{f,c} ∈ [0.65, 1.35]` (`Research/14_` §2.1, `Research/15_` §3.1–3.2); verify `ε_RUE` is never reported independently.
- [x] 2.3 Establish fPAR structural absorption inside $B(1-B)$ & `κ` (`Research/15_` §3.2; cited F1 resolution).
- [x] 2.4 Specify staged `k_VPD` treatment (`Stage 0` absent/neutral `f_W ≡ 1`; `Stage 1` literature-fixed sensitivity unless `D2` training profile likelihood yields finite CI & `|ρ| ≤ 0.90`).
- [x] 2.5 Analyze harvest/senescence confounding (`D5`) and specify joint `SWIR/NDTI + φ_min + pending` reset ablation (`Research/14_` §4.1, `Research/15_` §2.1 & §5.4).
- [x] 2.6 Define constrained monotonic channel families (`SAVI`, `EVI2`, `NDMI`, `S30 NDRE`, `G5`-gated `L30 ΔT` / optional `IMW CWSI_LST`, zero `LAI`) fitted strictly on training folds with Fisher information reporting (`Research/14_` §3.1, `Research/15_` §3.2).
- [x] 2.7 Define continuous-time process noise (`Q_B·Δt`, `Q_φ·Δt`, saturating OU `σ_{s,∞}²(1 − e^{−2Δt/τ_s})`), `[0, 1]` scale anchor, and strict non-decreasing gap uncertainty (`Research/14_` §2.1).
- [x] 2.8 Produce complete `D1` analytical parameter identifiability table covering every free `PISSM` parameter (`Research/14_` §5, `Research/15_` §3.2).

## 3. Causal and Observation Model Review

- [x] 3.1 Formalize actual acquisition-time indexing (`t_k`, `Δt_k`) and same-day dual-sensor `L30/S30` single-epoch collapse (`R_dual`, `ρ ∈ [0.5, 1.0]`) without pseudo-replication (`Research/14_` §3.2, `Research/15_` §3.3).
- [x] 3.2 Correct sparse emission notation (`L_d(θ) = p(y_{t_k} | x_{t_k}, θ)` at valid acquisition `t_k`, else `1`), verifying zero fabricated daily observations (`Research/15_` §3.3).
- [x] 3.3 Define continuous/daily gap propagation, `Δt > 45 d` unassessable flag, and Dual-Filter (`Huber/Student-t` tracking + unweighted directional `CST_stress` + `SPRT/CUSUM`) 1-date discrimination (`Research/14_` §3.3, `Research/15_` §3.3).
- [x] 3.4 Separate `causal_nowcast_early` (`y_{1:t}`, `w_{≤t}`) and `true_forecast_risk` (`x_{t|t}` + published `w_fcst_{t+1:t+h}` only; never future reanalysis) (`Research/14_` §1, `Research/15_` §1 & §5).
- [x] 3.5 Define causal future-perturbation invariance protocol `||G(Y_{1:T}, W_{1:T}, t) − G(Y_{1:t−1}, W_{1:t}, t)||_∞ ≤ ε = 1e−6` (`Research/15_` §1 & §5).
- [x] 3.6 Specify explicit taxonomy distinguishing `missing_no_pass`, `invalid_qa` (Fmask / erosion / cold-cloud veto), and `censored_saturated` observations (`Research/15_` §3.3).

## 4. Numerical Pre-registration (Owner Decisions — Frozen 2026-12-06)

- [x] 4.1 Owner locked `D2` max pairwise correlation `|ρ| ≤ 0.90` + finite 95% profile-likelihood CI (`Research/15_` §1).
- [x] 4.2 Owner locked `D4` saturation/censoring ceiling `≤ 25%` of active-season observation days (`Research/15_` §1).
- [x] 4.3 Owner locked `D3` sparse-cadence recovery bias `≤ 15%` and empirical 95% CI coverage in `[88%, 98%]` (`Research/15_` §1).
- [x] 4.4 Owner locked `D6` cross-sensor `L30/S30` agreement `r ≥ 0.85` across 57 paired dates (`Research/15_` §1).
- [x] 4.5 Owner locked `FAR ≤ 5%` (budget `≤ 2.0` alerts/field-season), `AC-20 / D8` minimum effect (`ΔAUPRC ≥ +0.03` or `Δdelay ≤ −5 d` vs `A2`), `c(t) ≥ 15` valid fields, `Δt > 45 d` unassessable, `G5` thermal margin, 1-date coherence (`≥ 2/8`), and `SWIR/pending` reset rules (`Research/15_` §1).
- [x] 4.6 Consolidated all thresholds, `LOFO/LOYO ±30 d` splits, non-circular injections, and stopping rules in `Research/15_Evaluation_Protocol_And_Preregistration.md` marked `FROZEN BEFORE EXECUTION` (`G0` Approved 2026-12-06).

## 5. Feasibility Authorization and Diagnostic Evaluation (`G1 → G2`)

- [x] 5.1 Complete analytical `D1` assessment classifying every parameter (`Research/15_` §3.2).
- [x] 5.2 Obtain separate owner authorization (`G1`) for local zarr QC (`todo.md §B`) and diagnostic-only scripts (`D2–D8`), confirming production artifacts stay untouched. — **Granted 2026-12-07 (Option A), recorded in `Research/20_G1_Authorization_2026-12-07.md`; diagnostics not yet executed.**
- [ ] 5.3 Evaluate `D2` on training folds only (`Stage 0` & `Stage 1`); record profile-likelihood plots/CIs without using holdout/calibration slices.
- [ ] 5.4 Evaluate `D3` under `zarr`-matched sparse cadence (`bias ≤ 15%`, `95% CI coverage ∈ [88%, 98%]`).
- [ ] 5.5 Evaluate `D4–D8`, `G4` harvest/negative controls, `G5` thermal admission, and `Early Warning` delay/ablation comparisons (`A2`, `PISSM`, `PISSM+BOCPD`, `>=2-pass`, `IMW CWSI_LST`, internal `Stage 1 EnKF`).
- [ ] 5.6 Produce signed research feasibility report summarizing `D1–D8`, `L2` claim ceiling, and geographic/estate caveats.
- [ ] 5.7 Record `G2` gate outcome (`accepted / rejected / blocked`) with owner decision; failed gates trigger simplification/fallback (`DOY/OU` or `A2`).

## 6. Model-Family Decision (Post-`G2`, No Implementation Here)

- [ ] 6.1 Select final candidate arm (`PISSM`, `PISSM+BOCPD`, or fallback `A2`) citing `D1–D8` evidence.
- [ ] 6.2 Confirm reduced parameter vector and uncertainty calibration specification in a decision note.
- [ ] 6.3 Confirm staged data/observation contracts (`Stage 0` zarr + `Stage 1` Open-Meteo/station provenance) in a decision note.
- [ ] 6.4 Obtain explicit owner authorization for a separate `G3` implementation change naming target repository and change ID.
- [ ] 6.5 If feasibility fails, document negative result and `A2` fallback with zero inflated physiological claims.

## 7. Prohibitions and Final Boundary Checks (Closure Gate)

- [ ] 7.1 Confirm zero unauthorized production/detector/checkpoint/cycle-table/split modifications via `git status` across `PINN` and sibling repos upon change closure.
- [ ] 7.2 Confirm all outputs retain the `L2` boundary and `Stage` labels with zero unvalidated physiological stress claims.
- [ ] 7.3 Confirm explicit owner records exist for `G1`, `G2`, and any subsequent `G3` change before archiving (`openspec status --change pinn-identifiability-first-gates`).
