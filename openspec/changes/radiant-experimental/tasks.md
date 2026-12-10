# Implementation tasks — RADIANT experimental

## Phase 0 — preconditions and contract
- [x] 0.1 Read existing RADIANT proposal/spec and repository data/physics gates.
- [x] 0.2 Record the reuse-first API, dependency graph, and implementation priorities in `Research/39_...`.
- [x] 0.3 Commit all prior completed work separately before this change (`81462d8`).
- [ ] 0.4 Reconcile/approve locked spatial field IDs, embargo, cloud tolerance and numeric kill thresholds with owner before real evaluation.
- [ ] 0.5 Mount and hash-check owner-approved data; do not fetch or use external data silently.

## Phase R0 — data and observation kernels
- [ ] R0.1 config schema and validation; prohibit METRIC fields and invalid unit/QA combinations.
- [ ] R0.2 irregular token schema and HLS/S1/weather adapter with source IDs and QA masks.
- [ ] R0.3 solar geometry implementation/tests against NOAA references.
- [ ] R0.4 integrate official HLS SRFs; load reference PROSAIL oracle as an optional documented dependency.
- [ ] R0.5 generate emulator training/evaluation dataset; hold out oracle parameter draws.
- [ ] R0.6 fit compact differentiable optical emulator; meet 0.01 reflectance RMSE/band and ≥0.95 gradient correlation; full fit owner-run.
- [ ] R0.7 implement separate optional WCM and thermal operator; thermal remains disabled unless valid corrected input contract exists.

## Phase R1 — state and twin
- [ ] R1.1 bounded state/trait transforms and unit specs.
- [ ] R1.2 differentiable daily growth/temperature/radiation/water/senescence process graph.
- [ ] R1.3 water conservation, range, stability and no-NaN tests.
- [ ] R1.4 independent parameter-randomized twin with separate generation code and seed sets.
- [ ] R1.5 parameter/profile identifiability test; freeze failed parameters/combinations.

## Phase R2 — events and contamination
- [ ] R2.1 latent plant/canopy-removal/irrigation/flood/unknown event intensities and signed jumps.
- [ ] R2.2 no-calendar/cycle-input guard tests.
- [ ] R2.3 cloud/shadow/dust simulator and robust contamination observation model.
- [ ] R2.4 event recall/precision, false cloud absorption and contamination AUC gates.

## Phase R3 — model and learning
- [ ] R3.1 compact time-aware encoder, static trait posterior, initial-state and token heads; ≤250k parameters.
- [ ] R3.2 differentiable daily rollout and separate causal-nowcast/free-forecast interfaces.
- [ ] R3.3 masked Student-t, dynamics, KL/prior, sparse events, residual and forecast losses with per-term logs.
- [ ] R3.4 independent modality/objective ablations and deterministic sampler/checkpoint.
- [ ] R3.5 data contract/autograd audit and 64-pixel CPU smoke; bounded runtime/memory.

## Phase R4 — optional sensor branches and output
- [ ] R4.1 WCM integration and synthetic cross-sensor test; no S1 branch without incidence/provenance.
- [ ] R4.2 thermal branch switch and TOA-BT naming guard.
- [ ] R4.3 daily posterior and token-contamination output writers with validation-status metadata.

## Phase R5 — real-data evaluation (BLOCKED until data available)
- [ ] R5.1 reproduce calendar interpolation and persistence baselines under fixed token/row mask.
- [ ] R5.2 lock 2020–23 train / 2024 validation / 2025 test and spatial-block manifest; no leakage.
- [ ] R5.3 run masked reconstruction, 16/32-day free forecast, cross-sensor and cloud degradation.
- [ ] R5.4 run all required ablations, uncertainty/data-efficiency/cost breakdowns.
- [ ] R5.5 report only unlabelled reconstruction/stability; no METRIC and no stress claims.

## Phase R6 — anomaly calibration and closeout (BLOCKED until prior gates/authorization)
- [ ] R6.1 calibrate anomaly scores on independent spatial/temporal calibration data.
- [ ] R6.2 evaluate FDR/false-alert budget on locked test.
- [ ] R6.3 external field-validation plan only when Stage-3 data are supplied.
- [ ] R6.4 independent physics-integrity review; update ARCHITECTURE, `MEMORY.md`, and `done.md` after verified acceptance.

## 2026-12-10 follow-up implementation

- [x] Corrected the event jump bookkeeping: canopy removal transfers standing biomass to residue/export; planting and unknown-event probabilities do not impose arbitrary biomass losses.
- [x] Removed the duplicated residual-head penalty from the nominal dynamics loss; no independent process-closure loss is claimed.
- [x] Removed future-weather-leaking `future` masking from trainer sampling and renamed held-out reconstruction loss/weight to `masked_observation`; it is not labelled as forecast skill.
- [ ] Execute the newly added event-mass, loss-separation and causal-safe mask tests in the prescribed local environment; independently review event semantics and coefficients before changing R1/R2 gate status.

## 2026-12-10 follow-up implementation

- [x] Corrected the event jump bookkeeping: canopy removal transfers standing biomass to residue/export; planting and unknown-event probabilities do not impose arbitrary biomass losses.
- [x] Removed the duplicated residual-head penalty from the nominal dynamics loss; no independent process-closure loss is claimed.
- [ ] Execute the newly added event-mass and loss-separation tests in the prescribed local environment; independently review event semantics and coefficients before changing R1/R2 gate status.

## 2026-12-10 water-balance follow-up

- [x] Limit actual ET to water available above the model's lower soil-water bound after infiltration; expose continuous root-zone water-balance error in mm.
- [ ] Execute the extreme-forcing water-balance test and independently review the water-balance boundary assumptions before changing R1.3 status.

## 2026-12-10 harvest-allocation follow-up

- [x] Expose canopy-removal and residue-return fractions as bounded configuration parameters and pass them through the daily rollout.
- [ ] Replace provisional aggregate-biomass bookkeeping with crop-appropriate live biomass pools / trash / residue dynamics before making sugarcane harvest claims.

## 2026-12-10 senescence-transfer follow-up

- [x] Transfer senesced biomass into the dead/brown pool and expose first-order decay plus continuous/event mass-balance diagnostics.
- [ ] Execute mass-balance regression tests and assess pool-cap behavior before updating R1.3.

## 2026-12-10 CI follow-up

- [x] Add a CPU-only GitHub Actions workflow for RADIANT tests, compile check and twin smoke.
- [x] Confirm the CPU workflow executes and passes on GitHub Actions (2026-12-10; 19 tests + compile + synthetic twin smoke; see `implementation-status.md`).
- [ ] Run the same suite in the owner's prescribed local `geo` environment and independently review scientific contracts; CI success does not pass R0–R6.

## 2026-12-10 residual-head follow-up

- [x] Condition each daily residual correction on the current physical state, weather forcing and encoder context instead of a zero placeholder.
- [ ] Execute the residual-rollout and backward-gradient tests; quantify the residual contribution and compare against a no-residual ablation before scientific interpretation.

## 2026-12-10 physical-integrity follow-up

- [x] Represent irrigation as an explicit root-zone water input flux and expose it in the water-balance diagnostics.
- [x] Prevent learned residual corrections from directly changing biomass, root-zone water or residue stocks without source/sink fluxes.
- [ ] Execute irrigation and conserved-stock regression tests; review the simplified surface/root-zone water model and event parameterization before R1 acceptance.

## Current implementation status

The initial package, independent synthetic twin, trainer/evaluator skeleton, CLI and unit tests now exist under `scratch/experimental_wcfm/radiant/`; source-code presence is not gate completion. Current verification: 11 software tests pass in the repo `.venv`, targeted physics-integrity static audit has 0 findings, and the bounded twin CLI smoke passes. One epoch was exercised only with a test-only decoder and is not model evidence. Exact implementation/gate status is in `implementation-status.md`.

R0–R4 remain NOT PASSED (specified subcomponents are partial); R5 and R6 remain BLOCKED. No owner archive/provenance, official SRFs, independent oracle emulator gates, approved spatial split/embargo/pre-registration, real-data holdout, or independent physics-auditor verdict is available. No real-data metric or measurable holdout improvement exists. Do not train on real data, unlock the optical physics loss, mark acceptance, or call this READY TO TRAIN until sequential owner-approved gates and review are completed.
