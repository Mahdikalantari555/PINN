# Functional specification — RADIANT v0.1

This spec is scoped to isolated experimental software. The more detailed scientific formulation and individual test scenarios remain in `scratch/experimental_wcfm/SPEC_RADIANT.md`; if a conflict exists, repository data/truthfulness rules and the METRIC exclusion below take precedence.

## Requirements

### R-DATA: ingest and provenance
1. The system MUST represent each usable sensor acquisition as an irregularly timed token with pixel, date/time, sensor, band values, quality bits, scene ID, angles if available, validity mask, source hash, and explicit units.
2. HLS Fmask nodata (255) MUST be omitted; cloudy, shadowed and adjacent-cloud pixels MUST remain available as observations with QA features. No scene-level cloud filtering is permitted in the RADIANT cloud experiment.
3. Same-day cross-sensor acquisitions MUST preserve sensor identity and MUST NOT be counted twice as independent test targets.
4. Daily forcing MUST declare variable/source/unit/provenance and complete temporal coverage. Missing VPD/RH, irrigation, soil moisture, or incidence angle MUST be absent, not silently inferred or zero-filled.
5. The data loader MUST reject `METRIC`, `ETaDaily`, `eta_daily`, ET-family target, `LAI` proxy-labelled-as-observed, and any unsupported/undocumented input. METRIC is prohibited in RADIANT loss, training, tuning, and validation.
6. The loader MUST fail closed on changed hashes, invalid QA/scales, missing expected fields, train/test overlap, or absent locked-test authorization.

### R-PHYS: process modules and observation operators
1. The model MUST expose bounded latent states for green biomass, chlorophyll, leaf water, root/surface water, flooded fraction, and brown residue; LAI MUST be a documented derived quantity.
2. Daily process modules MUST specify equations, units, bounds, parameters, source/provenance, and validity masks. Growth, senescence, water storage, and harvest/irrigation/flood jumps MUST be separate terms.
3. The process MUST conserve water to tolerance `1e-5 mm/day` in the no-event reference case and MUST avoid invalid states/NaNs under the configured forcing envelope.
4. The optical operator MUST use a validated PROSAIL reference (including declared HLS spectral response integration) to create a differentiable emulator. Reference/emulator RMSE MUST be ≤0.01 reflectance per band on a disjoint 100k oracle test set; emulator-gradient agreement with finite differences MUST have correlation ≥0.95.
5. The SAR operator MUST implement VV/VH Water Cloud Model in linear power before conversion to dB and MUST use incidence angle or stop with a declared assumption. WCM MUST reduce to soil-only backscatter at zero canopy.
6. The thermal branch MUST be optional and disabled by default. TOA BT MUST never be named LST. If no valid corrected thermal measurement and energy-balance inputs are provided, thermal inference/claims MUST be disabled.
7. Physical parameter calibration MUST use training data only, apply explicit bounds/priors, report uncertainty and identifiability, and freeze/report parameter combinations that fail the twin gate.

### R-MODEL: inference and learning
1. A compact CPU encoder MUST process irregular acquisitions with elapsed-time information and output static trait distributions, initial latent state, event intensities, and per-token contamination probabilities.
2. Total trainable parameters MUST be ≤250,000; default batch/window and thread counts MUST be memory bounded and configurable.
3. The daily state integrator MUST be differentiable. Event jumps MUST have specified signs and sparse priors; the event network MUST NOT receive calendar month/date labels or crop-cycle tables.
4. Cloud/shadow/dust MUST be represented by a contamination likelihood with robust observation noise; Fmask can supply weak prior evidence but MUST NOT be the sole contamination input.
5. Training MUST support separately switchable losses: Student-t masked observation likelihood, weak-constraint dynamics, parameter KL/prior, sparse-event penalty, residual penalty, and masked future forecast loss. Every component MUST be logged per epoch.
6. `causal_nowcast(t)` MUST be invariant within `1e-6` to changes in observations later than `t`. `true_forecast` MUST be a separate free-running rollout with no future observations.
7. The implementation MUST support explicit modality/physics ablations and deterministic seeds/checkpoints/manifests.

### R-SYN: synthetic twin
1. A separate simulator MUST generate randomized physical parameters, forcing, irregular acquisitions, sensor noise/missingness, cloud/shadow/dust, harvest/irrigation/flood jumps, and known perturbations.
2. Truth generation MUST not import or call the candidate RADIANT model, encoder, loss or observation emulator being evaluated.
3. Synthetic train/validation/test seeds and parameter draws MUST be disjoint. Reports MUST label twin metrics synthetic-only.
4. Twin diagnostics MUST report parameter recovery/correlations, event precision/recall within ±8 days, cloud/shadow AUC, injected anomaly absorbed as cloud, physical residual ratio, and parameter count.

### R-EVAL: scientific evaluation
1. Required real-data comparisons are masked-token reconstruction, 16/32-day free forecast, cross-sensor prediction, cloud degradation, and internal process-consistency checks; crop transfer is conditional on separately provenance-verified wheat/rice inputs.
2. Required baselines are calendar interpolation, persistence, and available frozen representation probes; M0 is included only with an explicit adapter and matching rows.
3. Ablations MUST independently cover dynamics, events, contamination, S1, thermal, residual terms, time-varying traits, and encoder family.
4. Splits MUST prevent both pixel/farm and temporal leakage. The predefined split is 2020–23 training, 2024 validation, 2025 locked test plus a predeclared spatial field block; exact available rows and buffers are recorded before training.
5. Reports MUST provide MAE/RMSE/R² where applicable, paired uncertainty intervals, data-efficiency curves, calibration diagnostics, parameter identifiability, CPU time/peak memory and subgroup failure cases.
6. METRIC MUST NOT appear in inputs, model graph, loss, hyperparameter selection, or validation. ET is at most an internal diagnostic unless independently observed field ET is separately authorized.
7. No field-stress/biomass/yield or cross-crop generalization claim is permitted without independent labels. Current 32 farms are one geographically correlated estate; LOFO is not geographic replication.

### R-OPS: gates and artifacts
1. R0 (data/operator tests), R1 (dynamics/twin), R2 (events/contamination), R3 (model/loss smoke), R4 (SAR/thermal ablations), R5 (real-data evaluation), and R6 (anomaly calibration) MUST execute sequentially; later stages MUST mark `BLOCKED` until earlier gates pass.
2. Every run MUST save immutable config, git/source/data hashes, seed, environment, split manifest, train logs, checkpoints, report, and a PASS/FAIL/NOT-EVALUATED/BLOCKED matrix.
3. This change MUST NOT edit the real archive, baseline result files, `train_real_pinn.py`, PISSM production paths, or `thesis_implementation/`.
4. Automated tests and a bounded CPU smoke MUST pass before code is called implemented. Full emulator/model runs remain owner-run under the existing project rule.

## Acceptance scenarios

- Given a minimal token fixture with cloud and clear observations, when tokenized, then cloudy tokens remain with QA masks while nodata tokens are absent.
- Given a sample containing an `eta_daily`/`METRIC` field, when loaded, then the loader raises a data-contract error before any training operation.
- Given a daily no-event water-balance fixture, when integrated, then storage conservation error is ≤1e-5 mm/day and all states stay bounded.
- Given zero green biomass, when WCM evaluates, then the result equals the soil term and is finite.
- Given a later observation changed after cutoff `t`, when `causal_nowcast(t)` is evaluated, then all outputs through `t` differ by at most 1e-6.
- Given disjoint twin seeds, when a smoke model is trained, then its loss/gradients are finite, parameter count ≤250k, all objective components are logged, and exact reproduction is possible from its manifest.
- Given absent operational data or a failed provenance hash, when R5 is requested, then it returns BLOCKED and writes no real-data metric.
- Given `lwir11` without a valid corrected LST contract, when thermal is requested, then the run fails closed or records the thermal branch as disabled; it MUST NOT label the channel LST.
- Given a requested full-real-data report with no field labels, then all anomaly outputs are labelled proxy/synthetic or unvalidated, never field-validated stress.
