# Implementation and gate status (2026-12-10)

**Change state:** experimental implementation scaffold; not scientifically accepted. The package is isolated at `scratch/experimental_wcfm/radiant/`. Passing software tests below do not pass R0–R6 or establish field performance.

## 2026-12-10 implementation delta (not yet runtime-verified)

- Removed the `future` masking mode from the trainer's sampled modes: the current trainer passes full daily weather to the rollout, so terminal holdout would leak realized future forcing. The low-level masking utility remains available for controlled experiments, but it is not selected by the training loop.
- Renamed the held-out acquisition objective from `forecast` to `masked_observation`; its weight is now `masked_observation_weight`. This is a reconstruction objective, not forecast skill. True forecasts remain behind the forecast-vintage contract.
- Added regression coverage for causal-safe training-mask selection and the loss name. These tests are not run in this GitHub-only session.

## 2026-12-10 implementation delta (not yet runtime-verified)

- Canopy-removal bookkeeping now removes standing biomass and allocates the removed amount to residue (70%) and export (30%); the two fractions are explicit experimental assumptions, not locally measured sugarcane coefficients. Planting and unknown-event probabilities no longer cause arbitrary instantaneous biomass losses. A focused mass-transfer regression test was added.
- The objective no longer counts the same residual-head output twice as both `dynamics` and `residual`. `dynamics_weight` defaults to zero, and config validation now rejects nonzero values until an independent process-closure loss is implemented; the normalized residual regularizer remains active. Regression assertions were added.
- These are code-level corrections only. The new tests have **not** been executed in the current GitHub-only editing session. R1/R2 remain NOT PASSED, and the 70/30 event allocation must be calibrated or replaced using crop-specific evidence before scientific interpretation.

## Harvest allocation parameterization (2026-12-10; not yet runtime-verified)

- Canopy-removal fraction and residue-return fraction are now explicit `RadiantConfig` parameters, validated in [0,1] and passed through the model to the process step. Defaults remain provisional placeholders, not calibrated constants. Tests check custom allocation values and invalid configuration.
- Scientific limitation: APSIM-Sugarcane tracks multiple living biomass pools and separate senescent/residue pools, whereas RADIANT currently has one aggregate above-ground biomass state plus one residue state. The present two-fraction transfer is therefore only bookkeeping, not a crop-specific harvest/partitioning model.

## Additional water-balance correction (2026-12-10; not yet runtime-verified)

- Root-zone actual ET is now capped by available water above the model's 0.02 volumetric lower bound plus same-day infiltration. A `water_balance_error_mm` diagnostic now reports the continuous-step balance after infiltration, actual ET, drainage and runoff; an extreme-ET regression assertion was added.
- This diagnostic excludes subsequent event jumps and learned residual corrections by design. It does not establish full soil-column or surface-pool conservation. The new test has not been executed; R1.3 remains NOT PASSED.

## Senescence and event mass-transfer correction (2026-12-10; not yet runtime-verified)

- Senesced biomass now transfers from live B into the simplified dead/brown pool; first-order decay is represented explicitly as an outflow. Continuous biomass-balance and event-jump balance diagnostics were added, with regression tests for senescence transfer and canopy-removal/export closure.
- This still collapses attached senescent tissue and surface trash into one pool, unlike APSIM-Sugarcane's more detailed pools. Pool caps can also create balance error and must be monitored. Tests have not been executed; R1.3 remains NOT PASSED.

## CI wiring (2026-12-10)

- Added `.github/workflows/radiant-cpu-tests.yml` to run the RADIANT pytest suite, package compilation, and independent-twin smoke on relevant pushes/PRs using CPU PyTorch.
- GitHub currently exposes no workflow run for the latest commit, so CI has **not** verified this patch set. Do not treat workflow-file presence as a passing test.

## State-conditioned discrepancy correction (2026-12-10; not yet runtime-verified)

- The residual head previously received a zero placeholder instead of the evolving physical state. The daily rollout now supports a residual callback, and RADIANT computes each discrepancy correction from the current state, that day's forcing, and encoder context. A regression test checks that the callback sees evolving states and that conflicting residual inputs fail closed.
- This improves the residual interface but does not make the correction a physical process term. It remains a bounded learned discrepancy and must be regularized/ablated; mass-balance diagnostics are computed before this correction.

## 2026-12-10 physical-integrity follow-up (not runtime-verified)

- Irrigation event intensity is now represented as an explicit 25 mm input flux in the root-zone water balance; the former direct post-step soil-moisture increment was removed. The flux is exposed in diagnostics and a balance regression test was added.
- The learned discrepancy correction is now masked away from standing biomass, root-zone water and residue stocks. It can only adjust biochemical/memory states (Cab, Cw, flood-memory); this avoids unaccounted source/sink changes in the conserved stocks.
- These are structural corrections, not proof that the water/biomass model is calibrated. The irrigation amount and canopy-removal fractions remain provisional. New tests are not executed in this session; R1 remains NOT PASSED.

## Code present and exercised

- Data/config/solar: `RadiantConfig`, irregular `TokenBatch` validation, fail-closed source-column exclusions, NOAA solar-angle implementation, read-only HLS zarr adapter requiring manifest/hash declaration and farm-mask attestation; S1 merge adapter requires explicit source hash and converts dB to linear power. Seven weather drivers (including `u2`) are carried/hashed; the current process RHS consumes Rs, temperatures, P and ET0, while `u2` is only encoder/context input (not yet used in ET0 computation). Adapter integration against the owner archive and official manifests is **not run**.
- Physics/model: bounded state/trait transforms, differentiable daily growth/water step and rollout, WCM in linear power, compact time-aware Transformer encoder, event and contamination heads, causal prefix / free rollout APIs. These are code-present, not scientifically validated; water-conservation and exact causality gates remain untested.
- Observation: optional `prosail==2.0.5` oracle integration, SRF container, optical MLP, disjoint train/validation/test API, finite-difference gradient diagnostic, and a fail-closed two-gate unlock. No official sensor SRFs, 100k independent oracle test fit, emulator RMSE gate, or gradient-correlation gate was run. **Optical physics loss remains locked.**
- Learning/evaluation: separately named objective terms; random, block, sensor, band and terminal-holdout masks; CPU trainer/checkpoint/log/manifest; locked-split validator, paired cluster bootstrap, real-input preflight, conformal calibration and status-labelled output writer. The trainer was smoke-run for one epoch only with a test-only decoder whose gate flag is mocked; it is not an emulator/model result.
- Twin: independent synthetic canopy/bucket generator for software/shape smoke only. It is not calibrated to crop process truth, does not use real weather/acquisition cadence, and has no identifiability/event/contamination recovery report.
- CLI: `twin-smoke` and `real-preflight`; no full-data train/evaluate command is enabled.

## Verification executed

- `python -m pytest -q scratch/experimental_wcfm/radiant/tests`: **11 passed**; environment was repo `.venv` (Python 3.11/Torch), not the owner's prescribed `geo` environment.
- `python -m compileall -q scratch/experimental_wcfm/radiant`: ran successfully.
- `PYTHONPATH=scratch/experimental_wcfm python -m radiant twin-smoke --pixels 4 --days 90 --seed 42`: returned `OK`, synthetic-only. This is not a scientific performance benchmark.
- `scratch/audit/physics_audit.py` targeted at the RADIANT physics/model/loss/trainer/evaluation files: 0 findings after forecast evaluation was made to require disjoint groups. This does not replace the independent physics-auditor review.
- Manual one-epoch trainer smoke with a test-only 15→8 decoder passed after fixing the trait broadcasting shape; generated outputs were in a temporary directory and removed automatically.
- Manual PROSAIL oracle smoke from the prior session returned 2101 finite spectral samples for four factors when `rsoil0=.5` was supplied. It did not exercise SRF convolution, emulator training, gradients or any R0 acceptance gate.

## Gates and blockers

- **R0: NOT PASSED.** No owner archive was mounted/authorized in this sandbox; no official SRFs; no HLS/S1 adapter integration tests; no independent 100k oracle RMSE/gradient tests. Emulator unlock remains false except in isolated test fixtures.
- **R1: PARTIAL / NOT PASSED.** State/process/twin code and finite/bounds smoke exist. Conservation at `1e-5 mm/day`, monotone `f_W` derivative, 6-year stability, identifiability, and approved twin-seed evaluation are not demonstrated.
- **R2: PARTIAL / NOT PASSED.** Latent event/contamination heads and simple QA likelihood exist. Signed event semantics, no-calendar audits, event precision/recall, cloud/shadow AUC, anomaly-to-cloud absorption and contamination ablations are not demonstrated.
- **R3: PARTIAL / NOT PASSED.** Model, objective, masking, trainer and one-epoch plumbing smoke exist; no 64-pixel/365-day gated R0 training, no loss-down acceptance criterion, no `1e-6` causal invariance test, no independent ablation matrix, and no reviewed manifest/checkpoint.
- **R4: NOT PASSED.** WCM code is present but cross-sensor testing and zero-canopy/angle gates are absent; thermal is intentionally disabled, not implemented.
- **R5: BLOCKED.** No approved real inputs/provenance, locked spatial IDs, embargo, cloud-degradation threshold, preregistration, authorization, baselines or holdout arrays. No real metric was computed. In particular, measurable improvement on a real-data holdout has **not** been shown.
- **R6: BLOCKED.** No calibration block, authorized locked test, alert alpha, LORD/SAFFRON or independent field labels. Conformal utility code alone is not anomaly calibration evidence.

Open owner decisions remain: spatial block IDs (the 32 fields are one contiguous estate), embargo, cloudy-scene policy, numeric kill thresholds/cloud tolerance, SRF/provenance, Stage-1/2 source declarations and whether RADIANT remains experimental. No long training or locked-test access was performed. An independent physics-auditor verdict is unavailable here; the package must not be declared READY TO TRAIN or accepted.


## CI verification update (2026-12-10; GitHub Actions)

- Latest CPU workflow run: [run #20](https://github.com/Mahdikalantari555/PINN/actions/runs/48562057556) on commit `c2c07fd9a865bb342cbb9e33a54cc77a19c11d84`.
- Result: **PASS** — 19 RADIANT tests passed; Python compile check passed; `radiant twin-smoke --pixels 4 --days 90 --seed 42` passed.
- The run exposed and led to fixes for: residual-head input width (77 vs 78), drainage/ET availability ordering and water-budget accounting, and a stale objective weight key (`forecast` vs `masked_observation`). The physics contract was clarified: RADIANT embeds the process equations in the forward state transition, so a separate positive auxiliary physics-loss weight is not required for this specific C4 check; a disabled/unintegrated physics path still fails the audit.
- Synthetic PIML Lab steps were skipped because `scratch/synthetic_piml_lab/` does not exist yet. The workflow does not claim that lab is implemented.
- This is software/CI verification only. It does **not** pass R0–R6, validate crop coefficients, establish physical validity, or support real-world accuracy/stress claims. R1.3 remains NOT PASSED pending longer-horizon, monotonicity and independent conservation review.


## Validation-completion branch follow-up (2026-12-10; runtime verification pending)

Branch: `feat/radiant-validation-completion`

- Added an explicit per-sequence `group_id` contract to `TokenBatch`; validation rejects missing/empty group identifiers when supplied.
- Corrected forecast evaluation so it selects only declared held-out groups, rejects unregistered groups, requires independent label provenance, and reports per-horizon metrics over held-out sequences rather than averaging all pixels into one pseudo-observation.
- Corrected the forecast state mapping: state index 2 is canopy water (`Cw`); root-zone volumetric water is `theta_root` at index 3.
- Added regression tests for held-out group filtering, root-water indexing, and fail-closed group provenance.
- Corrected the independent synthetic twin's seasonal forcing to use a fixed 365.25-day annual period. The prior implementation stretched one seasonal cycle across the entire requested simulation duration, invalidating multi-year stability experiments.
- The twin now uses its randomized biomass-capacity parameter in its independent growth equation and records the generated RUE, capacity, and initial soil-water parameters as synthetic truth for later recovery/identifiability experiments.
- Added deterministic-seed and annual-periodicity regression tests.

**Verification boundary:** these changes have been committed to the branch, but the test suite has not yet been executed in this editing session. Passing tests would establish software-contract behavior only. R0–R6, PROSAIL/SRF oracle gates, full parameter-recovery evidence, six-year stress-envelope stability, and all owner-local real-data training/evaluation gates remain open. No real-data claim is made.


## Validation CI result (2026-12-10)

- GitHub Actions run `48609922632` completed successfully on commit `9acca7dc122ba4682e1389b72920e988e88d314b`.
- Passing steps: RADIANT pytest suite, package compilation, and independent synthetic-twin smoke. The pytest suite included the group-heldout forecast evaluator checks, root-zone water-state index check, annual forcing reproducibility, synthetic RUE/capacity recovery, and six-year numerical-stability/water-closure test.
- The six-year test now checks finite bounded states plus daily root-zone water and biomass/residue stock-flow closure, including explicit clipping and export outflows. It does **not** establish agronomic validity or calibrated process parameters.
- The branch was synchronized with `main` through merge commit `8dbdf4d1809b4f3c766b3e4328573dde930c54a7`; the RADIANT code tested by run `48609922632` is unchanged by that merge, while the latest merge commit itself has not yet received a separate CI run.

**Open gates remain:** PROSAIL/HLS-SRF oracle accuracy and gradient validation; optical-domain coverage; model-level parameter identifiability (the current twin recovery is an oracle probe with known soil/stress covariates); external independent human auditor review; and owner-local real-data preflight, authorization, training, locked evaluation, and scientific closeout. The RADIANT implementation is still experimental.


## Four-gate validation implementation follow-up (2026-12-10; CI pending)

### Gate A — PROSAIL/HLS spectral response
- Added `radiant.optical_validation.run_optical_validation`: independent Latin-hypercube train/validation/test designs, chunked PROSAIL oracle generation, SRF integration, emulator training, held-out per-band RMSE gate, finite-difference gradient gate, and fail-closed unlock.
- SRF integration now interpolates PROSAIL output to the supplied wavelength grid and uses wavelength-weighted trapezoidal integration. Non-integer wavelength grids are supported.
- Emulator training rejects non-finite/out-of-range reflectance and exact feature-row overlap across train/validation/test.
- Gradient acceptance now checks correlation, sign agreement and relative MAE.
- **Not passed:** official HLS/Sentinel SRF files and a real 100,000-sample PROSAIL oracle run were not available. The added test uses a fake oracle to validate integration mechanics only.

### Gate B — model-level parameter identifiability
- Added `radiant.identifiability` with central finite-difference Jacobians, parameter-scale-aware SVD rank/condition/sensitivity analysis, and bounded least-squares recovery for a caller-supplied forward operator.
- Added a process-level fit to independent twin fAPAR. The controlled process fit reaches full local rank under coupled ET feedback; a separate fAPAR-only Beer–Lambert test correctly flags SLA/extinction as non-identifiable from their product alone.
- **Not passed:** no independent HLS observation fit or neural RADIANT parameter recovery was executed. The existing independent-twin oracle recovery remains a separate software probe with known latent covariates.

### Gate C — stock-flow conservation
- The process now exposes continuous and event stock-cap outflows, continuous/event/final biomass-residue closure residuals, and water-balance flux components.
- Added adversarial tests covering high stocks, harvest, irrigation and clipping.
- **Pending CI:** the declared software closure tolerance is 5e-4. This does not calibrate harvest/residue coefficients or prove crop-model validity.

### Gate D — independent audit
- Added `scratch/audit/radiant_independent_audit.py`, which independently reimplements the candidate's scalar growth, senescence, harvest, stock-clipping and water-balance equations, then compares reconstructed states against candidate outputs.
- Added the scalar audit to the CPU GitHub Actions workflow and documented an external reviewer sign-off record in `Research/physics_registry/radiant_validation_gates.md`.
- **Boundary:** this is an independent executable cross-check within the repository, not an external human review. External sign-off remains outstanding.

### Claim boundary
The four implementation tracks now have code paths and regression coverage, but Gates A and B remain scientifically NOT PASSED until real oracle/independent-observation reports exist. Gate C's software conservation contract and Gate D's internal executable audit passed CPU CI run 48614994277. External human reviewer sign-off remains outstanding. No real-data training or locked holdout evaluation was run.


## Four-gate implementation CI closeout (2026-12-10)

- GitHub Actions run `48614994277` passed on branch head `1f7ebdb50d0bfd2a527525e27c50366b4b1cf114`.
- Passed steps: RADIANT pytest suite, package compilation, synthetic twin smoke, and independent scalar-equation audit.
- Coverage includes NumPy 1.x/2.x SRF integration compatibility, non-integer SRF wavelength interpolation, provenance-aware CSV SRF loading, optical split leakage rejection, process-level parameter recovery/identifiability, fAPAR-only SLA/extinction degeneracy, one-step cap/harvest closure, and six-year daily biomass/residue/water closure.
- The six-year test uses a 1e-3 absolute software tolerance for float32 state/flux arithmetic; the adversarial one-step audit uses 5e-4. These are numerical accounting tolerances, not agronomic error tolerances.
- **Still scientifically open:** official sensor SRF provenance and 100k PROSAIL oracle/gradient report; independent HLS/field parameter recovery; external human auditor sign-off; owner-local real-data training and locked evaluation.

## Fail-closed train CLI + owner authorization (2026-12-10; `geo`-verified)

- Owner authorization recorded in `Research/41_RADIANT_Training_Authorization_2026-12-10.md`: split protocol = **group+year disjoint** (`RadiantSplit`); a pixel-only split within the same fields/years was explicitly not adopted (per `Research/35_` it would be at most L1 in-model, not L2 relative). Scope authorized now = preflight + fail-closed CLI + tests; real training only after the record's Conditions precedent.
- Added `radiant train --manifest … --out-dir … [--epochs N] [--seed S] [--physics-weight λ]` to `cli.py`. It verifies input hashes (preflight), the authorization record, the locked split manifest, official SRF presence, the exact `u2` weather-unit contract, SAR-disabled status, λ/epochs sanity, and always the pending real-training wiring blocker; it writes `radiant_train_status.json/.md` and exits 2 while blocked. **No training, checkpoint or metric is produced.** Nonzero λ is rejected because `dynamics_weight` is reserved at 0 (`config.py` validate) until an independent process-closure loss exists.
- Fixed `write_blocked_report` markdown to print the actual preflight status instead of unconditional `BLOCKED` (JSON was already correct).
- Verified in the owner `geo` env (Python 3.11.18), superseding the earlier `.venv`-only counts: `pytest scratch/experimental_wcfm/radiant/tests -q` → **39 passed** (32 existing + 7 new fail-closed CLI tests in `tests/test_cli_train_blocked.py`); `twin-smoke --pixels 32 --days 365 --seed 42` → OK, synthetic only, shape `[32,42,8]`; targeted `physics_audit.py` on `cli.py`/`evaluation.py` → 0 findings; `real-preflight` on the declared Stage-1 tensor / field timeseries / farm mask / S1 features → `READY_FOR_OWNER_AUTHORIZATION` (preflight only — not training approval, split approval still required).
- End-to-end `radiant train` on that preflight manifest returned exit 2 `BLOCKED` with blockers: locked split manifest absent, official SRF absent, `u2` contract mismatch (Stage-1 `wind` verified from the Open-Meteo payload as `wind_speed_10m_max` in **km/h**, mean 21.166 over 2020–2025, identical across fields — not 2 m mean wind in m/s), and real-training wiring not implemented. Authorization-record and SAR-disabled gates passed; no checkpoint or metric file was written.
- **Boundary unchanged:** no physics equation/parameter/loss changed (data-plumbing gate only, per `skills/physics-research-first` §1); R0–R6 remain NOT PASSED; optical loss locked; SAR disabled (no incidence column in `s1_features.csv`); baselines (calendar climatology, persistence) not implemented in the radiant package; independent human `physics-auditor` sign-off still outstanding — the implementing agent does not self-certify `READY TO TRAIN`. Claim today: **L1 in-model (synthetic only)**; no real-data metric exists.
