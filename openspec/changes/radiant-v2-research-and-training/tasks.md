# RADIANT v2 — Gated Research, Repair, and Training Tasks

**Rule:** Do not skip gates. Every completed item needs a commit/artifact/test reference. Keep full real-data runs owner-executed on the local workstation. A task being listed is not authorization.

## Phase 0 — Research and preregistration (G0; no real-data diagnostics)

- [ ] 0.1 Read `AGENTS.md`, `ARCHITECTURE.md`, RADIANT v0.1 spec/status, and all relevant OpenSpec gates.
- [ ] 0.2 Read `skills/physics-research-first/SKILL.md` and `skills/physics-integrity-audit/SKILL.md`.
- [ ] 0.3 Complete the literature review and maintain source log with papers actually inspected.
- [ ] 0.4 Create a physics evidence dossier for every equation/observation operator/objective term used by the proposed v2 model.
- [ ] 0.5 Define observed/forcing/latent/derived/proxy/unavailable variables and units for the current dataset profile.
- [ ] 0.6 Perform preliminary parameter-count, observation-sensitivity, and identifiability analysis; specify which parameters are fixed/tied/estimated.
- [ ] 0.7 Preregister tasks, target rows, splits, masks, baselines, seeds, compute budget, acceptance and kill thresholds.
- [ ] 0.8 Record owner decisions for any RADIANT-specific data access/training authorization; existing G1 scope is not blanket permission.
- [ ] 0.9 Implement a diff-based CI/PR guard over an explicit physics-sensitive path registry; fail when physical code changes lack a matching evidence dossier, architecture update, or reviewed waiver.

## Phase 1 — Current-code audit and physics repair plan

- [ ] 1.1 Re-run static audit and inspect all RADIANT source at current HEAD.
- [ ] 1.2 Verify ordered `theta_wp < theta_fc` parameterization and boundary behavior.
- [ ] 1.3 Verify canopy-removal jump decreases live biomass and transfers the declared fraction to residue; correct planting/reset semantics separately.
- [ ] 1.4 Verify all config parameters are actually consumed; remove or wire `fapar_k`, `daily_dt_days`, and unused forcing variables.
- [ ] 1.5 Close the root/surface water balance with explicit ET, drainage, runoff, infiltration, overflow, and unknown-management assumptions.
- [ ] 1.6 Verify RUE/APAR/LAI unit conversion from source and tests; do not assume the current SLA scaling is correct.
- [ ] 1.7 Check event head temporal localization, event signs, sparsity, and identifiability on independent synthetic data.
- [ ] 1.8 Add an actual S1 VV/VH encoder path before claiming S1 fusion; otherwise keep S1 disabled.
- [ ] 1.9 Verify optical geometry and official HLS SRF mapping; prohibit default angles in the physical observation path.
- [ ] 1.10 Verify all process/observation losses use matching units, masks, timestamps, and target provenance.
- [ ] 1.11 Produce a defect register with severity, evidence, minimal correction, and regression tests.

## Phase 2 — Independent synthetic twin and physics contracts

- [ ] 2.1 Build an independent crop-process twin with randomized traits, weather, irregular HLS-like dates, noise, missingness, cloud/shadow/dust, and signed events.
- [ ] 2.2 Ensure the twin does not import candidate RADIANT physics/model/decoder to generate truth.
- [ ] 2.3 Create disjoint train/validation/test seed and parameter-draw partitions.
- [ ] 2.4 Add unit, dimensional, bounds, limiting-case, monotonicity, conservation, and stability tests for each physical kernel.
- [ ] 2.5 Add NumPy/PyTorch parity and autograd-vs-finite-difference tests where applicable.
- [ ] 2.6 Run identifiability/profile tests; freeze, tie, or remove non-recoverable parameters.
- [ ] 2.7 Test event timing/size recovery and cloud-to-event confusion.
- [ ] 2.8 Test six-year process stability and sensitivity across the declared forcing envelope.
- [ ] 2.9 Independent physics-auditor review; resolve all HIGH findings.

## Phase 3 — Observation operators and modality fusion

- [ ] 3.1 Verify official HLS band metadata and sensor spectral response functions for L30 and S30.
- [ ] 3.2 Generate independent PROSAIL oracle train/validation/test samples with documented parameter priors and SRF convolution.
- [ ] 3.3 Train emulator; report per-band error, domain coverage, extrapolation behavior, and gradient correlation.
- [ ] 3.4 Enable optical physical likelihood only after all emulator/oracle gates pass.
- [ ] 3.5 Implement and test distinct L30/S30 observation heads or a justified harmonized representation.
- [ ] 3.6 Implement S1 modality encoder and WCM likelihood only after Stage-2 provenance, orbit, angle, and alignment pass; otherwise record disabled.
- [ ] 3.7 Keep thermal disabled unless corrected LST and meteorological contracts are independently verified.
- [ ] 3.8 Verify observation uncertainty and contamination calibration on synthetic held-out scenes.

## Phase 4 — Model-family benchmark and selection

- [ ] 4.1 Implement capacity-matched data-only MLP/GRU/GRU-D baselines.
- [ ] 4.2 Implement compact TCN/SSM candidate.
- [ ] 4.3 Implement compact Transformer candidate.
- [ ] 4.4 Implement process-only, physics-feature, physics-objective, hybrid-process, and observation-assimilation arms.
- [ ] 4.5 Compare one-shot encoder inference against explicit observation-time updates.
- [ ] 4.6 Run identical synthetic tasks/splits/seeds/budgets across all candidates.
- [ ] 4.7 Select candidate by preregistered metrics, uncertainty, identifiability, and CPU cost—not architecture preference.
- [ ] 4.8 Publish model-selection report including negative/null results.

## Phase 5 — CPU training pipeline and data preflight (local-safe)

- [ ] 5.1 Implement `train-real`, `evaluate-real`, and `resume` CLI commands with explicit dataset profile and run directory.
- [ ] 5.2 Resolve paths from config/environment; do not embed workstation absolute paths in code.
- [ ] 5.3 Implement chunked Zarr reads and deterministic sampling; bound peak RAM and CPU threads.
- [ ] 5.4 Add read-only data preflight: source hashes, variable names, units, CRS/grid, QA, coverage, duplicate dates, missingness, farm masks.
- [ ] 5.5 Add split preflight: same-day L30/S30 grouping, spatial blocks, embargo, no pixel/farm/time leakage.
- [ ] 5.6 Add train-only normalization/calibration and prove validation/test rows cannot affect it.
- [ ] 5.7 Add checkpoint/resume with optimizer, scheduler, RNG, sampler, and manifest state.
- [ ] 5.8 Add run manifest, per-epoch loss components, prediction Parquet, baseline artifact references, and resource telemetry.
- [ ] 5.9 Add bounded smoke tests on synthetic fixtures; do not use real test rows for tuning.
- [ ] 5.10 Run physics-integrity static/runtime audit and independent `physics-auditor`; require `READY TO TRAIN`.

## Phase 6 — Authorized real-data training on owner's machine

**This is an actual training phase, not a documentation-only placeholder. It remains BLOCKED until all prerequisites are satisfied.**

- [ ] 6.1 Verify the owner-local HLS Zarr path from the current Stage-0 data contract; verify read-only access and SHA-256.
- [ ] 6.2 Verify the Stage-1 weather manifest if weather is enabled; absent variables remain absent. Verify Stage-2 S1 only if separately declared and hashed.
- [ ] 6.3 Freeze the temporal split candidate (2020–2023 train / 2024 validation / 2025 test) plus owner-approved spatial block IDs and embargo; store immutable split manifest.
- [ ] 6.4 Reproduce persistence/calendar-interpolation baselines under the exact same observation masks and split rows.
- [ ] 6.5 Run bounded CPU smoke on a small training subset; verify loss descent, gradients, checkpoint/resume, and memory envelope.
- [ ] 6.6 Obtain explicit RADIANT-specific owner authorization for the real-data train/validation workflow; existing G1 D2–D8 scope alone is insufficient.
- [ ] 6.7 Confirm locked test remains sealed from training, early stopping, hyperparameter selection, and model selection.
- [ ] 6.8 Train selected RADIANT v2 candidate on real 32-farm training data, with at least three seeds and early stopping on validation only.
- [ ] 6.9 Train strongest matched data-only baseline(s) with the same splits, rows, seeds, and comparable budget.
- [ ] 6.10 Run locked 2025/spatial-block evaluation only under separate explicit owner authorization; no test-driven tuning.
- [ ] 6.11 Produce paired bootstrap intervals, subgroup errors, uncertainty calibration, data-efficiency curves, runtime/RAM, and prediction-level outputs.
- [ ] 6.12 Save immutable checkpoints, training logs, configs, manifests, split hash, source/data hashes, git SHA, and exact commands under ignored run root.
- [ ] 6.13 Run independent post-training physics audit and review all failures/negative results.
- [ ] 6.14 Update `implementation-status.md`, `ARCHITECTURE.md`, `MEMORY.md`, and `done.md` only with verified local artifacts and actual gate status.

## Phase 7 — Scientific interpretation and closeout

- [ ] 7.1 Quantify which physics terms improved, harmed, or did not change held-out reconstruction/forecast skill.
- [ ] 7.2 Quantify identifiable parameter combinations and unresolved latent-state ambiguity.
- [ ] 7.3 Evaluate robustness to missing acquisitions, cloud contamination, sensor dropouts, and forcing uncertainty.
- [ ] 7.4 Keep RADIANT experimental; do not promote to production or claim L3 without a separate approved change and independent field labels.
- [ ] 7.5 Publish reproducible research report with all null/negative findings and remaining limitations.

## Completion rule

The change is not complete when code compiles or synthetic smoke passes. It is complete only when Phases 0–5 pass, Phase 6 has been executed on the owner machine with artifacts and authorization, and Phase 7 documents the scientific result. If local data or approval is unavailable, report the exact blocked tasks; never mark them complete.
