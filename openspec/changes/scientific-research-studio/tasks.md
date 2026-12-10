# Implementation Tasks

Tasks are deliberately gated. Do not implement all future modules in one change. Update this checklist with evidence, test commands, and commit references as work proceeds.

## Authorization and scientific boundaries

- [ ] A.1 Confirm applicable G0–G3 status and current owner authorization before any real-data diagnostic, weather fetch, detector change, or production-facing operation.
- [ ] A.2 Preserve the existing PISSM Stage 0–3 data contract and L2 claim ceiling; record any future owner-approved change explicitly.
- [ ] A.3 Keep synthetic fixtures, real archive observations, proxy targets, and independent references separately labeled in all tests and reports.

## G0 — Specification and analytical work (no real-data execution)

- [ ] G0.1 Complete architecture, schema, and interface specifications.
- [ ] G0.2 Define Stage 0–3 compatibility and L2 claim-boundary behavior for PISSM integrations.
- [ ] G0.3 Define hypotheses, split protocols, target provenance, and preregistered metrics before diagnostic runs.
- [ ] G0.4 Separate identifiable parameter combinations from parameters that cannot be uniquely inferred.
- [ ] G0.5 Define daily latent propagation versus sparse acquisition-time observation likelihoods.
- [ ] G0.6 Keep causal nowcast and true future forecasting as separate task contracts.

## G1+ — Authorized diagnostics and implementation

Real-data diagnostics, weather fetching, detector execution, or other owner-gated operations require the applicable current authorization. G0 completion alone is not permission.

## 0. Repository and scientific audit

- [ ] 0.1 Re-read current HEAD and repository instructions; identify active branches and uncommitted/local-only work.
- [ ] 0.2 Inventory current data adapters, manifests, physics modules, models, objectives, runners, tests, and GUI components.
- [ ] 0.3 Classify each existing component: reuse, wrap, refactor, replace, defer.
- [ ] 0.4 Verify current KSC 32-farm dataset inventory, date coverage, sensor products, grids, CRS, QA, and weather coverage only through an authorized, read-only path; otherwise document the blocker and use fixtures.
- [ ] 0.5 Audit target provenance and distinguish observed, derived, proxy, model-derived, and synthetic targets.
- [ ] 0.6 Audit RADIANT physics, observation operators, sensor fusion, state indexing, and evaluator behavior against source.
- [ ] 0.7 Reproduce selected baseline experiments where data access and authorization permit; record blockers where they do not.
- [ ] 0.8 Produce an integration map and unresolved-risk register.

## 1. Core contracts and data platform

- [ ] 1.1 Define versioned dataset-profile schema.
- [ ] 1.2 Define canonical observation, forcing, geometry, feature, target, and reference contracts.
- [ ] 1.3 Define dataset manifest and hashing policy.
- [ ] 1.4 Implement one verified KSC/MPC adapter without hard-coding it into the core.
- [ ] 1.5 Add data validation reports for time, grid, QA, units, duplicates, and missingness.
- [ ] 1.6 Add adapter contract tests using small synthetic fixtures.
- [ ] 1.7 Define feature transformation metadata and leakage classification.

## 2. Task/model/physics/objective contracts

- [ ] 2.1 Define task and prediction schemas.
- [ ] 2.2 Define model interface and capability declarations.
- [ ] 2.3 Define physics process and observation-operator contracts.
- [ ] 2.4 Define objective/loss component contract and diagnostics.
- [ ] 2.5 Define optimizer/training configuration contract.
- [ ] 2.6 Add compatibility validation across task/model/physics/objective combinations.
- [ ] 2.7 Wrap one existing model and one existing physics kernel without moving legacy files.

## 3. Experiment engine

- [ ] 3.1 Define versioned experiment specification schema.
- [ ] 3.2 Implement schema validation and resolved-default serialization.
- [ ] 3.3 Implement CLI dry-run/plan command.
- [ ] 3.4 Implement local CPU runner with wall-time, RAM, thread, and concurrency controls.
- [ ] 3.5 Implement lifecycle, structured logging, cancellation, and failure capture.
- [ ] 3.6 Implement SQLite metadata registry.
- [ ] 3.7 Implement artifact manifest and configurable output root.
- [ ] 3.8 Store per-observation prediction records in Parquet.
- [ ] 3.9 Implement run reproduction from immutable manifest.

## 4. Evaluation foundation

- [ ] 4.1 Define immutable temporal/farm/spatial split manifests.
- [ ] 4.2 Implement leakage checks for forecast origin, preprocessing, target-derived features, and overlapping samples.
- [ ] 4.3 Implement prediction-level MAE/RMSE/R2 and baseline skill.
- [ ] 4.4 Implement per-farm, temporal, sensor, and phenology-stratified metrics.
- [ ] 4.5 Implement paired bootstrap at the correct independent unit.
- [ ] 4.6 Define target-provenance and evidence-tier reporting.
- [ ] 4.7 Add regression tests for the prior aggregate-scalar evaluation failure mode.

## 5. First benchmark vertical slice

- [ ] 5.1 Define NDVI reconstruction task contract and masked-observation protocol.
- [ ] 5.2 Implement persistence baseline.
- [ ] 5.3 Implement interpolation/local-trend baseline where valid.
- [ ] 5.4 Wrap one small MLP or GRU baseline.
- [ ] 5.5 Save prediction-level outputs and all manifests.
- [ ] 5.6 Run multiple seeds under the same split and budget.
- [ ] 5.7 Verify clean CPU reproduction from a run manifest.
- [ ] 5.8 Publish a benchmark report including limitations and failure cases.

## 6. Physics engine validation and contribution studies

- [ ] 6.1 Audit and wrap Radiation, Thermal, and Growth kernels.
- [ ] 6.2 Add units, validity, parameter bounds, assumptions, and diagnostics.
- [ ] 6.3 Add NumPy/PyTorch parity tests for differentiable kernels.
- [ ] 6.4 Add gradient finite-difference checks.
- [ ] 6.5 Add physical invariants and boundary tests.
- [ ] 6.6 Compare data-only, physics-feature, physics-objective, and hybrid-process methods.
- [ ] 6.7 Run module ablations and data-fraction experiments.
- [ ] 6.8 Report positive, null, and negative physical contribution results.

## 7. Advanced scientific capabilities

- [ ] 7.1 Add phenology and water modules after data/parameter validation.
- [ ] 7.2 Add SSM and RADIANT only with task-specific justification.
- [ ] 7.3 Add parameter estimation and uncertainty.
- [ ] 7.4 Add identifiability and sensitivity analysis.
- [ ] 7.5 Add controlled synthetic recovery benchmarks.
- [ ] 7.6 Add symbolic regression behind a plugin interface.
- [ ] 7.7 Add process simulation and scenario specifications.
- [ ] 7.8 Add state estimation/data assimilation with observation update contracts.
- [ ] 7.9 Add digital-twin map and trajectory products.

## 8. GUI and intelligent assistant

- [ ] 8.1 Audit existing Svelte UI and define integration boundary.
- [ ] 8.2 Build dataset explorer on the shared application API.
- [ ] 8.3 Build experiment designer that emits canonical YAML.
- [ ] 8.4 Build queue monitor and comparison workbench.
- [ ] 8.5 Build physics inspector and discovery views.
- [ ] 8.6 Build digital-twin workbench.
- [ ] 8.7 Add assistant-generated experiment proposals with human approval.
- [ ] 8.8 Ensure assistant claims cite run IDs and immutable artifacts.

## 9. Final acceptance and documentation

- [ ] 9.1 Verify no raw data, credentials, or large run artifacts are committed.
- [ ] 9.2 Verify schema migration and backward-compatibility behavior.
- [ ] 9.3 Run unit, integration, scientific, and regression test suites.
- [ ] 9.4 Verify CLI/GUI specification parity.
- [ ] 9.5 Document supported and unsupported claims.
- [ ] 9.6 Update this change with actual implementation status and evidence.
