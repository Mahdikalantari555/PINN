# Implementation Tasks — Synthetic PIML Remote Sensing Laboratory

**Status:** all tasks open; planning only. Do not mark a task complete without an artifact and verification evidence.
**Design:** `proposal.md`
**Target:** `scratch/synthetic_piml_lab/`

## Phase 0 — Scope and contracts

- [ ] 0.1 Review proposal against repository architecture and existing RADIANT code; document reuse boundaries.
- [ ] 0.2 Define package API, tensor schema, units convention, config format and versioning.
- [ ] 0.3 Define task contracts for all ten applications (inputs, targets, labels, losses, baselines, splits, metrics).
- [ ] 0.4 Define simulator truth/observation separation and prove train code cannot access evaluation truth.
- [ ] 0.5 Define CPU default budget, deterministic seed policy and artifact/manifest schema.
- [ ] 0.6 Add claim labels to generated reports: software validation, synthetic validation, real-world validation (not covered).

## Phase 1 — Core simulator and dataset

- [ ] 1.1 Implement hierarchical environment → field → pixel → sensor data model.
- [ ] 1.2 Implement deterministic independent RNG streams for process truth, sensor effects, missingness and sampling.
- [ ] 1.3 Generate latent trajectories for biomass, LAI, soil moisture, vegetation indices, ET and phenological phase.
- [ ] 1.4 Generate controlled normal growth, water/heat/nutrient stress, drought, irrigation and harvest scenarios.
- [ ] 1.5 Add spatial heterogeneity and configurable crop/environment domains.
- [ ] 1.6 Add observation corruption: sensor noise/bias, clouds, shadows, missing dates and irregular cadence.
- [ ] 1.7 Add idealized optical, thermal and SAR observation operators with explicit fidelity labels.
- [ ] 1.8 Implement truth-isolated train/evaluation dataset views and an explicit active-learning oracle.
- [ ] 1.9 Add dataset manifests with config hash, simulator version, seeds and provenance.
- [ ] 1.10 Add small deterministic CLI generation and CPU smoke tests.

## Phase 2 — Physics equation library

- [ ] 2.1 Create equation registry with units, symbols, assumptions, bounds and source/provenance fields.
- [ ] 2.2 Implement RUE, PAR/APAR and light-interception module.
- [ ] 2.3 Implement soil-water balance with explicit fluxes and conservation diagnostics.
- [ ] 2.4 Implement ET / surface-energy-balance module with instantaneous-vs-daily semantics.
- [ ] 2.5 Implement phenology and thermal-time module.
- [ ] 2.6 Implement empirical VI–LAI/fPAR observation relationships with domain limits (not universal-law claims).
- [ ] 2.7 Implement temporal and spatial constraint operators.
- [ ] 2.8 Add sensor observation model contracts and unit conversions.
- [ ] 2.9 Add dimensional, bounds, limiting-case, sign/monotonicity, conservation, gradient and reference-solution tests.
- [ ] 2.10 Add parameter identifiability probes and reject/freeze unidentifiable parameters.

## Phase 3 — Shared experiment engine

- [ ] 3.1 Implement config-driven experiment runner and application registry.
- [ ] 3.2 Implement deterministic random, temporal, spatial, crop, environment and sensor splitters.
- [ ] 3.3 Add grouped split guards for correlated pixels, fields and same-day multi-sensor observations.
- [ ] 3.4 Implement label budgets 0/1/5/10/25/50/100% with task-validity checks for 0%.
- [ ] 3.5 Implement independent data/physics/temporal/spatial/sensor/regularization loss toggles.
- [ ] 3.6 Implement baseline registry: analytical, classical ML, conventional NN, semi/self-supervised, PIML and hybrid.
- [ ] 3.7 Match tuning, data access, compute and stopping budgets across baseline families.
- [ ] 3.8 Implement common metrics, multi-seed aggregation, uncertainty and calibration reports.
- [ ] 3.9 Save checkpoints, configs, split manifests, runtime and peak-memory metadata.
- [ ] 3.10 Add negative controls, misspecified-physics experiments and metamorphic tests.

## Phase 4 — Initial application vertical slice

- [ ] 4.1 Implement Application 04: RUE-informed biomass/growth modelling.
- [ ] 4.2 Implement Application 05: phenology-aware anomaly detection.
- [ ] 4.3 Implement Application 10: NDVI trajectory reconstruction.
- [ ] 4.4 Add analytical and conventional neural baselines for each application.
- [ ] 4.5 Add application-specific physical losses and independent loss ablations.
- [ ] 4.6 Evaluate across noise, missingness, stress severity, parameter shifts and held-out domains.
- [ ] 4.7 Report failure cases and where physical constraints degrade performance.
- [ ] 4.8 Verify CPU runtime/memory on the default laptop-scale configuration.

## Phase 5 — Water and energy application

- [ ] 5.1 Implement and verify soil-water balance reference cases.
- [ ] 5.2 Implement Application 09: ET estimation.
- [ ] 5.3 Separate instantaneous latent heat flux from daily ET depth.
- [ ] 5.4 Add energy-closure and water-balance residual tests.
- [ ] 5.5 Compare analytical, neural, physics-informed and hybrid estimators.

## Phase 6 — Label-efficient learning

- [ ] 6.1 Implement Application 01: semi-supervised learning.
- [ ] 6.2 Implement Application 02: few-shot adaptation across crop/field/environment domains.
- [ ] 6.3 Implement Application 03: physics-based self-supervision.
- [ ] 6.4 Add label-efficiency curves and downstream stress-detection evaluation.
- [ ] 6.5 Verify zero-label modes do not access hidden synthetic labels.

## Phase 7 — Advanced applications

- [ ] 7.1 Implement Application 06: optical/thermal/SAR fusion and missing-modality robustness.
- [ ] 7.2 Implement Application 07: physics-informed transfer/domain adaptation.
- [ ] 7.3 Implement Application 08: active learning with logged synthetic oracle queries.
- [ ] 7.4 Add sensor-, crop- and environmental-domain holdouts.
- [ ] 7.5 Test negative transfer and deliberately mismatched physical assumptions.

## Phase 8 — Research dashboard

- [ ] 8.1 Define stable experiment/result API before UI work.
- [ ] 8.2 Build application and scenario selection.
- [ ] 8.3 Add simulator/physical parameter controls and label-budget controls.
- [ ] 8.4 Add model/loss selection and run configuration.
- [ ] 8.5 Add experiment progress, loss-component and resource inspection.
- [ ] 8.6 Add ground-truth/prediction visualization with explicit synthetic labels.
- [ ] 8.7 Add model comparison, ablation views and exportable reports.
- [ ] 8.8 Ensure every GUI action can be reproduced by a CLI/config run.

## Phase 9 — Acceptance and research audit

- [ ] 9.1 All ten applications run independently without external data/API/network access.
- [ ] 9.2 Each application has a physical scenario and conventional baseline.
- [ ] 9.3 Truth isolation, reproducibility, split integrity and loss ablations pass.
- [ ] 9.4 Software validation suite passes on CPU CI.
- [ ] 9.5 Synthetic scientific validation includes parameter recovery, domain shift and negative controls.
- [ ] 9.6 Audit claims and UI labels; no synthetic result is described as real-world accuracy.
- [ ] 9.7 Document unresolved assumptions, simulator limitations and real-world validation requirements.

## Cross-cutting research safeguards

- [ ] Independent generator/model formulations to avoid inverse crime.
- [ ] Identifiability and parameter-correlation reports before interpreting fitted parameters.
- [ ] Predictive uncertainty and calibration assessment.
- [ ] Metamorphic tests for physically expected perturbation responses.
- [ ] Negative controls for wrong/irrelevant physical constraints.
- [ ] Comparable tuning and compute budgets; failed runs retained in reports.
- [ ] Sensor-fidelity tier labels; no claim of official sensor fidelity without validated operators.
- [ ] Synthetic-to-real transfer remains a hypothesis until independently tested on real data.


## Initial implementation progress (2026-12-10; software-verified)

- [x] Deterministic independent RNG streams for process, sensor noise, clouds and missingness.
- [x] First hierarchical field/pixel/time simulator with biomass, LAI, root-zone water, ET, phenology, optical reflectance and NDVI/SAVI/EVI latent truth.
- [x] Controlled normal, water-deficit, heat, nutrient and harvest scenarios; water/heat scenarios perturb environmental forcing rather than applying arbitrary direct state decrements.
- [x] Initial idealized optical observation corruption with sensor noise, clouds and missing acquisitions.
- [x] Separate model-facing observation type and evaluator-only truth type/accessor.
- [x] Initial CPU CLI smoke and unit tests for determinism, truth separation, stress response, RUE monotonicity and root-zone bucket closure.
- [ ] Expand environment/field/pixel/sensor schemas; add QA/cloud and missingness evaluation labels, sensor-specific operators, irregular cadence, and dataset manifests.
- [ ] Validate the simplified simulator independently and address identifiability/inverse-crime safeguards before using it as a benchmark.
