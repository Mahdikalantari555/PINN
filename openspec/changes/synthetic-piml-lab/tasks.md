# Implementation Tasks — Synthetic PIML Remote Sensing Laboratory

**Status:** active implementation; core foundation and first baseline are software-verified, but no PINN application is complete. Checkboxes below distinguish implemented slices from remaining work.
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
- [x] 1.2 Implement deterministic independent RNG streams for process truth, sensor effects, missingness and sampling.
- [ ] 1.3 Generate latent trajectories for biomass, LAI, soil moisture, vegetation indices, ET and phenological phase.
- [ ] 1.4 Generate controlled normal growth, water/heat/nutrient stress, drought, irrigation and harvest scenarios.
- [x] 1.5 Add initial pixel-level spatial heterogeneity and configurable crop domains; environment-domain breadth remains open.
- [ ] 1.6 Add observation corruption: sensor noise/bias, clouds, shadows, missing dates and irregular cadence.
- [ ] 1.7 Add idealized optical, thermal and SAR observation operators with explicit fidelity labels.
- [ ] 1.8 Implement truth-isolated train/evaluation dataset views and an explicit active-learning oracle.
- [x] 1.9 Add deterministic config/observation hashes and JSON run manifests; simulator version/provenance registry remains open.
- [x] 1.10 Add small deterministic CLI generation and CPU smoke tests.

## Phase 2 — Physics equation library

- [x] 2.1 Create the first equation evidence dossier for the RUE growth module (`Research/physics_registry/synthetic_rue_growth.md`), including units, sources, assumptions, input roles, validity limits, identifiability and falsification tests. Registry coverage for other modules remains open.
- [x] 2.2 Implement an initial RUE, PAR/APAR and Beer-Lambert light-interception module; crop calibration and independent validation remain open.
- [x] 2.3 Implement a minimal root-zone bucket with ET limitation, runoff and closure diagnostics; drainage and other fluxes remain open.
- [x] 2.4 Add a daily FAO-56 ET0 function (requires explicit radiation, humidity, wind and pressure) plus a simplified energy-limited ETa/LE/H closure module. This is not a full surface-energy-balance or satellite ET model.
- [x] 2.5 Implement a simplified thermal-time phenology module; crop-specific validation remains open.
- [x] 2.6 Implement initial NDVI/SAVI-to-latent-fAPAR calibration diagnostics with train/validation seed separation and independent-twin domain holdouts. These are synthetic-supervised probes only; real VI–LAI/fAPAR calibration and sensor/soil domain limits remain open.
- [ ] 2.7 Implement temporal and spatial constraint operators.
- [ ] 2.8 Add sensor observation model contracts and unit conversions.
- [x] 2.9 Add initial unit/bounds, limiting-case, sign/monotonicity and water/energy-closure tests for implemented equations; gradient and broad independent reference-solution coverage remain open.
- [ ] 2.10 Add parameter identifiability probes and reject/freeze unidentifiable parameters.

## Phase 3 — Shared experiment engine

- [ ] 3.1 Implement config-driven experiment runner and application registry.
- [ ] 3.2 Complete deterministic random, temporal, spatial, crop, environment and sensor splitters. (Field-group and chronological temporal split helpers exist.)
- [ ] 3.3 Add grouped split guards for correlated pixels, fields and same-day multi-sensor observations.
- [ ] 3.4 Implement label budgets 0/1/5/10/25/50/100% with task-validity checks for 0%.
- [ ] 3.5 Implement independent data/physics/temporal/spatial/sensor/regularization loss toggles.
- [ ] 3.6 Implement baseline registry: analytical, classical ML, conventional NN, semi/self-supervised, PIML and hybrid. (Only initial NDVI interpolation/persistence baselines exist.)
- [ ] 3.7 Match tuning, data access, compute and stopping budgets across baseline families.
- [x] 3.8 Implement common regression metrics and paired multi-seed aggregation with descriptive paired RMSE effects for NN / correctly signed PIML / misspecified-physics arms, in-domain and independent-generator holdouts. Statistical inference, uncertainty calibration and confidence intervals remain open.
- [ ] 3.9 Save checkpoints, configs, split manifests, runtime and peak-memory metadata.
- [x] 3.10 Add a matched wrong-sign APAR-growth negative control to the trainable synthetic PIML comparison and a paired multi-seed evaluator. Broad negative-control families, parameter recovery and formal identifiability tests remain open. Initial metamorphic tests exist for RUE radiation response, bucket closure, drought response and monotonic thermal-time phase.

## Phase 4 — Initial application vertical slice

- [x] 4.1 Implement analytical RUE baseline, train-seed-only calibration, sensitivity/cross-generator evaluators, oracle-vs-observation-proxy parameter-recovery diagnostic, and matched trainable NN vs simplified physics-regularized PIML prototype. Performance and physical validity remain weak/unvalidated; not a completed PINN.
- [x] 4.2 Implement a first phenology-stage-aware, peer-relative anomaly baseline; expert labels, spatial context and independent validation remain open.
- [x] 4.3 Add NDVI reconstruction evaluation for contiguous gaps of multiple lengths and interior/start/end positions, with interpolation/persistence baselines. Trainable reconstruction and real-data evaluation remain open.
- [ ] 4.4 Add analytical and conventional neural baselines for each application.
- [ ] 4.5 Add application-specific physical losses and independent loss ablations.
- [ ] 4.6 Evaluate across noise, missingness, stress severity, parameter shifts and held-out domains.
- [x] 4.7 Report first failure cases: current RUE/PIML physics term does not improve independent-generator transfer; wrong-sign physics is indistinguishable in the short smoke; isotonic NDVI/SAVI mappings fail independent-twin transfer. Broader stress/noise and application-specific failure analysis remains open.
- [ ] 4.8 Verify CPU runtime/memory on the default laptop-scale configuration.

## Phase 5 — Water and energy application

- [x] 5.1 Implement primary and independent-twin water-balance equations with closure diagnostics and tests; hydrology remains simplified.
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
- [x] 7.2 Add an initial synthetic cross-crop and cross-generator transfer probe using matched NN/PIML baselines; domain-adaptation methods and realistic crop/environment holdouts remain open.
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
- [x] 9.4 Software validation suite passes on CPU CI (NumPy run 48621321942: 75 passed / 2 skipped; PyTorch run 48621321871 PASS; static physics-integrity audit reports 0 findings).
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


## Verified implementation snapshot (2026-12-10)

- The initial package is under `scratch/synthetic_piml_lab/`; it is isolated from RADIANT and uses NumPy only.
- Standalone Synthetic Lab CI: [48570255364](https://github.com/Mahdikalantari555/PINN/actions/runs/48570255364) — 33/33 tests, compile, deterministic simulator smoke, NDVI baseline smoke and RUE baseline smoke passed; only NumPy + pytest installed.
- Separate RADIANT CPU CI: [48566167346](https://github.com/Mahdikalantari555/PINN/actions/runs/48566167346) — passed.
- A CI-discovered configuration bug was fixed: healthy simulations shorter than the default stress start day are now allowed; active stress windows outside the simulation are rejected. Regression tests cover both.
- Physics primitives now fail fast on non-finite inputs and negative RUE; tests cover invalid LAI, radiation, RUE and water-balance inputs.
- Field split allocation handles skewed valid fractions without empty partitions; prediction-before-truth ordering is enforced by guard tests.
- Ground truth now distinguishes configured stress exposure from a simulator-derived effective process-limitation proxy. Neither is an independently annotated real stress label.
- Simulator version bumped to 0.2.0 after adding initial water/nutrient/heat-to-canopy observation pathways; nutrient stress has a regression test for lower LAI and NDVI.
- Added closed-form RUE/APAR and Beer-Lambert fAPAR reference tests.
- CI action versions upgraded to Node 24-compatible majors; Dependabot weekly GitHub Actions updates enabled.
- Application 04 has a first analytical RUE baseline with simple temperature/water limitation and VI-based senescence/harvest heuristics. On the default smoke seed it is weak (R² = -0.442; RMSE ≈ 230 g m⁻²); preserve this negative result and improve only with proper multi-seed calibration/holdouts.
- Added a multi-seed RUE evaluator with per-seed metrics and mean/std; it reports robustness but does not tune parameters.
- CI is being split: the Synthetic Lab gets its own NumPy+pytest-only workflow; RADIANT retains the separate PyTorch CPU workflow.
- Current model-facing input has optical reflectance, field-level weather, acquisition mask, day index and crop-domain ID. Truth is a separate evaluation object, not a hard security boundary.
- Current Application 10 baseline uses interpolation and persistence only. The reported metrics are synthetic diagnostic metrics, not scientific evidence of remote-sensing accuracy.

## Newly identified research/engineering backlog

- [ ] Define stress labels as treatment/exposure versus realized physiological impact; current stress mask labels the configured event window, not independently verified plant stress.
- [ ] Couple nutrient/heat/water effects to observable canopy/reflectance pathways; nutrient stress currently primarily changes biomass accumulation.
- [ ] Add scenario-specific controls for planting date, harvest timing, irrigation and management events; avoid a fixed harvest day as the only management event.
- [ ] Calibrate the RUE baseline with training seeds only; report held-out seeds and do not optimize parameters on the default CI smoke seed.
- [ ] Add a second independently formulated synthetic generator (e.g. alternate growth and water equations) for inverse-crime-resistant evaluation.
- [ ] Add metamorphic tests: radiation monotonicity within valid ranges, zero-radiation growth limit, drought forcing response, heat optimum/threshold response, no-stress invariance and mass/water closure.
- [ ] Add misspecified-physics negative controls and parameter-recovery/identifiability experiments before claiming that PINN losses help.
- [ ] Separate simulator treatment labels, physiological stress severity, and observable anomaly labels.
- [ ] Add spatial coordinates/topology and explicit environment → field → pixel → sensor hierarchy.
- [ ] Add irregular acquisition cadence, sensor-specific observation operators, optical QA, thermal and SAR only as separately validated fidelity tiers.
- [ ] Add complete daily ET/energy balance only after defining forcing, units, instantaneous-vs-daily semantics and independent reference solutions.
- [ ] Add uncertainty, calibration and multi-seed confidence intervals to the common experiment result schema.
- [ ] Add neural/PIML baselines with equal tuning/compute budgets; retain classical baselines and failed runs.
- [ ] Add CLI tests for all manifest outputs and ensure generated manifests never include latent truth.
- [ ] Add dependency-free synthetic-lab test command/documentation and verify the split CI workflow on its own run.
