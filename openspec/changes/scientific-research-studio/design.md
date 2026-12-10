# Design: Scientific Research Studio

## 1. Architecture

Use a modular monolith with the following logical modules:

- domain contracts and registries;
- data profiles, manifests, adapters, and processing;
- feature transformations;
- physics and knowledge kernels;
- tasks, models, objectives, and optimizers;
- experiment orchestration and tracking;
- evaluation and statistical analysis;
- discovery and simulation;
- artifact storage;
- CLI/API/GUI interfaces.

Dependencies point inward. The scientific core must not import GUI, storage-specific clients, or dataset-specific paths.

## 2. Data adaptability

A dataset profile describes source, sensors, bands, units, CRS, grid, temporal support, geometry, weather variables, target provenance, QA, and adapter version. An adapter converts source-specific data into canonical observations and forcing records.

A dataset manifest identifies a concrete immutable snapshot. The platform must not hard-code farm count, sensor set, date range, band order, CRS, or path layout.

## 3. Experiment composition

An experiment composes independently versioned:
- task;
- dataset and target;
- feature pipeline;
- model;
- physics modules and integration strategies;
- objective components;
- optimizer;
- split and evaluation protocol;
- seed and resource budget.

All resolved defaults are serialized before execution. The same spec is usable through CLI, API, and GUI.

## 4. Initial vertical slice

1. Audit repository and data.
2. Define dataset profile/manifest and canonical observation records.
3. Define task/model/physics/objective/evaluation contracts.
4. Build experiment spec schema and validation.
5. Implement CLI runner and local CPU scheduler.
6. Run NDVI reconstruction with persistence/interpolation and one small learned baseline.
7. Persist per-observation predictions, metrics, logs, hashes, and artifacts.
8. Re-run and verify reproducibility.

## 5. Persistence

SQLite stores experiment metadata and run state. YAML/JSON store specifications/manifests. Parquet stores prediction and metric records. Filesystem stores checkpoints, plots, logs, reports, and maps. Storage interfaces remain replaceable.

Raw data and large artifacts are not committed to Git.

## 6. Existing implementation integration

Wrap and characterize existing code before refactoring. Candidate integrations include current physics_engine, PISSM growth/water balance, PINN gap filling/ET experiments, RADIANT, synthetic experiment, and local data tools. No candidate is assumed correct; audit and tests determine reuse.

## 7. Scientific integrity

The platform must enforce:
- target provenance classes;
- causal forecast information sets;
- split and leakage validation;
- training-only preprocessing;
- prediction-level metric calculation;
- group-aware uncertainty;
- matched baselines and ablations;
- separate synthetic and real-data reporting;
- explicit evidence tiers and reproducibility levels.

## 8. Resource design

CPU execution is mandatory for the first milestone. Jobs declare wall-time, RAM, thread, and concurrency budgets. GPU/remote execution may be added behind an executor interface later.

## 9. GUI strategy

Do not build the full GUI in the first milestone. First stabilize application services and experiment schemas. Then add dataset explorer, experiment designer, queue monitor, comparison workbench, physics inspector, discovery, and digital twin views. Reuse existing Svelte infrastructure if practical.

## 10. Risks

- Scope explosion: enforce phase gates and a narrow vertical slice.
- Legacy breakage: wrappers and characterization tests.
- Data coupling: profiles/adapters and schema validation.
- Leakage: immutable split manifests and automated checks.
- Misleading physical interpretation: units, identifiability, and independent validation gates.
- Uncontrolled compute: queue budgets and CPU-first tests.
- GUI duplication: application-service boundary.


## 11. Existing PISSM gate and state semantics

This platform is broader than PISSM, but any PISSM integration must preserve the repository's existing staged contract and claim ceiling.

- Keep Stage 0–3 meanings explicit and versioned; do not silently flatten or reinterpret them.
- Keep the current L2 claim ceiling until Stage-3 independent field labels and the required owner-approved validation gates exist.
- Preserve G0–G3 as separate authorization gates. Architecture/specification work does not authorize real-data execution, data fetching, detector changes, or production promotion.
- Do not claim causal separation of water and salinity stress from the current proxy-only evidence.

For process/state models, distinguish continuous or daily latent-state propagation from sparse satellite acquisition likelihoods. A process transition may advance the state at its declared time step, while an observation operator is evaluated only at actual acquisition times with valid QA. Do not fabricate daily satellite observations.

Keep causal current-state estimation / nowcasting distinct from true future-risk forecasting:

- `causal_nowcast_early`: uses observations available up to the stated analysis time.
- `true_forecast_risk`: predicts a future horizon from information available at forecast origin; future observations are prohibited, and future forcing is allowed only when a forecast product and its issue time are recorded.

Identifiable parameter combinations must be distinguished from individually identifiable physiological parameters. When only a product or combination is identifiable, report that combination and do not over-interpret its factors.
