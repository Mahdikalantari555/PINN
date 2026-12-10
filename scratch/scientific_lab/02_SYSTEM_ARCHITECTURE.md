# 02 — System Architecture

## 1. Architectural style

Use a **modular monolith** with explicit ports and adapters. Python owns the scientific core. A GUI and API call the same application services. A command-line interface provides headless reproducibility.

Do not introduce independent services, message brokers, containers, or distributed compute until measured requirements justify them.

## 2. Seven logical layers

### L1 — Data Source and Adapter Layer

Connects heterogeneous data sources through adapters:

- HLS L30 and S30 archive adapter.
- Sentinel-1 adapter.
- Weather adapter.
- Farm geometry / vector adapter.
- Reference-product adapter.
- Synthetic dataset adapter.
- Future generic raster, tabular, STAC, Zarr, NetCDF, or cloud-object adapters.

Adapters convert source-specific formats into canonical records. They do not train models or define scientific targets.

### L2 — Data Processing and Feature Layer

- QA and validity handling.
- Spatial alignment and grid definitions.
- Temporal alignment without assuming simultaneous acquisitions.
- Resampling and aggregation with explicit policies.
- Spectral indices and derived features.
- Phenology features and cycle segmentation.
- Sampling, windowing, and tensor construction.
- Dataset profiling and data-quality reports.

Raw observations, derived features, labels, and model targets must remain distinguishable.

### L3 — Physics and Knowledge Layer

- Process equations and state transitions.
- Observation operators.
- Physical constraints and admissible parameter spaces.
- Empirical relationships and expert rules.
- Units, validity, assumptions, and calibration metadata.
- Reference NumPy implementation and optional differentiable backends.

### L4 — Scientific Modeling Layer

- Statistical and persistence baselines.
- ML architectures: MLP, CNN, GRU, SSM, Transformer and others.
- Process-based models.
- Hybrid process-ML models.
- PINN-style objective-constrained models.
- State estimators and assimilation methods.
- Model wrappers and standardized prediction outputs.

### L5 — Experiment and Optimization Layer

- Experiment specifications.
- Search-space definitions.
- Controlled ablation generation.
- Training orchestration and CPU scheduling.
- Hyperparameter optimization.
- Checkpointing, early stopping, retries, and resource limits.
- Experiment registry and artifact management.

### L6 — Evaluation, Discovery, and Simulation Layer

- Prediction-level metrics and statistical tests.
- Calibration and uncertainty evaluation.
- Physical consistency diagnostics.
- Parameter estimation and identifiability.
- Sensitivity analysis and symbolic equation search.
- State estimation, forecasting, and scenario simulation.
- Spatial products and map export.

### L7 — Research Studio Experience Layer

- Experiment Designer.
- Dataset Explorer.
- Model/Physics/Objective registries.
- Run queue and monitor.
- Results comparison and diagnostics.
- Physics Inspector.
- Discovery Workbench.
- Digital Twin Workbench.
- Research reports and evidence ledger.

The seven layers are logical boundaries, not seven separately deployed services.

## 3. Shared platform services

These capabilities are cross-cutting:

- **Registry service:** datasets, tasks, models, physics modules, objectives, metrics, and optimizers.
- **Configuration service:** typed schema, defaults, validation, migration, and serialization.
- **Provenance service:** source commit, dataset manifest, target lineage, split hash, environment, and run metadata.
- **Artifact service:** predictions, checkpoints, logs, plots, tables, reports, and maps.
- **Execution service:** run lifecycle, cancellation, queueing, resource constraints, and recovery.
- **Event/log service:** structured events, warnings, exceptions, and progress.
- **Access boundary:** read-only access to source datasets by default; derived artifacts written to a separate output root.

## 4. Dependency direction

The dependency rule is inward:

- Domain contracts do not import GUI, API, storage clients, or a specific dataset.
- Physics kernels do not depend on a model architecture.
- Models depend on contracts and receive data through adapters.
- Experiment services compose models, objectives, data, and evaluation.
- GUI/API/CLI call application services; they do not implement scientific logic.
- Adapters implement interfaces defined by the core.

Avoid circular imports and hidden global registries. Registration should be explicit and inspectable.

## 5. Component contracts

Every registered component should expose:

- Stable identifier and semantic version.
- Human-readable name and scientific description.
- Input/output schema.
- Required and optional dependencies.
- Configuration schema and validation.
- Supported backends (NumPy, PyTorch, CPU, optional GPU).
- Determinism characteristics.
- Resource estimate where feasible.
- Tests and known limitations.
- Citation or provenance for scientific equations where relevant.

## 6. Runtime flow

```text
User / CLI / API
      |
Experiment Specification
      |
Validation + Component Resolution
      |
Dataset Manifest + Split Manifest
      |
Adapter -> Processing -> Feature/Target Builder
      |
Task + Model + Physics + Objective
      |
Runner / Scheduler / Checkpointing
      |
Prediction Records + Diagnostics + Artifacts
      |
Evaluation + Statistical Comparison
      |
Experiment Registry + Evidence Ledger
      |
GUI / Reports / Discovery / Digital Twin
```

## 7. Storage architecture

Keep storage simple and replaceable:

- **SQLite:** experiment metadata, registry metadata, run state, relationships.
- **YAML/JSON:** human-readable specifications and manifests.
- **Parquet:** tabular observations, predictions, metrics, and evaluation records.
- **Zarr/NetCDF/COG:** large gridded arrays when appropriate and already supported by data workflows.
- **Filesystem artifact store:** checkpoints, logs, plots, reports, and exported maps.

Storage interfaces must be abstracted. SQLite is the initial local backend, not a permanent coupling. The platform should be able to move metadata to another database without changing model code.

## 8. Suggested package layout

This is a target organization, not an instruction to move current files immediately:

```text
scratch/scientific_lab/
  README.md
  docs/
  configs/
  schemas/
  src/scientific_lab/
    domain/
    application/
    adapters/
    data/
    features/
    physics/
    models/
    tasks/
    objectives/
    optimization/
    experiments/
    evaluation/
    discovery/
    simulation/
    artifacts/
    interfaces/
    cli/
  tests/
    unit/
    integration/
    scientific/
    regression/
  examples/
  benchmarks/
  outputs/          # ignored by git; local run products
```

Initially the docs can coexist with current scripts. The implementation may start as a small package under this directory and wrap legacy code through adapters.

## 9. Extension points

Adding a new sensor should require a data adapter and sensor profile. Adding a new crop or region should require a dataset profile and possibly a crop/process parameter set. Adding a model should require the model interface and tests. Adding a physics equation should require a process contract, units, validity, and tests. Adding a task should require target semantics and evaluation protocol.

No extension should require changing the experiment database schema for every new component; use versioned structured configuration and normalized registry records.
