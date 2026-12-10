# 06 — Experiment Engine

## 1. Purpose

The Experiment Engine converts a scientific hypothesis into a validated, reproducible execution plan. It is the operational heart of the platform.

The GUI is optional; the experiment specification is authoritative.

## 2. Experiment lifecycle

```text
Draft -> Validated -> Queued -> Running -> Completed
                               |-> Failed
                               |-> Cancelled
                               |-> Interrupted -> Resumable (if safe)
Completed -> Analyzed -> Archived
```

Every transition is recorded with timestamp, actor/process, and reason. A run is immutable after completion; corrections create a new run.

## 3. Experiment specification

A versioned YAML/JSON specification should declare:

- experiment_id, title, hypothesis, rationale.
- task and task version.
- dataset profile/version and manifest.
- target definition and provenance.
- input variables and feature pipeline.
- sensor inclusion/exclusion and temporal matching policy.
- model architecture/version/configuration.
- physics modules and integration strategies.
- objective components, weights, and reduction policies.
- optimizer, seed, and deterministic settings.
- split manifest and evaluation protocol.
- search space or controlled ablation factors.
- compute budget and hardware constraints.
- output/artifact policy.
- preregistered primary metric and falsification criterion.

All defaults must be resolved and serialized into the run manifest before execution.

## 4. Example specification

```yaml
schema_version: "1.0"
experiment:
  id: "E01-ndvi-gapfill-physics-ablation"
  hypothesis: "RUE-derived features improve withheld-date NDVI reconstruction."
  task: "ndvi_reconstruction@1"
  dataset:
    profile: "ksc_mpc_32farm"
    manifest: "manifests/ksc_mpc_current.json"
    target: "ndvi_observed"
  inputs:
    optical: ["L30", "S30"]
    weather: ["tmin", "tmax", "precipitation", "radiation"]
    temporal_policy: "asynchronous_observations_v1"
  model:
    id: "gru@1"
    config: {hidden_size: 64, layers: 1}
  physics:
    strategy: "features"
    modules: ["gdd@1", "apar_rue@1"]
  objective:
    components:
      - {id: "masked_mae@1", weight: 1.0}
  evaluation:
    split: "temporal_farm_block_v1"
    primary_metric: "mae"
    seeds: [11, 23, 37]
  budget:
    device: "cpu"
    max_wall_time_minutes: 60
    max_ram_gb: 8
```

This is illustrative. The profile, variables, and IDs must exist and validate before a run can start.

## 5. Experiment generation

Support controlled generators:

- One-factor-at-a-time ablations.
- Full/fractional factorial designs where feasible.
- Data-fraction experiments.
- Model-family comparisons.
- Physics-strategy comparisons.
- Loss-component ablations.
- Sensor ablations.
- Sensitivity grids.
- Seed replications.

A generator must preserve declared controls and emit a human-readable design table before queueing. It must prevent accidental combinatorial explosion and enforce maximum run counts and resource budgets.

## 6. Queue and CPU scheduler

Initial scheduler requirements:

- Local process execution.
- Configurable maximum concurrent CPU jobs.
- Per-run CPU thread limits.
- Memory and wall-time budgets.
- Priority and cancellation.
- Checkpoint and resume when safe.
- Queue persistence across application restarts.
- No GPU requirement.
- Optional future remote executor behind the same interface.

Do not parallelize many memory-heavy raster jobs by default. The scheduler should estimate or cap concurrency based on declared resource profiles.

## 7. Tracking and artifact management

Each run stores:

- resolved config and schema version.
- Git commit and dirty-tree status.
- dataset, target, and split manifest hashes.
- adapter and preprocessing versions.
- environment lock/version report.
- seed and deterministic settings.
- start/end times and resource usage.
- stdout/stderr and structured logs.
- checkpoints.
- per-observation predictions.
- metrics and confidence intervals.
- diagnostics, plots, maps, and reports.
- failure trace and retry lineage.

Use SQLite for metadata initially, Parquet for tabular outputs, and filesystem artifacts for large binary outputs. MLflow may be integrated as an optional tracker, not a mandatory dependency in the first vertical slice.

## 8. Reproducibility

A run must be reproducible from its manifest and documented environment. Store hashes for input manifests and split definitions. Large data are not copied into Git; stable references and checksums are recorded.

Reproducibility levels:

- R0: configuration can be inspected.
- R1: same code/config/data can be rerun.
- R2: deterministic or numerically close output reproduced.
- R3: independent environment reproduces the reported result within declared tolerance.

Every report states its achieved level.

## 9. Failure handling

- Validation failure prevents queueing.
- Data contract failure stops the run.
- Numerical instability is recorded with context.
- Out-of-memory and timeout failures preserve logs and partial artifacts when safe.
- Retry policy is explicit and bounded.
- Failed runs remain queryable and are excluded from metric ranking unless failure itself is the outcome.
- No silent fallback to another model, split, target, or device.

## 10. Search and optimization

Hyperparameter search is optional and subordinate to scientific design. The platform should support random/grid/Bayesian search through pluggable strategies, but first prioritize controlled ablations. Search budgets, objective metrics, and pruning rules must be declared.

## 11. Experiment comparison

Comparison views should support:
- matched run groups.
- paired per-observation differences.
- per-farm and temporal breakdowns.
- phase/season stratification.
- metric confidence intervals.
- compute-performance Pareto plots.
- physics residual and uncertainty diagnostics.

Do not rank experiments with incompatible target or split definitions.
