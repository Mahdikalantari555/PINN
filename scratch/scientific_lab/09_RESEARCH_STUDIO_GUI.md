# 09 — Research Studio GUI

## 1. Principle

The GUI is a client of the scientific application layer. It must not contain model equations, custom evaluation code, or hidden experiment defaults. Every GUI action should create or modify a versioned specification that can also be inspected and run through the CLI.

## 2. Workspaces

### Home / Research Dashboard
- active projects and datasets;
- recent experiments and run status;
- resource usage;
- pinned hypotheses;
- reproducibility and validation warnings.

### Dataset Explorer
- dataset profiles and manifests;
- farm and sensor coverage;
- acquisition timeline;
- QA and missingness;
- spatial grid/geometry previews;
- variable distributions and temporal series;
- data provenance and target lineage.

### Experiment Designer
A guided but flexible composer:
1. choose task;
2. choose dataset/profile and target;
3. select input channels and temporal policy;
4. choose model;
5. attach physics modules and strategy;
6. compose objectives;
7. define split, seeds, metrics, and budgets;
8. validate and preview design;
9. save, queue, or export YAML.

Advanced mode should expose the full specification. Simple mode may provide presets but must show resolved defaults.

### Model / Physics / Objective Registry
- browse components and versions;
- inspect equations, units, schemas, compatibility, tests, and limitations;
- compare module variants;
- add plugins through explicit registration.

### Experiment Queue and Monitor
- queue order, status, progress, logs, resource use;
- pause/cancel/retry where safe;
- checkpoint and failure inspection;
- no false progress estimates.

### Comparison Workbench
- matched-run groups;
- metric tables and confidence intervals;
- paired differences;
- per-farm, time, sensor, and phenology breakdowns;
- prediction plots and residuals;
- compute-performance trade-offs;
- physics diagnostics.

### Physics Inspector
- process graph;
- state trajectories and fluxes;
- parameter values and bounds;
- units and validity flags;
- residuals and conservation checks;
- uncertainty and sensitivity.

### Discovery Workbench
- hypothesis registry;
- parameter estimation;
- identifiability reports;
- sensitivity analysis;
- symbolic equation candidates;
- validation status and evidence links.

### Digital Twin Workbench
- map/time-series synchronized exploration;
- state reconstruction and forecast;
- scenario comparison;
- uncertainty and provenance layers;
- export to standard geospatial formats.

### Research Report Builder
- generate a report from immutable run artifacts;
- include configuration, data provenance, metrics, uncertainty, plots, limitations, and evidence tier;
- never fabricate narrative conclusions from incomplete results.

## 3. Technology recommendation

Given a Python scientific core and existing web-oriented repository components:

- Core: Python.
- ML: PyTorch.
- Scientific computing: NumPy/SciPy.
- Geospatial: Rasterio, GeoPandas, xarray/rioxarray where justified.
- Tabular: Parquet with pandas or Polars.
- Array store: Zarr/NetCDF/COG depending on source.
- Metadata: SQLite initially.
- Config/schema: YAML + Pydantic/JSON Schema.
- API: FastAPI only if a separate process boundary is useful.
- GUI: reuse the existing Svelte platform where practical; evaluate PySide6 only if a desktop-native workflow is demonstrably better.
- Visualization: Plotly and suitable geospatial map components.
- Experiment tracking: internal registry first; optional MLflow integration later.

Do not adopt a second frontend stack without checking the existing platform. Do not add a dependency solely because it is fashionable.

## 4. UX requirements

- Every control has a visible effect and a clear validation message.
- Show warnings for unsupported data, incomplete provenance, and incompatible components.
- Provide both compact defaults and full scientific configuration.
- Never hide important defaults.
- Display exact split and target semantics before execution.
- Support keyboard navigation and readable dense tables.
- Provide an expert mode for custom equations/configurations without allowing arbitrary untracked state.
- All actions should be reversible before a run is launched.
- Runs and artifacts are immutable after completion.

## 5. GUI implementation sequence

1. Read-only dataset explorer and run browser.
2. Experiment list and comparison view.
3. Experiment Designer backed by YAML schema.
4. Queue/monitor.
5. Physics Inspector.
6. Discovery and Digital Twin views.

The GUI should not delay the first scientific benchmark. A CLI-first vertical slice is acceptable and recommended.
