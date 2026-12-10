# 03 — Data Platform and Dataset Adaptability

## 1. Objective

The data platform must isolate scientific methods from source-specific file layouts. A future change from MPC to another archive, from 32 to 490 farms, or from HLS to another sensor should not require rewriting models, losses, or experiment logic.

**Dataset identity is a manifest, not a hard-coded directory path.**

## 2. Canonical data concepts

Keep these entities distinct:

- **Dataset:** a versioned collection and its provenance.
- **Source:** original archive, provider, processing level, and source identifiers.
- **Observation:** a measurement acquired by a sensor at a timestamp and spatial support.
- **Forcing:** a time-varying external driver such as weather.
- **Geometry:** farm, field, pixel grid, or region boundaries.
- **Feature:** a derived quantity with a transformation lineage.
- **Target:** the quantity a task predicts or reconstructs.
- **Reference:** an independent or proxy source used for validation.
- **Label:** an annotated class/event with a defined protocol.
- **Manifest:** immutable declaration of data and processing versions.

A feature is not automatically a target; a target is not automatically ground truth; a model-derived reference is not an independent observation.

## 3. Dataset profile

A dataset profile should declare:

- Dataset ID and semantic version.
- Description, owner, license, and access constraints.
- Geographic coverage and CRS.
- Spatial grid definition, resolution, transform, and pixel alignment.
- Temporal coverage and calendar/timezone conventions.
- Farm/field identifiers and geometry source.
- Sensor families and platform/product identifiers.
- Band names, units, scaling, spectral definitions, and QA semantics.
- Acquisition-time semantics and temporal sampling.
- Weather variables, units, temporal aggregation, and spatial support.
- Reference products and target provenance.
- Missing-data and invalid-data policies.
- File inventory and source checksums where feasible.
- Adapter name/version and preprocessing pipeline version.

Profiles must be declarative (YAML/JSON) and validated by schemas. The current KSC archive is one profile, not a constant embedded in code.

## 4. Canonical observation model

Each observation should retain at least:

- dataset_id
- observation_id
- entity_id (farm/field/pixel or another declared support)
- sensor_id and product_id
- acquisition_timestamp_utc (or explicit time convention)
- temporal_support_start/end when composited
- spatial_grid_id / geometry reference
- variable or band identifiers
- values and units
- valid mask / QA summary
- source asset reference
- processing lineage
- uncertainty / quality fields when available

The platform must preserve sensor-specific timestamps. L30, S30, and S1 observations on nearby dates must not be silently treated as a single simultaneous observation. Temporal fusion should use an explicit matching or windowing policy and retain original acquisition times.

## 5. Spatial and temporal harmonization

### Spatial

- Declare canonical CRS and grid.
- Preserve original grids and transformations.
- Resampling method depends on variable semantics (categorical QA versus continuous reflectance).
- Store transformation parameters and source/target grid IDs.
- Never assume geometry is already in a target CRS.
- Validate farm masks against source grids; avoid hard-coded pixel masks.

### Temporal

- Store timestamps as timezone-aware instants and retain original source date strings.
- Derive day-of-year with calendar-aware date operations; do not use modulo-365 shortcuts.
- Represent irregular observation times explicitly.
- Daily weather forcing and satellite observations are different temporal supports.
- Any temporal aggregation or nearest-date match must have a declared tolerance and policy.
- Forecast inputs must be cut off at forecast origin; no future observations may enter features or normalization.

## 6. Sensor profiles and extensibility

Sensor profiles define:

- sensor/product IDs and platform.
- bands, canonical variable mappings, units, scale/offset.
- QA bit definitions and valid-data policy.
- spectral response and geometry metadata when needed.
- acquisition timestamp semantics.
- spatial resolution and native grid information.
- known limitations and calibration status.

Do not assume every sensor has identical bands or spectral response. Cross-sensor harmonization must be an explicit, versioned transformation.

Sentinel-1 support is conditional on verified polarization, orbit, incidence-angle, radiometric calibration, terrain correction, and quality metadata. The presence of an S1 file does not establish that it is ready for model fusion.

## 7. Data validation gates

A dataset cannot be used in a run until required checks pass:

- File inventory matches manifest.
- Required variables and units exist.
- Dates parse and are monotonic within declared sequences.
- No duplicate keys without an explicit aggregation policy.
- QA and invalid values are handled.
- Geometry, CRS, and grids are compatible.
- Weather coverage and aggregation are known.
- Target provenance is declared.
- Missingness and coverage summaries are generated.
- Split membership is valid and reproducible.

Warnings may be allowed only when declared in the experiment specification and surfaced in results. Critical contract violations must stop the run.

## 8. Feature engine

Feature definitions are registered transformations with:

- Input variables and temporal/spatial support.
- Output variable, unit, range, and name.
- Formula and implementation version.
- Missingness/QA propagation.
- Leakage classification.
- Fitting scope (training-only or deterministic).
- Provenance lineage.

Examples: NDVI, SAVI, NDMI, EVI, GDD, VPD, APAR, rolling statistics, phase indicators, SAR ratios, and temporal deltas.

Avoid duplicate feature computation across scripts. Do not mix observed and model-derived features without explicit provenance.

## 9. Data change resilience

To support a new archive, region, farm count, or sensor:

1. Add or update a dataset profile.
2. Implement/extend an adapter.
3. Run adapter contract and data-quality tests.
4. Generate a new immutable dataset manifest.
5. Define or reuse spatial/temporal split policies.
6. Re-run baseline qualification.
7. Only then enable the profile for production experiments.

Model and physics packages should remain unchanged unless the new domain requires genuinely different scientific assumptions.

## 10. Privacy and storage

- Raw archive paths and credentials remain local and are never committed.
- Large raw datasets and generated artifacts are not stored in Git.
- Manifests may contain stable logical IDs and checksums, but must not expose secrets or private URLs.
- Derived outputs live under a configurable artifact root.
- Default access to source data is read-only.
