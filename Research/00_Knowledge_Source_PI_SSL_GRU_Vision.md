# 00 — Knowledge Source: PI-SSL-GRU Vision (Owner Note)

**Date captured:** 2026-12-05
**Status:** Knowledge source / design vision. Not an approved spec, not an experiment result.
**Use:** Background rationale for the PINN/process-constrained line. Must be reconciled with current data availability before implementation.

## Captured vision (summary)

Owner-selected direction: develop a **Physics-Informed Self-Supervised Growth Anomaly Detection Framework** for sugarcane, with CPU-feasible first version and ablation-based evidence for the value of physical constraints.

### Proposed framing

- Name: **Physics-Informed Self-Supervised Crop Growth Anomaly Detection**.
- Target: pixel/field growth-anomaly detection (not causal diagnosis of water/salinity stress).
- Preferred first approach: **Approach A — Physics-Regularized SSL** (self-supervised model with physical/process constraints in loss/score). 
- Deferred extension: **Approach B — Latent Physical State Learning** (learn latent variables such as Ks / relative water-access / growth state) only after stronger assumptions and validation.
- Not a heavy classical PINN PDE solver; a lightweight self-supervised model guided by physical/process knowledge.

### Proposed architecture (vision)

1. Multi-sensor input layer: Sentinel-2 optical, Landsat optical+thermal, meteorological data.
2. Sensor-specific encoders (optical encoder; physical-variable encoder for LST/ET/weather).
3. Shared lightweight temporal representation learner (GRU), masked reconstruction + temporal prediction.
4. Physics-informed module: water-availability/ET consistency, phenology-aware growth consistency, later energy/thermal consistency.
5. Anomaly head: statistical residuals + physical inconsistency residuals -> final growth anomaly score.

### Proposed variables (vision)

- Sentinel-2: NDVI, NDRE, NDMI, NDWI/LSWI, red-edge, SWIR, raw bands.
- Landsat 8/9: NDVI/SAVI, NDMI, LST, ETa, ETrF, reflectance bands.
- Weather: air temperature, RH, precipitation, wind speed, solar radiation, ET0; derived rolling sums/means (7/15/30 day), VPD, cumulative ET deficit.

### Proposed loss/score (vision)

- `L_total = L_SSL + lambda1*L_ET + lambda2*L_growth + lambda3*L_temporal` (lambdas selected by normalization + sensitivity tests).
- `A_{p,t} = w1*E_reconstruction + w2*E_prediction + w3*E_physical`.
- Keep reconstruction error and physical inconsistency separate; calibrate by phenological stage and field reference distribution.

### Proposed constraints (vision)

- ET/atmospheric-demand consistency as first soft constraint: `ETa ~= Ks * Kc * ET0` (soft, uncertain; METRIC/advection uncertainty acknowledged).
- Phenology-aware growth consistency: evaluate growth relative to phenological stage (AGDD/trajectory), not raw NDVI magnitude alone.
- Energy/thermal consistency later (`Rn = H + LE + G`), with caution about circularity if METRIC ET products are also inputs.

### Proposed evaluation (vision)

- Baselines: Isolation Forest, self-supervised GRU-AE, GRU-AE+weather, physics-informed GRU.
- Ablations: remove ET constraint, remove phenology constraint, remove all physical constraints.
- Metrics: AUPRC primary, AUROC, F1, detection delay, physical residual, calibration.
- Validation: synthetic anomaly injection, independent evidence, temporal/spatial consistency; farm/time split to avoid leakage.

### Proposed compute discipline

- CPU-first, lightweight GRU (hidden 32-64, 1-2 layers, seq 24-36, batch 128-256, preferably <1M params), chunked Zarr, no full-RAM load.

## Compatibility notes (important)

This vision was written when METRIC/Landsat archive + weather were assumed available. **Current available data declared by owner (2026-12-05):** only
- `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr/` (32 farms, 2020-2025, L30+S30 HLS; L30 has `lwir11`; 57 dual L30/S30 dates), and
- `Data/mpc_clear_farms_subset_2020_2025/` (raw HLS GeoTIFFs + Sentinel-1 VV/VH + manifest).

Therefore the following parts of the vision are **not currently supported by available data** and must be treated as extensions, not assumptions:
- METRIC ETa/ETrF/LST/CWSI products.
- Daily weather/ET0/VPD/precipitation-driven forcing.
- 490-field / 538-date full archive.
- Independent irrigation/soil/management labels.

The following parts remain directly relevant now:
- Do not defer the PINN/process-constrained line.
- Start with Approach A (physics-regularized/process-constrained SSL), keep door open for Approach B.
- Use phenology-aware, phase-relative anomaly logic; output anomaly score, not causal stress diagnosis.
- Keep reconstruction and physical inconsistency separate.
- Use ablations to prove value of constraints.
- CPU-first, small model, chunked data.
- S1 and scaled L30 `lwir11` can be added (owner decision 2026-12-05).

## Owner decision captured

- Do not defer PINN.
- S1 can be added.
- `lwir11` can be scaled / no problem.
