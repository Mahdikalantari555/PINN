# 09 — Research Question Prompt (Handover)

**Date:** 2026-12-05
**Status:** Open. Owner answer pending.
**Purpose:** Self-contained prompt to hand over to another LLM for research design/review.

## Context to give the LLM

You are helping with an MSc thesis (remote sensing / precision agriculture, Khuzestan, Iran). The goal is to detect **growth anomalies** in sugarcane fields from satellite time series. The project must stay scientifically honest: no causal water/salinity stress claim is allowed without independent field evidence. The current evidence ceiling is L2 (sensitivity to controlled synthetic deviations), not confirmed stress diagnosis.

### Data actually available (only these)

1. **HLS farms subset zarr (ready-to-use, preferred)**
   - Path: `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr/`
   - Source: HLS v2.0 L30 (Landsat 8/9 harmonized) and S30 (Sentinel-2 harmonized), clipped to one rectangle covering 32 farms (`Data/RoI/Farms_subset.geojson`) plus a 210 m buffer; not polygon-masked.
   - CRS/grid: EPSG:32639 (UTM 39N), 30 m, shape `(100, 164)`.
   - Date range: 2020-01-05 to 2025-12-30.
   - L30: 315 scenes, 7 bands `blue, green, red, nir08, swir16, swir22, lwir11` (thermal available in L30 only).
   - S30: 317 scenes, 10 bands `blue, green, red, nir08, nir08a, rededge05, rededge06, rededge07, swir16, swir22` (no thermal band).
   - 57 dates occur in both L30 and S30 (not independent observations).
   - Arrays: `data` (time, band, y, x) float32 surface reflectance already scaled (sr_scale=0.0001, do not scale again); `fmask` uint8 bit-packed HLS QA (255 nodata); per-scene metadata (`dates`, `item_id`, `cloud_fraction`, `resampled_to_grid`, `scene_res`, `status`).
   - Important: values are raw copies (NaN preserved, no smoothing/filling/interpolation). Indices (NDVI/SAVI/etc.) are not stored; derive them after masking.

2. **MPC clear farms subset GeoTIFFs (raw source archive)**
   - Path: `Data/mpc_clear_farms_subset_2020_2025/`
   - Same HLS scenes as GeoTIFFs (L30/S30 scene folders with band `.tif`, `fmask.tif`, `MTL.json`, `roi.geojson.gz`), plus Sentinel-1 GRD folders (`vv.tif`, `vh.tif`) and `manifest.csv` (996 scene rows total in manifest). Product quicklook PNGs are in `products/`.
   - This is the source from which the zarr was built.

### Data NOT available

- No METRIC products (no ETa, CWSI_ET, CWSI_LST, ETrF, LAI from METRIC).
- No 490-field full archive.
- No independent harvest dates, irrigation logs, soil salinity (ECe), biomass, yield, or field-management labels.
- No validated crop-cycle boundaries (a 159-row cycle table exists from an earlier HLS subset pass, but spatial checks showed some boundaries are false; treat as weak candidate evidence only, never ground truth).
- Weather/reanalysis may be missing unless explicitly provided; do not assume daily ERA5/weather is available.

### Constraints

- Do not fabricate data, labels, thresholds, or literature citations.
- Distinguish observation / derivation / model inference / assumption.
- Keep claims at L2 unless independent agronomic validation is introduced.
- Prefer a small, identifiable, CPU-feasible baseline before complex models.
- Exact crop-cycle extraction is not a prerequisite for M0; probabilistic/soft phenology is acceptable.

## Research Question (ask the LLM to answer)

Given only the two HLS data sources above (32 sugarcane fields, 2020-2025, L30+S30 optical bands; L30 thermal available; S1 present as raw GeoTIFFs but not in zarr; no METRIC, no weather unless added, no ground-truth labels), what is the most defensible research design for a physics-guided or process-constrained growth-anomaly model?

Please answer with the following structure:

1. **Feasible problem formulation**
   - What can be modeled honestly from this data (growth anomaly / phenology-conditioned deviation), and what cannot be claimed (water stress, salinity stress, biomass, causal attribution)?

2. **Minimum viable data contract**
   - Which variables should be derived from L30/S30 (and optionally S1) for a first model (e.g., NDVI/SAVI/NDWI/NBR, thermal from L30 only, QA masks, valid-pixel fraction)?
   - How should 57 dual L30/S30 dates be handled to avoid pseudo-replication?
   - What external data is strictly required if we want a growth model driven by forcing (weather/GDD), and what can be done if weather is unavailable?

3. **Model options (ranked, smallest first)**
   - Propose M0/M1/M2 options that fit this data: empirical aligned baseline, simple latent-growth/state-space model, optional HSMM/ML extension.
   - For each: inputs, state/parameters, outputs, assumptions, failure modes, CPU feasibility.

4. **Identifiability and uncertainty**
   - Which parameters are identifiable from this archive, and which are confounded/unidentifiable?
   - How should uncertainty grow across observation gaps and be reported?

5. **Evaluation without ground truth**
   - How to evaluate with synthetic perturbations / leave-time-out / leave-field-out / spatial coherence checks while avoiding circular validation?
   - What metrics and acceptance gates should be pre-registered?

6. **Minimal 2-week execution plan**
   - A concrete step-by-step plan (data checks -> baseline -> uncertainty -> diagnostics) with stop/go criteria.

## Answer space

### LLM answer

<!-- Paste the other LLM's answer below. -->

### Owner notes / decision

<!-- Write your decision here: accept / revise / reject; and which option becomes M0. -->
