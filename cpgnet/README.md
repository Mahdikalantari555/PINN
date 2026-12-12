# CPGNet research prototype

CPGNet is a compact, crop-identity-free-by-design, cycle-independent temporal state-space prototype with a learned phenology representation and an uncertainty-aware anomaly-ranking output. It is not a validated crop-universal model or operational stress detector.

## Scientific boundary

- Latent b and v are normalized vegetation-development proxies, not calibrated biomass or biomass growth.
- q is an unresolved latent component, not soil moisture or a causal water-stress estimate.
- The candidate radiation-use-efficiency kernel consumes interval APAR and a dimensionless temperature-response factor. It does not derive APAR from NDVI or estimate water availability.
- RUE bounds, APAR/RUE/proxy units, conversion scale and reference note are mandatory configuration. No physical defaults are silently supplied. Synthetic tests use explicitly labelled synthetic-only configuration.
- The learned residual term can explain unresolved dynamics; its magnitude is penalized by the physics residual. This is a hybrid process prior, not a fully mechanistic crop model.
- Negative increments are possible through senescence/management gates. No blanket monotonic-growth constraint is imposed.
- No crop ID, calendar phase, external cycle anchor or future observation is required by the primary inference path. A cycle-dependent comparator accepts an external cycle feature only when explicitly enabled.

## Install and test

```bash
python -m pip install torch numpy pytest
PYTHONPATH=. pytest -q tests/cpgnet
PYTHONPATH=. python -m cpgnet.benchmark --epochs 3
PYTHONPATH=. python -m cpgnet.compare --epochs 8 --seed 7
```

## Input contract

- observations: [B,T,F]; invalid observations may be NaN and are masked.
- forcing: [B,T,3] = interval APAR, temperature response in [0,1], senescence/management gate in [0,1].
- dt_days: [B,T], elapsed interval in days (zero allowed for sequence initialization).
- sensor_ids: [B,T], sensor-stream IDs (not crop IDs), in [0,num_sensors).
- observation_mask: [B,T]; false means prediction-only transition.
- feature_mask: [B,T,F]; false excludes that observation feature from the likelihood.
- forcing_mask: [B,T,3]; incomplete APAR/temperature forcing disables the physics increment for that interval rather than imputing a physical value.

The array-level adapter in cpgnet/data.py aligns already-prepared HLS and Sentinel-1 pixel chunks to an irregular event timeline, applies interval forcing once per date, and prevents same-day modality observations from double-counting process increments. It is not a Zarr reader or an MPC archive adapter. Sensor harmonization, QA decoding, APAR/fAPAR derivation, weather aggregation, SAR observation mapping, physical calibration and archive-specific splits are not yet integrated. Do not feed raw NDVI as APAR.

## Array adapter\n\nUse extract_hls_pixel_chunk(zarr_root, roi_mask=...) and extract_s1_pixel_chunk(...) to extract HLS/S1 chunks from already opened/read and co-registered arrays. Then use prepare_multisensor_chunk for QA-masked, harmonized per-sensor arrays with explicit date axes. HLS L30/S30 must already be collapsed per date. APAR and temperature response must be supplied by a separately approved pipeline; this adapter does not derive fAPAR, PAR or temperature response. It returns model tensors and masks for one pixel chunk.\n\n## Model variants

- Data-only cycle-free: physics_enabled=False, phenology_enabled=False.
- Hybrid cycle-free: physics enabled, phenology head disabled.
- Hybrid cycle-aware: physics and learned phenology head enabled.
- Cycle-dependent comparator: cycle_conditioning=True plus explicit cycle_features.

The cycle-dependent arm is a benchmark only. It is not the primary inference path.

## Interpretation

phenology[..., :] contains learned continuous descriptors, not named crop stages. anomaly_score is a prototype ranking score with no calibrated threshold. physics_residual is a normalized latent-process discrepancy, not an independently measured biomass residual. A small residual is not proof of physical validity.
