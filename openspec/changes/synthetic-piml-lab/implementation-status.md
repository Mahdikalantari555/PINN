# Synthetic PIML Lab — Implementation Status

**Status:** foundation only; no application model or benchmark is complete.
**Target package:** scratch/synthetic_piml_lab/
**Last verified:** 2026-12-10

## Implemented

- NumPy-only CPU simulator with deterministic independent random streams.
- Field/pixel/time arrays for synthetic radiation, temperature, precipitation, ET0, biomass, LAI, root-zone water and phenological phase.
- RUE/APAR growth equation, Beer-Lambert fAPAR approximation and a root-zone bucket function with explicit ET limitation, runoff and closure diagnostic.
- Controlled water-deficit, heat-wave and nutrient-limitation scenarios; water and heat stress modify environmental forcing.
- Idealized optical canopy/soil mixture and derived NDVI/SAVI/EVI.
- Optical noise, cloud contamination and missing acquisitions.
- Separate model-facing ObservationDataset and evaluator-facing GroundTruth.
- CLI smoke runner and unit tests.

## Latest CI

- Workflow run: https://github.com/Mahdikalantari555/PINN/actions/runs/48563866520
- Result: **PASS** — RADIANT 19/19 tests; Synthetic PIML Lab 9/9 tests; both packages compile; RADIANT twin smoke and Synthetic Lab smoke pass.
- CI verifies software behavior only, not crop realism or remote-sensing accuracy.

## Known limitations

- Crop parameters are illustrative and not calibrated.
- Water model is a one-layer bucket without drainage below field capacity, capillary rise, runoff routing, irrigation or energy closure.
- ET0 is a synthetic forcing; no Penman–Monteith calculation is implemented.
- Phenology is a simplified thermal-time sigmoid, not a crop-specific validated phenology model.
- Optical sensor is idealized; no SRFs, atmospheric correction, BRDF, PSF, sensor-specific resolution, thermal or SAR model.
- Clouds are simulated as contamination but current observation masking still needs a carefully specified QA contract.
- No spatial coordinates/neighborhood topology, irregular acquisitions, manifests, train/test split API, model registry, learning model, comparison engine or GUI exists.
- Truth is separated by type/API, not protected by a security boundary; training code must receive only ObservationDataset.
- Synthetic-to-real transfer and real-world accuracy are not tested.

## Next implementation order

1. Finalize observation QA semantics and dataset manifests/split isolation.
2. Add metamorphic tests and an independent generator/model contract.
3. Build first analytical RUE baseline and NDVI reconstruction baseline.
4. Add phenology-aware anomaly scenario and a conventional anomaly detector.
5. Only then add trainable neural/PINN variants and loss ablations.


## Latest verified increment (2026-12-10)

- CI run: https://github.com/Mahdikalantari555/PINN/actions/runs/48564969284 — **PASS**.
- RADIANT: 19/19 tests; Synthetic PIML Lab: 17/17 tests; compile checks and both CPU smoke commands passed.
- Added field-group and chronological split helpers, deterministic config/observation hashes and run manifests.
- Added regression/detection metrics and linear-interpolation/persistence NDVI reconstruction baselines.
- Added a headless Application 10 evaluation adapter. Predictors receive only the observation view; latent NDVI and missingness truth are accessed only for scoring.
- Cloud contamination remains in acquired observations; missing acquisitions are masked. Cloud/missing masks are retained separately in evaluation truth.
- This remains a small synthetic software benchmark. No trainable neural model, PINN loss, multimodal sensor model, or real-world validation has been implemented.
