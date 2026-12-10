# Synthetic PIML Remote-Sensing Laboratory

**Status:** early simulator foundation; not a validated crop model or sensor simulator.

This package is an independent, CPU-first sandbox. It does not read satellite archives, meteorological APIs, field measurements, or manually annotated data. Its current simulator uses NumPy only and runs offline.

## Current implementation

- Hierarchical field/pixel/time arrays for synthetic weather and latent crop states.
- RUE/APAR-inspired biomass integration, simple root-zone water accounting, thermal response and phenology phases.
- Idealized optical reflectance mixing and derived NDVI/SAVI/EVI.
- Independent random streams for process truth, sensor noise, clouds and missing observations.
- Separate model-facing ObservationDataset and evaluator-facing GroundTruth types.
- Unit-documented RUE/APAR and root-zone bucket primitives with water-closure diagnostics.
- Field-group and chronological holdout split helpers; reproducibility manifests and stable hashes.
- Regression/AUPRC metrics, linear-interpolation and persistence NDVI baselines, and a headless Application 10 evaluator.
- Cloud-contaminated acquisitions remain visible to model inputs; missing acquisitions are separately masked. Cloud/missing masks are evaluation truth, not model inputs.
- Important label semantics: `stress_mask` and `stress_type` describe the configured synthetic treatment/exposure window, not a model-inferred diagnosis or independently verified physiological stress. `stress_effective_mask` is a simulator-derived process-limitation proxy (factor below 0.9), not independent ground truth. `stress_severity` is configured treatment intensity, not a measured plant response.
- CLI smoke: python -m synthetic_piml_lab.cli smoke --fields 3 --pixels 8 --days 120 --seed 42.
- Application 10 baseline: python -m synthetic_piml_lab.cli ndvi-baseline --fields 3 --pixels 8 --days 120 --seed 42.
- Application 04 baseline: python -m synthetic_piml_lab.cli rue-baseline --fields 3 --pixels 8 --days 120 --seed 42.
- Test suite: `PYTHONPATH=scratch python -m pytest -q scratch/synthetic_piml_lab/tests`.

## Scientific limitations

- Crop coefficients are illustrative synthetic parameters, not calibrated crop constants.
- Water/ET and senescence equations are simplified and not a validated water/energy balance model.
- Optical reflectance is idealized; no official Sentinel/Landsat spectral response, atmospheric correction, BRDF, PSF, thermal or SAR model is implemented.
- Current stress injection is controlled and simplified; it is useful for software and controlled-hypothesis tests, not real stress classification claims.
- The RUE baseline includes simple temperature/water limitation and VI-based senescence/harvest heuristics. Its harvest detector is still heuristic and can confuse persistent cloud contamination with management events.
- The generator and future learning models must be independently formulated to avoid inverse crime.

See the OpenSpec proposal and task ledger for the full research plan.
