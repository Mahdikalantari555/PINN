# Synthetic PIML Remote-Sensing Laboratory

**Status:** CPU-first synthetic research harness with several baseline/prototype applications. It is not a validated crop model, sensor simulator, or real-world PINN.

This package runs offline and does not read satellite archives, meteorological APIs, field measurements, or manually annotated data. The NumPy simulator and the PyTorch training experiments have separate CI workflows.

## Implemented modules

- Primary deterministic field/pixel/time simulator with independent random streams, weather, biomass, LAI, root-zone water, thermal-time phenology and idealized optical reflectance.
- Structurally independent second generator (`independent_twin.py`) with a depletion-based water bucket, piecewise thermal-time canopy and different spectral mixing. It is an inverse-crime diagnostic, not an agronomic gold standard.
- RUE/APAR and Beer-Lambert fAPAR primitives; a minimal water bucket with closure diagnostics and metamorphic tests.
- Analytical RUE biomass baseline using NDVI-derived fAPAR, crop-specific synthetic RUE priors, simple temperature/water limitation and heuristic senescence/harvest.
- RUE sensitivity, calibration on disjoint training seeds with frozen validation seeds, primary-to-independent-twin evaluation, and an oracle-vs-observation-proxy parameter-recovery diagnostic. The fAPAR calibration diagnostic compares fixed NDVI with isotonic NDVI, SAVI (L=0.5), and MSAVI2 mappings using latent fAPAR labels available only to the synthetic evaluator; all calibrated mappings currently fail independent-twin transfer. Oracle-only latent APAR/RUE/factor arrays live only in the evaluator-side GroundTruth schema.
- Phenology-stage-aware peer anomaly baseline.
- NDVI reconstruction baselines and contiguous-gap benchmark stratified by gap length and gap position.
- Matched CPU MLP and simplified physics-regularized biomass model; reports in-domain and independent-generator performance.
- Initial cross-crop/cross-generator transfer probe.
- Daily FAO-56-form ET0 calculation from explicit meteorological inputs and a simplified energy-limited ETa/LE/H closure module.
- Reproducibility manifests, field/temporal split helpers and regression/detection metrics.

## Commands

Run from the repository root:

```bash
# NumPy-only smoke and test suite
PYTHONPATH=scratch python -m synthetic_piml_lab.cli smoke --fields 3 --pixels 8 --days 120 --seed 42
PYTHONPATH=scratch python -m pytest -q scratch/synthetic_piml_lab/tests

# NDVI reconstruction and phenology anomaly baselines
PYTHONPATH=scratch python -m synthetic_piml_lab.cli ndvi-gap-benchmark --fields 2 --pixels 4 --days 90 --gap-lengths 1 5 10
PYTHONPATH=scratch python -m synthetic_piml_lab.cli phenology-anomaly --fields 2 --pixels 8 --days 120

# RUE calibration: calibration seeds and validation seeds must be disjoint
PYTHONPATH=scratch python -m synthetic_piml_lab.cli rue-calibrate --quick --fields 2 --pixels 3 --days 75 --calibration-seeds 101 102 --validation-seeds 201 202
# Oracle positive control vs NDVI/bucket observation-proxy recovery (synthetic only)
PYTHONPATH=scratch python -m synthetic_piml_lab.cli rue-recovery --fields 3 --pixels 8 --days 120 --seed 742
PYTHONPATH=scratch python -m synthetic_piml_lab.cli rue-recovery --generator twin --fields 2 --pixels 6 --days 90 --seed 743 --crop-types sugarcane
# Synthetic-supervised NDVI/SAVI/MSAVI2-to-fAPAR proxy comparison; not a real retrieval
PYTHONPATH=scratch python -m synthetic_piml_lab.cli fapar-calibrate --fields 2 --pixels 6 --days 90 --seed 821 --validation-seed 822 --twin-seed 823 --bins 16
PYTHONPATH=scratch python -m synthetic_piml_lab.cli fapar-calibrate-sweep --fields 1 --pixels 2 --days 50 --seed 830 --train-seeds 831 832 833 --validation-seeds 841 842 843 --twin-seeds 851 852 853 --bins 8
PYTHONPATH=scratch python -m synthetic_piml_lab.cli rue-identifiability --quick --fields 1 --pixels 3 --days 60 --seeds 111 112
PYTHONPATH=scratch python -m synthetic_piml_lab.cli rue-cross-generator --fields 2 --pixels 3 --days 75 --calibration-seeds 101 --validation-seeds 201 202

# CPU PyTorch models (requires torch)
PYTHONPATH=scratch python -m synthetic_piml_lab.cli train-growth --fields 3 --pixels 8 --days 120 --epochs 100 --seed 71 --validation-seed 72
PYTHONPATH=scratch python -m synthetic_piml_lab.cli transfer-growth --fields 1 --pixels 2 --days 60 --epochs 5 --source-crop maize --target-crop wheat
```

The trainable comparison is supervised on synthetic latent biomass. Its physics term is a simplified discrete RUE/APAR-minus-senescence residual; it is not a full mechanistic PINN. Treat small CI runs as wiring/regression checks, not scientific performance evidence.

## Label and evaluation semantics

- `stress_mask` and `stress_type` describe configured treatment/exposure, not independently verified plant stress.
- `stress_effective_mask` is a simulator-derived process-limitation proxy, not independent physiological ground truth.
- `stress_severity` is configured treatment intensity, not a measured plant response.
- `GroundTruth` is a separate evaluator API, not a hard security boundary. Supervised synthetic training deliberately accesses synthetic targets.
- Cloud-contaminated acquisitions remain visible to model inputs; missing acquisitions are separately masked.

## Scientific limitations

- Crop coefficients and crop-specific RUE priors are illustrative synthetic values, not field-calibrated parameters. The RUE oracle recovery uses latent truth for a positive control; only the separate proxy arm uses model-facing inputs.
- The RUE baseline remains weak and its calibration may not improve held-out errors. Do not select parameters using final test seeds.
- The independent twin differs structurally but remains idealized; passing its tests does not establish real-world validity.
- Water/ET and energy equations are simplified. The ET module requires explicit meteorological forcing and is not an operational satellite ET estimator.
- Optical reflectance is idealized; no official Sentinel/Landsat spectral response, atmospheric correction, BRDF, PSF, sensor-specific resolution, thermal or SAR operator is implemented.
- The anomaly detector is heuristic; expert labels, spatial context and independent validation remain open.
- No current result demonstrates real crop-stress detection, ET accuracy, or synthetic-to-real transfer.

See `openspec/changes/synthetic-piml-lab/proposal.md`, `tasks.md`, and `implementation-status.md` for the research plan and verified status.
- Experimental soil-specific temporal endmember unmixing diagnostic for fractional green cover (FVC), explicitly separate from fAPAR; retrospective only and dependent on an externally supplied QA-cleared mask. Evidence dossier: `Research/physics_registry/soil_specific_fvc_unmixing.md`.
- Synthetic cloud QA is now model-facing and distinct from acquisition availability, with explicit false-positive/false-negative rates and RNG isolation; it is not an HLS QA emulator.
- HLS v2.0 Fmask bit decoder at `hls_qa.py` exposes cloud, adjacency, shadow, snow/ice, water and AOT levels. Water is preserved by default; the clear-mask policy is configurable. It is unit-tested on synthetic QA bytes, not yet exercised on the real Zarr. Evidence dossier: `Research/physics_registry/hls_fmask_qa.md`.
- HLS L30/S30 product-specific band-role contract at `hls_contract.py`: resolves common NBAR channels, distinguishes TOA-only and thermal layers, and records BRDF/bandpass adjustment plus source scale/fill metadata. Unit tests guard band-code collisions; actual Zarr aliases still require verification.
- HLS scene adapter at `hls_observation.py`: explicit raw-int16 vs already-scaled input, semantic common-NBAR stack, fill/radiometric masks, optional Fmask QA, and a separate L30 thermal brightness-temperature branch. It does not read Zarr or infer scene metadata; see `Research/physics_registry/hls_observation_adapter.md`.
