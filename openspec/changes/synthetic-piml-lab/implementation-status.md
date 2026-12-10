# Synthetic PIML Lab — Implementation Status

**Status:** foundation, two analytical baselines and initial multi-seed evaluator implemented; no trainable PINN application is complete.
**Target package:** `scratch/synthetic_piml_lab/`
**Updated:** 2026-12-10

## Implemented and software-verified

- NumPy-only CPU package (simulator version 0.2.0) with deterministic independent RNG streams.
- Field/pixel/time simulator for synthetic radiation, temperature, precipitation, ET0, biomass, LAI, root-zone water and thermal-time phenology.
- Initial RUE/APAR and Beer-Lambert fAPAR equations.
- Minimal root-zone bucket with ET limitation, runoff and water-closure diagnostic.
- Water-deficit and heat-wave scenarios alter forcing; nutrient limitation affects growth efficiency and now has an initial canopy/reflectance pathway; harvest is a simple synthetic event.
- Idealized optical canopy/soil mixture, NDVI/SAVI/EVI, optical noise, cloud contamination and missing acquisitions.
- Separate model-facing `ObservationDataset` and evaluator-facing `GroundTruth`; this is an API separation, not a security boundary.
- Field-group and chronological split helpers; config/observation hashes and JSON run manifests.
- Regression/detection metrics, linear-interpolation and persistence NDVI baselines, and a headless Application 10 evaluator.
- First analytical Application 04 RUE baseline: empirical NDVI→fAPAR proxy, radiation, simplified temperature response, bucket-water limitation, VI-derived senescence and persistent-drop harvest heuristic. Predictors use observations only; truth is read after prediction.
- Multi-seed RUE baseline evaluator reports per-seed metrics and mean/std without tuning; tested for deterministic repeatability and duplicate/empty-seed rejection.
- CLI smoke and baseline commands.

## Latest verified test run

- Latest standalone Synthetic Lab workflow: https://github.com/Mahdikalantari555/PINN/actions/runs/48570490921 — **PASS**, 35/35 tests; compile, deterministic simulator smoke, NDVI baseline smoke and RUE baseline smoke passed.
- Separate RADIANT CPU workflow: https://github.com/Mahdikalantari555/PINN/actions/runs/48566167346 — **PASS**.
- The Synthetic Lab workflow installs only NumPy + pytest; it does not install PyTorch. RADIANT retains its separate PyTorch CPU workflow.
- Both workflows now use Node 24-compatible actions/checkout@v7, setup-python@v7 and cache@v6. Weekly GitHub Actions dependency updates are configured in `.github/dependabot.yml`.
- A CI-discovered short-simulation config bug was fixed and regression-tested: a healthy 45-day simulation no longer fails because the default stress window begins later; active stress must overlap the simulation window.
- Physical primitives now reject non-finite LAI, radiation, RUE and water-balance inputs, and negative RUE; regression tests cover these guards.
- Field split allocation now guarantees non-empty train/validation/test groups for highly skewed but valid fractions; this was found during code review and covered for 3, 4, 5 and 10 fields.
- The NDVI evaluator now produces all predictions before accessing latent truth; a guard test enforces this evaluation order.

## Scientific limitations and known design gaps

- Crop coefficients are illustrative and not calibrated.
- Water model is a one-layer bucket without drainage below field capacity, capillary rise, irrigation or runoff routing.
- ET0 is a synthetic forcing; Penman–Monteith and surface energy balance are not implemented.
- Phenology is a simplified thermal-time sigmoid.
- `stress_mask` is configured event exposure; `stress_effective_mask` is a simulator-derived process-limitation proxy (factor below 0.9). Neither is independent physiological ground truth or an expert anomaly label.
- Stress-to-canopy coupling is now represented by simple water/nutrient/heat multipliers, but the coefficients are illustrative and require independent sensitivity/negative-control testing.
- Harvest timing is fixed relative to simulation duration.
- Optical operator is idealized; no SRFs, atmospheric correction, BRDF, PSF, sensor-specific resolution, thermal or SAR model.
- Clouds are contaminated acquired observations; acquisition mask only represents missingness. A QA/contamination contract is still needed.
- No spatial coordinates/neighborhood topology, irregular acquisitions, crop/environment holdouts, model registry, trainable neural model, PINN loss, ablation engine, uncertainty calibration or dashboard exists.
- Current NDVI and RUE metrics are synthetic baseline diagnostics only. The first RUE baseline is weak on the default seed (R² = -0.442, RMSE ≈ 230 g m⁻², bias ≈ -111 g m⁻²); preserve this negative result and calibrate only on separate training seeds. These are not real-world accuracy claims.
- The generator and future learning models may share assumptions; an independent simulator and misspecified-physics controls are required to avoid inverse crime.

## Next implementation order

1. Keep the standalone NumPy-only Synthetic Lab workflow green; it is independently verified and does not install PyTorch.
2. Expand metamorphic tests and add an independently formulated simulator; stress exposure/effective-impact semantics are now explicit but still require independent physiological validation.
3. Improve the first RUE baseline using multi-seed calibration, parameter sensitivity and independent scenario validation; do not tune on the locked test seed.
4. Strengthen NDVI reconstruction evaluation with acquisition-gap strata, edge-gap handling, and multi-seed confidence intervals.
5. Add trainable conventional neural and physics-informed variants only after the above tests pass.
6. Implement ET/energy balance and multimodal operators as separate, independently tested modules.
7. Stabilize headless experiment/result APIs before dashboard work.

## Claim boundary

The current package supports **software validation and controlled synthetic demonstrations only**. It does not establish physical validity, sensor fidelity, crop-stress accuracy, or synthetic-to-real transfer.
