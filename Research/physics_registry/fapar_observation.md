# Optical observation model for fAPAR — evidence dossier

**Status:** literature review for a candidate observation-proxy experiment. No new fAPAR retrieval is approved.  
**Code context:** scratch/synthetic_piml_lab/fapar_calibration.py, reconstruction.py, primary and independent synthetic reflectance operators.  
**Target:** fraction of incident PAR absorbed by photosynthesizing canopy tissue (fAPAR), dimensionless [0,1].  
**Important distinction:** NDVI, SAVI, fractional green vegetation cover (GVF/FVC), LAI and fAPAR are related but are not interchangeable variables.

## 1. Evidence reviewed

1. **Myneni, R. B., & Williams, D. L. (1994).** *On the relationship between FAPAR and NDVI.* Remote Sensing of Environment, 49(3), 200–211. DOI: [10.1016/0034-4257(94)90016-7](https://doi.org/10.1016/0034-4257(94)90016-7). Publisher/author PDF inspected. Their 3-D radiative-transfer analysis supports a relationship between TOC NDVI and fAPAR, but explicitly finds sensitivity to soil background, leaf optical properties, atmospheric optical depth and bidirectional geometry. In particular, increasing soil reflectance can increase fAPAR while decreasing TOC NDVI. A simple linear relationship is proposed only under stated conditions.
2. **Huete, A. R. (1988).** *A soil-adjusted vegetation index (SAVI).* Remote Sensing of Environment, 25(3), 295–309. DOI: [10.1016/0034-4257(88)90106-X](https://doi.org/10.1016/0034-4257(88)90106-X). Full author-hosted PDF inspected. SAVI shifts the origin in red–NIR reflectance space to reduce first-order soil-background effects; experiments over cotton and range grass on different soil backgrounds nearly eliminated soil-induced variation in vegetation indices. This is a soil-adjustment method, not a direct fAPAR measurement.
3. **Carlson, T. N., & Ripley, D. A. (1997).** *On the relation between NDVI, fractional vegetation cover, and leaf area index.* Remote Sensing of Environment, 62(3), 241–252. DOI: [10.1016/S0034-4257(97)00104-1](https://doi.org/10.1016/S0034-4257(97)00104-1). Publisher abstract inspected. Their radiative-transfer model emphasizes that NDVI, LAI and fractional cover are dependent, and LAI and fractional cover are not necessarily independent depending on how LAI is defined.
4. **Gutman, G., & Ignatov, A. (1998).** *The derivation of the green vegetation fraction from NOAA/AVHRR data for use in numerical weather prediction models.* International Journal of Remote Sensing, 19(8), 1533–1543. DOI: [10.1080/014311698215333](https://doi.org/10.1080/014311698215333). Publisher abstract inspected. Their linear NDVI scaling estimates green vegetation fraction using bare-soil and dense-vegetation NDVI endpoints. This is GVF, not fAPAR; the two must not be conflated.

## 2. Consequences for this repository

- The current fixed linear mapping clip((NDVI - 0.10) / 0.70, 0, 1) is a synthetic heuristic, not a universal fAPAR law.
- The current synthetic primary operator varies soil reflectance across pixels. The independent twin uses a different nonlinear canopy/soil mixing law. The 8-fold calibration experiment shows that a monotone NDVI→fAPAR fit can improve the primary generator while worsening all independent-twin folds. This is consistent with observation-operator dependence.
- SAVI is a defensible candidate feature to test because the primary literature supports reducing first-order soil-background effects. It is not justified to relabel SAVI as fAPAR or assume it solves atmosphere, BRDF, leaf-optical and sensor-response effects.
- A linear NDVI→GVF formula from Gutman & Ignatov is not an fAPAR retrieval. Do not use GVF as if it were absorbed PAR without a separate canopy radiative-transfer relationship.

## 3. Candidate experiment — implemented as a synthetic diagnostic

Compare the following model-facing predictors using identical train/validation seeds:

1. Fixed NDVI linear proxy (existing baseline).
2. Train-seed isotonic NDVI→latent-fAPAR calibration (synthetic upper-bound diagnostic).
3. Fixed SAVI feature with an independently specified mapping.
4. Train-seed isotonic SAVI→latent-fAPAR calibration (synthetic upper-bound diagnostic).

Use disjoint primary-generator train/validation seeds and an independent-twin holdout. Report paired per-seed RMSE/MAE/bias, calibration curves, out-of-range behavior and monotonicity. Stratify by soil background, canopy cover/phenology stage and crop. Keep clouds, atmospheric contamination and geometry as separate stressors; do not silently absorb them into a single calibration curve.

## 4. Decision gates

- No global NDVI/SAVI-to-fAPAR mapping is approved based on the current synthetic tests.
- Synthetic latent fAPAR may be used for positive-control calibration experiments only. It is not available in operational HLS inputs.
- A real retrieval requires surface-reflectance quality control, sensor-specific spectral response/processing, soil-background treatment, and independent reference measurements or a validated radiative-transfer/LAI product.
- Any selected proxy must demonstrate transfer across sensor/operator and soil strata, not just random-seed holdout within one generator.


### 3.1 Eight-fold comparison: NDVI versus SAVI

Workflow [48621321942](https://github.com/Mahdikalantari555/PINN/actions/runs/48621321942) passed all NumPy tests and CLI smokes. The paired sweep used 8 disjoint train/primary-validation/twin-validation seed triplets, 1,080 pixel-days per holdout per fold, 16 quantile bins, and a fixed SAVI soil-adjustment L=0.5.

| Holdout | Predictor/calibrator | Mean RMSE ± SD | Mean paired ΔRMSE vs fixed NDVI | Worse folds |
|---|---|---:|---:|---:|
| Primary | Fixed linear NDVI | 0.3034 ± 0.0196 | reference | — |
| Primary | Isotonic NDVI | 0.2348 ± 0.0479 | −0.0686 | 1/8 |
| Primary | Isotonic SAVI (L=0.5) | 0.2256 ± 0.0491 | −0.0778 | 1/8 |
| Independent twin | Fixed linear NDVI | 0.2724 ± 0.0178 | reference | — |
| Independent twin | Isotonic NDVI | 0.3220 ± 0.0480 | +0.0496 | 8/8 |
| Independent twin | Isotonic SAVI (L=0.5) | 0.3364 ± 0.0422 | +0.0640 | 8/8 |

SAVI gives a small additional in-domain improvement over isotonic NDVI (mean RMSE 0.2256 vs 0.2348), but it does not solve domain transfer: it is worse than the fixed NDVI baseline on all 8 twin folds. This supports the literature-based concern that a vegetation-index calibration depends on the observation operator/background. Do not select either isotonic map as a global sensor-independent fAPAR retrieval. SAVI remains a promising soil-adjusted predictor for a sensor-/soil-specific model, pending real reference data.


## 5. MSAVI2 candidate — literature basis and testable hypothesis

**Primary source inspected:** Qi, J., Chehbouni, A., Huete, A. R., Kerr, Y. H., & Sorooshian, S. (1994), *A modified soil adjusted vegetation index*, Remote Sensing of Environment, 48(2), 119–126, DOI [10.1016/0034-4257(94)90134-1](https://doi.org/10.1016/0034-4257(94)90134-1). The author/publisher-hosted paper was inspected, especially the derivation of the inductive MSAVI2 (Eq. 19, pp. 123–124) and its cotton ground/aircraft evaluation and limitations (pp. 124–126). The paper derives a self-adjusting soil factor rather than a fixed SAVI L. It reports lower soil-background sensitivity and a larger vegetation-index dynamic range than SAVI for the cotton datasets, while explicitly noting that view-angle, atmospheric and illumination effects still require testing and that its validation was ground/aircraft based, not satellite based.

For red and NIR reflectance, the implemented MSAVI2 candidate is:

\[
\mathrm{MSAVI2}=\frac{2\rho_{NIR}+1-
\sqrt{(2\rho_{NIR}+1)^2-8(\rho_{NIR}-\rho_{red})}}{2}.
\]

Both reflectances are dimensionless surface-like reflectance fractions in [0,1] in this idealized simulator. The radicand must be non-negative; implementation will reject non-finite inputs and clamp only tiny negative floating-point roundoff to zero, not silently repair physically invalid spectra. MSAVI2 is a vegetation index, not fAPAR, LAI, FVC, or a reflectance forward model.

**Hypothesis:** MSAVI2 may reduce sensitivity to the primary simulator's varying soil background relative to NDVI/SAVI. It may still fail independent-twin transfer because the twin changes canopy mixing, soil ranges, noise and cloud contamination. The experiment is a proxy-ranking falsification test, not an fAPAR retrieval validation.

**Pre-registered comparison:** fixed linear NDVI baseline; train-seed isotonic NDVI; train-seed isotonic SAVI (L=0.5); train-seed isotonic MSAVI2. Keep identical folds, calibration labels, binning and acquisition interpolation. Report primary and independent-twin holdouts, paired per-fold RMSE effects, and stratification by latent fAPAR quartile (evaluator-only). No soil-stratified claims are possible until soil endmembers are explicitly retained in evaluator truth. Clouds remain present in acquired observations and are not masked by this experiment; this is a known contamination limitation shared across methods.

**Decision rule:** MSAVI2 is not promoted as a global fAPAR mapping unless it beats the fixed NDVI baseline on both primary and independent-twin holdouts with stable paired effects and no material low-/high-fAPAR failure. Even then it remains synthetic-only until validated against independent canopy absorption/LAI measurements and sensor-specific HLS reflectance.

## 5.1 Eight-fold NDVI/SAVI/MSAVI2 result (2026-12-10)

Workflow [48622990955](https://github.com/Mahdikalantari555/PINN/actions/runs/48622990955) passed the targeted static physics-integrity audit, all NumPy tests, compilation, and the complete CLI smoke sequence including the 8-fold comparison. The experiment used 8 disjoint train/primary-validation/twin-validation seed triplets, 1,080 pixel-days per holdout per fold, and 16 quantile bins.

| Holdout | Method | Mean RMSE ± SD | Mean paired ΔRMSE vs fixed NDVI | Worse folds |
|---|---|---:|---:|---:|
| Primary | Fixed linear NDVI | 0.3034 ± 0.0196 | reference | — |
| Primary | Isotonic NDVI | 0.2348 ± 0.0479 | −0.0686 | 1/8 |
| Primary | Isotonic SAVI | 0.2256 ± 0.0491 | −0.0778 | 1/8 |
| Primary | Isotonic MSAVI2 | **0.2228 ± 0.0503** | **−0.0806** | 1/8 |
| Independent twin | Fixed linear NDVI | **0.2724 ± 0.0178** | reference | — |
| Independent twin | Isotonic NDVI | 0.3220 ± 0.0480 | +0.0496 | 8/8 |
| Independent twin | Isotonic SAVI | 0.3364 ± 0.0422 | +0.0640 | 8/8 |
| Independent twin | Isotonic MSAVI2 | 0.3316 ± 0.0411 | +0.0592 | 8/8 |

MSAVI2 gives the best mean in-domain RMSE, but its small advantage over SAVI is not statistically tested and is not evidence of a meaningful scientific difference. Crucially, all three train-seed calibrated indices remain worse than fixed NDVI on every independent-twin fold. MSAVI2 therefore does **not** solve observation-operator transfer and is not selected as a global fAPAR proxy.

Latent-fAPAR quartile metrics are emitted by the evaluator to expose low-/high-canopy failure modes. They are diagnostic only: fAPAR quartiles are not available to an operational model. Soil-stratified evaluation is still absent because soil endmembers are not retained as a structured evaluator field. Acquired clouds remain in the index series and are not QA-masked; this experiment does not test cloud robustness.

**Decision:** retain MSAVI2 as a candidate input feature for future sensor-/soil-specific experiments, not as fAPAR truth or a production correction. Next, test a reflectance-level soil-endmember/soil-line treatment and explicitly model cloud QA; do not spend more effort tuning monotone calibration curves against latent fAPAR alone.
