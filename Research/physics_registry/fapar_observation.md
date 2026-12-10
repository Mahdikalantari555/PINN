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

## 3. Candidate experiment — not yet implemented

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
