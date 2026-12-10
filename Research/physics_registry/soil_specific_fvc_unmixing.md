# Soil-specific temporal endmember unmixing — evidence dossier

**Status:** candidate observation-proxy experiment; code is a synthetic diagnostic only.  
**Module:** `scratch/synthetic_piml_lab/soil_unmixing.py`  
**Target:** fractional green vegetation cover (FVC), dimensionless [0, 1].  
**Explicit non-targets:** fAPAR, LAI, biomass, stress, crop yield, or a causal forecast.

## 1. Literature inspected

1. **Lobert, F., Schwieder, M., Alsleben, J., Broeg, T., Kowalski, K., Okujeni, A., Hostert, P., & Erasmi, S. (2025).** *Unveiling year-round cropland cover by soil-specific spectral unmixing of Landsat and Sentinel-2 time series.* Remote Sensing of Environment, 318, 114594. DOI: https://doi.org/10.1016/j.rse.2024.114594. Publisher record and abstract inspected. The method derives a unique bare-soil spectrum for each pixel from a soil reflectance composite and trains support-vector regression models with synthetic spectral libraries. Soil-specific modelling improved NPV and soil estimates without impairing PV. This supports investigating pixel-specific soil endmembers, but it does not validate the simplified two-endmember implementation in this repository.
2. **Meyer, T., & Okin, G. S. (2015).** *Evaluation of spectral unmixing techniques using MODIS in a structurally complex savanna environment for retrieval of green vegetation, nonphotosynthetic vegetation, and soil fractional cover.* Remote Sensing of Environment, 169, 122–130. DOI: https://doi.org/10.1016/j.rse.2015.02.013. Publisher record and abstract inspected. SMA and MESMA were evaluated against field transects. Green vegetation was retrieved more accurately than NPV or soil; MESMA generally reduced fraction error relative to simple SMA. The authors emphasize that method selection depends on the target fraction and available ancillary data.
3. **Okin, G. S. (2007).** *Relative spectral mixture analysis — A multitemporal index of total vegetation cover.* Remote Sensing of Environment, 106(4), 467–479. DOI: https://doi.org/10.1016/j.rse.2006.09.018. Publisher abstract inspected. The paper motivates multitemporal mixture indices for vegetation dynamics in coarse multispectral time series; its relative index is not an absolute FVC measurement.

## 2. Candidate formulation

For each pixel, estimate a soil endmember from the low-NDVI tail and a green-vegetation endmember from the high-NDVI tail of its available time series. For each acquisition, project the observed spectrum onto the soil-to-vegetation endmember vector:

\[
\hat f_{GV} = \operatorname{clip}_{[0,1]}
\left(
\frac{(\rho-\rho_s)^T(\rho_v-\rho_s)}
{\|\rho_v-\rho_s\|_2^2}
\right).
\]

- \(\rho\): observed three-band reflectance vector [blue, red, NIR], dimensionless.
- \(\rho_s\): per-pixel temporal soil endmember, dimensionless.
- \(\rho_v\): per-pixel temporal green-vegetation endmember, dimensionless.
- \(\hat f_{GV}\): estimated green fractional cover, dimensionless.

The projection is the constrained two-endmember least-squares solution for a single abundance coefficient after clipping to [0, 1]. It is not a full MESMA implementation.

## 3. Assumptions and validity limits

- The surface spectrum is approximated as a linear mixture of bare soil and green vegetation.
- Each pixel has at least some sufficiently bare and sufficiently green observations in the fitting time series.
- Soil and green endmembers are sufficiently spectrally separated.
- The caller supplies a valid, cloud/contamination-cleared observation mask. Acquisition presence alone is not QA.
- Endmembers are estimated from the full time series; therefore this implementation is retrospective/transductive and cannot support causal forecasting or prospective early warning.
- Three broad bands do not resolve nonphotosynthetic vegetation, residue, shadow, wet soil, atmosphere, BRDF, adjacency, or sensor spectral-response differences.
- A vegetation-cover fraction is not fAPAR. A separate validated canopy radiative-transfer relation would be required to infer absorbed PAR; no such bridge is claimed here.

## 4. Falsification and software checks

- Compare against evaluator-only synthetic mixture fraction in both the primary and independent-twin generators.
- Test boundedness, finite outputs, invalid-input rejection, minimum-observation behavior and endmember non-identifiability.
- Use the imperfect model-facing synthetic cloud-QA mask for the operational diagnostic; evaluator-only cloud truth is used only as an oracle-clear upper-bound comparison and never enters model-facing features.
- Report primary and twin errors separately. Do not select a global sensor-independent endmember library from these tests.
- Before any real sensor use, add product-specific HLS QA parsing, surface-reflectance scaling checks, band/SRF contracts, per-sensor resolution/geometry handling, and independent FVC reference data.

## 5. Current implementation boundary

The new module is a research probe, not an accepted observation operator. It estimates FVC from a per-pixel full-season endmember fit and has no real-data integration. Its current test suite is intended to establish implementation behavior and synthetic identifiability only. A successful CI run cannot establish FVC accuracy in KSC or transfer between HLS L30/S30 and Sentinel-1.

## 6. Synthetic CI diagnostic result (2026-12-10)

The first primary/twin comparison exposed an important failure: the independent twin FVC RMSE was 0.2220709, above the diagnostic acceptance threshold 0.12. This is consistent with the fact that high-NDVI temporal samples are not guaranteed to be pure green endmembers, especially when the canopy trajectory does not saturate. The failure is retained as a regression diagnostic; the threshold was not relaxed.

The primary-generator test remains below 0.12. This contrast is evidence of generator/operator dependence, not evidence of real-world FVC skill. The clear-mask test compares acquisition-only masking, imperfect model-facing synthetic QA, and evaluator-only cloud truth as an oracle upper bound. CI run: https://github.com/Mahdikalantari555/PINN/actions/runs/48625105775 (PASS).

**Decision:** do not promote the current estimator. The next scientific step is to determine whether endmember purity/variability and QA explain the twin failure, then compare per-pixel temporal endmembers with a soil-specific library/MESMA-style approach under explicit FVC targets. A future-causal variant must fit endmembers using only past/calibration observations.


### QA interface update (2026-12-10)

The synthetic observation schema now separates acquisition availability from an imperfect model-facing cloud flag with configurable omission and commission rates. The FVC tests compare acquisition-only masking, model-facing imperfect QA, and evaluator-only oracle clear sky. The oracle mask is never passed as a model feature.

A separate `hls_qa.py` decoder implements the official HLS v2.0 Fmask bit contract; see `Research/physics_registry/hls_fmask_qa.md`. This does not make the synthetic cloud QA equivalent to HLS Fmask. Actual Zarr QA arrays remain uninspected.

### HLS adapter compatibility correction (2026-12-10)

A code-path review found that the FVC estimator rejected any NaN anywhere in the reflectance cube, even when the corresponding acquisition was correctly marked invalid, and rejected all negative reflectance. Both behaviors conflict with the HLS adapter contract: fill values are represented as NaN and atmospherically corrected surface reflectance can contain small negative values. The estimator now requires finite values only where `valid_mask=True` and does not impose a [0,1] reflectance bound or clip the spectra. This preserves the caller's QA semantics and avoids silently biasing endmembers.

Regression test covers a masked NaN fill and a valid negative reflectance sample. NumPy CI [48628216337](https://github.com/Mahdikalantari555/PINN/actions/runs/48628216337): **PASS**, 104 passed / 2 skipped; compile and CLI smokes passed. Static audit remains 0 HIGH, 1 MEDIUM (existing fAPAR evaluator warning), 0 waived.


### Endmember-support and NDVI robustness guard (2026-12-10)

The estimator now reports the NDVI of its fitted soil and vegetation endmembers, their contrast, and the number of observations with a numerically valid NDVI denominator. Optional caller-supplied soil_ndvi_max and vegetation_ndvi_min thresholds can fail closed when the time series does not contain the required low- and high-cover support. They default to None: no universal thresholds are asserted, and applications must justify thresholds for their crop, soil, sensor and season. The estimator remains retrospective and these checks are support diagnostics, not proof that an endmember is pure soil or pure green vegetation.

NDVI now uses its signed denominator and marks near-zero denominators invalid for endmember ranking instead of forcing them to a small positive value. Reflectance-valid observations with invalid NDVI can still receive a projected fraction only when the other observations establish identifiable endmembers.

Regression tests cover a trajectory with no supported bare-soil or dense-vegetation state (fail-closed with application thresholds), a supported trajectory, negative reflectance denominators, and near-zero denominators. These are software/diagnostic checks, not empirical validation.
