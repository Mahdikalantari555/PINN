# CPGNet implementation report

Date: 2026-12-12  
Status: **model-core and synthetic harness implemented; physical kernel remains candidate; MPC integration and real-data validation blocked pending scientific/data contracts**.

## Implemented

- Sensor-aware masked temporal encoder with sensor-stream embeddings.
- Interval-aware GRU state transition with explicit elapsed time.
- Latent state proxies b, v, phi, q; b is bounded normalized development proxy, not biomass.
- Differentiable candidate RUE/APAR/temperature process kernel with mandatory explicit units, bounds, reference note and proxy conversion scale.
- Process-guided transition: physical increment plus learned unresolved-process increment; negative increments are possible.
- Observation likelihood, process-residual, dynamics and phenology regularization terms.
- Phenology and anomaly heads; anomaly scores use prequential predictive innovations computed before assimilating the current observation.
- Missing-observation and missing-forcing masks; incomplete APAR/temperature forcing disables the physical increment for that interval.\n- Array-level HLS + Sentinel-1 chunk adapter that aligns irregular sensor dates, applies interval forcing once per date, and prevents same-day double process increments.
- Synthetic generator with variable periodic behavior, regrowth/harvest-like events, synthetic anomalies, irregular cadence, sensor offsets, observation gaps and missing weather.
- Data-only cycle-free, hybrid cycle-free, hybrid cycle-aware and cycle-dependent comparator modes.

## Local verification in the implementation container

- Local `PYTHONPATH=. pytest -q`: **30 passed**. GitHub Actions run 48879644353 also passed all 26 tests.
- `python -m cpgnet.benchmark --epochs 3`: finite outputs; loss decreased from 0.3746 to 0.2988 in the recorded run; 6,239 parameters; approximately 0.25 seconds CPU.
- Five-seed exploratory comparison, 8 epochs per model, seeds 3/7/17/29/41:

| Variant | Mean synthetic anomaly AUPRC | SD | Mean management-event alarm rate* |
|---|---:|---:|---:|
| Data-only cycle-free | 0.2721 | 0.0448 | 0.0186 |
| Hybrid cycle-free | 0.2952 | 0.0498 | 0.0277 |
| Hybrid cycle-aware | 0.2763 | 0.0364 | 0.0095 |
| Cycle-dependent comparator | 0.2601 | 0.0217 | 0.0182 |

*At a per-run threshold set to the 95th percentile of normal synthetic scores. This is a diagnostic of false alarms on simulated management events, not a calibrated operational false-positive rate.

The hybrid cycle-free arm has the highest mean in this small synthetic benchmark, but the improvement is modest relative to seed variability and its management-event alarm rate is higher than the cycle-aware arm. This is **not evidence of statistically reliable superiority**. The generator is synthetic and cannot establish crop transfer, field stress detection or physical validity.

## Scientific evidence status

The candidate process kernel follows the broad light-use-efficiency framework: productivity is related to APAR and conversion efficiency. Monteith (1972) is foundational, but its abstract explicitly notes overestimation during reproductive growth. FAO WaPOR methodology distinguishes incoming shortwave radiation, PAR fraction, fAPAR, light-use efficiency, temperature and soil-moisture stress terms. MODIS MOD17 ATBD describes APAR-based productivity and notes vegetation-type dependence. These sources justify a research hypothesis, not a universal crop-independent parameterization.

References:
- Monteith, J. L. (1972). *Solar radiation and productivity in tropical ecosystems*. Journal of Applied Ecology, 9(3), 747–766. DOI: https://doi.org/10.2307/2401901
- FAO WaPOR methodology: https://www.fao.org/fileadmin/user_upload/faoweb/RS-WP/pdf_files/Web_WaPOR-beta_Methodology_document_Level1.pdf
- NASA MODIS MOD17 ATBD: https://modis.gsfc.nasa.gov/data/atbd/atbd_mod16.pdf
- Sinclair, T. R. & Muchow, R. C. (1999). Radiation use efficiency. *Advances in Agronomy*. DOI: https://doi.org/10.1016/S0065-2113(08)60914-1

No APAR/fAPAR observation operator or temperature-response curve is approved for the current MPC archive. No physical coefficient values are approved. Current synthetic configs are explicitly synthetic-only.

## Blockers before real archive use

1. APAR/fAPAR derivation and units must be specified and validated. NDVI is not accepted as direct APAR.
2. A defensible temperature-response function and its crop/domain limits must be selected.
3. Latent-state/process conversion scale needs independent calibration or a clearly normalized proxy interpretation; absolute biomass/RUE claims are prohibited.
4. Current MPC weather variables and time aggregation must be audited for forcing compatibility. No direct soil/plant water observations are available, so no water-stress attribution.
5. The HLS Zarr group extractor, Sentinel-1 RTC array adapter and array-level sequence adapter are implemented and fixture-tested. A path/ROI orchestration wrapper, Stage-1 weather manifest loader, Sentinel-1 RTC file reader/resampler and real-archive integration run remain absent.
6. 2025 must remain sealed for final temporal evaluation. Do not fit transforms, thresholds or hyperparameters on 2025.
7. Cross-crop generalization cannot be tested with only the current KSC farm subset absent verified independent crop domains.

## Claim ceiling

Software/synthetic status only. No MPC run, archive acceptance, G2/G3 promotion, early-warning claim, stress accuracy claim or crop-universal claim is supported by this report.


## Integrity gate status

- Local compileall: passed.
- Local tests: 23 passed, including C1–C5 runtime-contract and multisensor-adapter coverage.
- Exact repository static audit in GitHub Actions run 48880229059: 0 findings, 0 HIGH, 0 MEDIUM, 0 waived across 10 CPGNet Python files.
- Independent read-only physics-auditor verdict: **not performed in this environment**. Training remains blocked until this review is completed.
- GitHub Actions run 48881040364 completed successfully: 30 tests, static audit, and synthetic smoke all passed; CI smoke loss 0.37462 -> 0.29884, 6,239 parameters, 0.294 s CPU.
- The physics research-first dossier has been expanded using inspected FAO WaPOR, NASA MOD17 ATBD and Blatchford et al. (2019) sources. The candidate RUE/APAR kernel remains unapproved for MPC training.

## Additional crop-agnostic limitation

The current candidate kernel contains one global learned RUE coefficient shared by the model. This is a deliberately small within-domain research baseline, not a crop-universal efficiency model. FAO WaPOR describes LUE as land-cover-specific; NASA MOD17 and the independent Blatchford et al. review also document vegetation/crop dependence. A hierarchical or field-conditioned effective-efficiency prior may be needed for cross-domain transfer, but it must be identifiable and independently calibrated; adding a flexible per-pixel RUE head without constraints would merely absorb unexplained errors.
