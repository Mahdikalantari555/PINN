# PINN Architecture and Design Decisions

This file records cross-cutting architecture decisions and verified design boundaries. RADIANT and the Synthetic PIML Lab are separate experimental tracks; passing one track's tests does not validate the other.

## Existing RADIANT decisions

- D23: Owner authorization for RADIANT real-data work is recorded in Research/41_RADIANT_Training_Authorization_2026-12-10.md (split = group+year disjoint, not pixel-only; fail-closed CLI only). The radiant train CLI remains a gate checker: it verifies manifest hashes, authorization, a locked RadiantSplit, official SRF presence, the exact u2 unit contract and SAR-disabled status, then writes a BLOCKED report (exit 2) with no training, checkpoint or metric while any prerequisite is unresolved. The TokenBatch builder implements D-ANGLE-1 NBAR geometry and now carries explicit farm/block groups, weather provenance, product and platform IDs, and canonical six-band reflectance. S30 NIR maps B8A/nir08a to the shared NIR slot; broad B08 is excluded. RADIANTModel routes through a five-platform decoder bank; real training requires all five gate-passed decoders. Soil brightness is a per-pixel bounded trait [0.5,2.0] with a prior. Stage-1 requests daily 10 m mean wind in m/s and derives FAO-56 u2. A non-authorized RadiantSplit draft and leakage-safe calendar/persistence baselines exist. Still required before real training: five-sensor R0 v3 pass, actual 32-field weather re-fetch/provenance/ET0 cross-check, real MPC archive confirmation, calibration/spatial split lock, and independent physics-auditor READY TO TRAIN verdict. The CLI itself does not bypass these gates.
- D22: The residual head previously received a zero state placeholder, so its correction was not conditioned on the evolving physical state. The rollout now accepts a per-step residual callback and the model conditions it on current state, daily forcing and encoder context. This remains a learned discrepancy, not a physical law; balance diagnostics are pre-residual and a no-residual ablation is still required.
- D21: Senescence previously removed biomass from live B but returned only 20% to R_brown, leaving 80% unaccounted. The process now transfers the full senesced amount to the simplified dead/brown pool and models first-order decay explicitly; continuous and event mass-balance diagnostics/tests were added. Attached senescent tissue and surface trash remain aggregated, pool caps can still break closure, and R1.3 remains unverified.
- D20: The 70/30 canopy-removal and residue-return assumptions were hidden constants. They are now explicit bounded config parameters, passed to the process kernel and tested for configurability; defaults remain provisional. RADIANT's aggregate biomass state is not equivalent to APSIM-Sugarcane's separate leaf, cabbage, structural-stem, root, sucrose and residue pools. A crop-specific multi-pool harvest model remains future work.
- D21: Irrigation was previously applied as a direct post-step increase to root-zone water without entering the water budget. It is now an explicit 25 mm event input flux in infiltration, included in the water-balance error diagnostic.
- D22: The learned residual correction previously perturbed conserved stocks (biomass, root-zone water and residue) without corresponding fluxes. It is now masked away from those stocks; only biochemical/memory states may receive this discrepancy correction. These changes do not establish calibration or pass R1.
- D19: Root-zone ET demand could exceed available water and then be hidden by state clipping, creating a mass-balance defect at the lower soil-water bound. Actual ET is now capped by available water after infiltration, and a continuous-step water-balance error diagnostic/test was added. This excludes event jumps and learned residual corrections; the test remains unexecuted and R1.3 remains open.
- D17: RADIANT event jumps previously made planting destroy 90% of standing biomass and added canopy-removal residue without removing standing biomass. Updated the provisional event bookkeeping: planting/unknown are indicators without arbitrary biomass jumps; canopy removal transfers removed biomass to residue/export (70/30 provisional split). The split is not locally calibrated and requires crop-specific review; R1/R2 remain open.
- D19: RADIANT training previously sampled terminal `future` masks while rolling out with realized full-horizon weather. Removed that mode from trainer sampling. The remaining held-out objective is named `masked_observation`, not forecast; actual forecast experiments must use forecast-vintage forcing and the explicit `true_forecast` contract.
- D20: RADIANT event probabilities are still exploratory latent variables, not validated event detections. Planting/unknown currently have no state jump; canopy removal/irrigation/flood can influence process states, but the event sparsity term alone is not event supervision. R2 remains not passed.
- D18: RADIANT objective previously penalized the same residual correction as both `dynamics` and `residual`. Disabled the undefined independent dynamics loss (default weight 0) and retained one normalized residual regularizer. A true process-closure loss is not implemented and must not be claimed.
- D16: true_forecast previously reused full daily weather without checking forecast vintage. Added fail-closed weather-source and issue-day requirements; reanalysis/unknown-vintage forcing is rejected for forecast horizons. This is a causal data-contract guard, not a forecast-skill result.


## Synthetic PIML Remote-Sensing Laboratory

**Package:** `scratch/synthetic_piml_lab/`  
**Purpose:** CPU-first, offline, controlled experiments for physical-process-informed crop-growth and remote-sensing models. This is a research harness, not a production crop model and not yet a full PINN.

### Data flow and trust boundary

1. `SimulationConfig` deterministically generates environment/field/pixel/time trajectories with independent RNG streams.
2. The simulator creates latent process truth (biomass, LAI, root-zone water, APAR/fAPAR, crop RUE, daily growth/senescence, limitation factors) and a separate model-facing observation dataset (optical reflectance/indices, weather, acquisition/cloud/missingness masks).
3. Model code receives `ObservationDataset` through `training_view()`; evaluator-only latent fields are available only through `evaluation_truth()`.
4. The primary generator and independent twin intentionally use different process/observation parameterizations. Their holdout comparison is a falsification/domain-shift probe, not proof of real-world realism.
5. The latent oracle arrays added for RUE recovery and fAPAR calibration must never be added to model features or training APIs.

### Current process and model scope

- Daily RUE/APAR biomass increment with Beer-Lambert interception in primary simulator truth; a separate independent-twin process equation is used for domain-shift checks.
- Simplified root-zone water bucket, ET0/energy primitives and thermal-time phenology.
- Idealized three-band optical reflectance with soil/canopy mixing, cloud contamination and missing acquisitions.
- Analytical RUE baseline, simple NDVI reconstruction/anomaly baselines, trainable temporal MLP with a simplified RUE/APAR growth regularizer, and a deliberately wrong-sign physics arm.
- fAPAR diagnostics compare fixed linear NDVI with synthetic-supervised isotonic NDVI, SAVI (L=0.5) and Qi et al. (1994) MSAVI2 mappings. These calibrators use latent fAPAR labels only for synthetic calibration/evaluation; no such labels are available in operational HLS imagery. Eight-fold results show all three calibrated mappings improve primary-generator fit but worsen independent-twin transfer in 8/8 folds; MSAVI2 is not a global fAPAR retrieval.

### Verified software status and claim boundary

- NumPy CI: 75 passed, 2 skipped on the latest verified run; CLI smoke includes RUE oracle/proxy recovery and an 8-fold NDVI/SAVI calibration transfer experiment.
- PyTorch CPU CI: passed trainable tests, compile, CPU smoke, cross-crop transfer, paired three-arm physics falsification and the static physics-integrity audit (0 findings).
- These are software/synthetic diagnostics only. There is no validated real KSC biomass, fAPAR, ET or crop-stress result.
- Current RUE/fAPAR/water proxies are structurally underidentified and operator-dependent. The isotonic NDVI/SAVI mappings improve primary-generator fit but fail transfer to the independent twin. Do not select a global fAPAR mapping or increase model capacity to mask this failure.
- No RADIANT result should be inferred from Synthetic PIML CI, and no Synthetic PIML result should be inferred from RADIANT CI.

### Next architecture gates

1. Improve the observation model using reflectance-level soil-line/endmember treatment and explicit cloud QA; NDVI/SAVI/MSAVI2 calibration curves fail independent-twin transfer. Distinguish fAPAR from GVF/FVC and vegetation indices.
2. Add independent parameter-recovery and identifiability experiments for initial biomass, RUE and water limitation.
3. Add field/sensor/crop/environment holdouts and uncertainty/calibration reports.
4. Implement ET estimation as a separate application with independent energy/water closure and references.
5. Do not promote the package to real-data training until the physical-integrity review, truth-isolation checks, observation model and real-data QA contracts are independently reviewed.

## Synthetic optical observation diagnostic: soil-specific FVC unmixing

- Added `scratch/synthetic_piml_lab/soil_unmixing.py` and the evidence dossier `Research/physics_registry/soil_specific_fvc_unmixing.md`.
- The diagnostic estimates **fractional green vegetation cover (FVC)**, not fAPAR, from a two-endmember linear mixture using per-pixel temporal soil and green endmembers and a clipped least-squares abundance projection.
- This is a deliberately limited, retrospective/transductive candidate. It estimates endmembers from the full pixel time series; it is not suitable for causal forecasting. It assumes a caller-supplied clear-observation mask, while the current ObservationDataset still lacks operational cloud QA.
- It does not model NPV/residue, shadows, wet soil, atmospheric effects, BRDF, adjacency, sensor SRF, or HLS sensor differences. Three broad bands cannot justify a full canopy radiative-transfer claim.
- FVC must not be substituted for fAPAR, LAI, or biomass. A separate, independently validated radiative-transfer relation is required before FVC can drive APAR.
- **Defect register:** operational optical QA and sensor-specific observation operators remain OPEN; temporal endmember stability and independent reference validation remain OPEN. CI can only establish software behavior and synthetic diagnostic behavior.

## Synthetic observation QA contract

- `ObservationDataset` now separates acquisition availability (`observation_mask`) from an imperfect model-facing `cloud_qa_mask`; `clear_observation_mask` is the explicit conjunction.
- The synthetic QA generator has independent false-negative and false-positive rates and an independent RNG stream. Changing QA error rates must not change process truth or the underlying noisy reflectance.
- This is a synthetic cloud-QA interface only. It is not HLS Fmask, and it does not model shadow, snow, water or aerosol flags.

## HLS v2.0 Fmask QA decoder

- Added `scratch/synthetic_piml_lab/hls_qa.py` and `Research/physics_registry/hls_fmask_qa.md`.
- Decodes HLS v2.0 bits 1–5 and AOT bits 6–7; bit 0 remains reserved. The parser validates float32-stored integral QA values before uint8 conversion and treats 255 as the current Zarr nodata sentinel.
- Default policy masks cloud, cloud shadow, adjacent cloud/shadow, snow/ice and high aerosol; water is exposed but not masked by default. Policy is explicit and configurable.
- The parser is unit-tested on constructed QA bytes only. It has not yet been run against actual KSC Zarr values or per-scene metadata.

## HLS L30/S30 product-specific band contract

- Added `scratch/synthetic_piml_lab/hls_contract.py` and `Research/physics_registry/hls_band_contract.md`.
- Common NBAR semantic mapping is explicit: L30 B05/B06/B07 map to NIR-narrow/SWIR1/SWIR2, while S30 equivalents are B8A/B11/B12. S30 B05/B06/B07 are red-edge, not those common channels.
- Product collisions are encoded: L30 B10/B11 are TOA brightness temperature; S30 B10 is cirrus TOA reflectance and S30 B11 is SWIR1 NBAR. L30 B09 and S30 B09/B10 are TOA reflectance, not NBAR.
- `classify_hls_band` exposes NBAR/TOA/thermal role, wavelength range, BRDF adjustment, bandpass-adjustment status, OLI-reference status, source scale and fill. The default reflectance-stack validator rejects TOA-only and thermal layers.
- This remains a metadata contract only. Actual Zarr semantic aliases, stored scales and per-scene metadata have not been verified.

## HLS scene observation adapter

- Added `scratch/synthetic_piml_lab/hls_observation.py`; the package exports `adapt_hls_scene`.
- Requires an explicit source encoding to prevent silent scale guessing/double scaling; maps L30/S30 channels by semantic role and enforces common NBAR inputs.
- Separates radiometric validity, optional QA validity and clear-observation masks. If QA is absent, it reports QA unavailable rather than treating acquisition availability as cloud QA.
- Keeps L30 apparent brightness temperature separate from optical reflectance and does not call it LST. Reflectance is not clipped; out-of-range values are surfaced diagnostically.
- Synthetic CI: 103 passed / 2 skipped; NumPy and trainable CPU workflows passed. This is software verification, not validation against the real KSC archive.
- Evidence and real-data acceptance gates: `Research/physics_registry/hls_observation_adapter.md`.


## CPGNet — Crop-identity-free, cycle-independent research core

**Status (2026-12-12):** model/synthetic software scaffold implemented; candidate process kernel is **not approved for MPC training**. No real-data execution or cross-crop validation has been performed. This is separate from RADIANT, A1/A2, WISE and PISSM.

### Data flow

1. Read-only HLS Zarr extractor (cpgnet/hls.py) converts audited L30/S30 groups to per-pixel semantic features with Fmask/ROI masks and same-day fusion. Sentinel-1 adapter (cpgnet/s1.py) accepts linear Gamma-nought VV/VH with explicit scale/offset/NoData and quality mask; input must already align to HLS grid. Array adapter (cpgnet/data.py) aligns HLS/S1 chunks and applies interval forcing once per unique date. Neither derives APAR/fAPAR; no path/ROI/weather/S1 file loader exists yet.

2. Per-observation optical/SAR feature vector + sensor-stream ID + feature/observation masks.
3. Sensor embedding and masked observation encoder.
4. Interval-aware GRU prior transition driven by elapsed days and interval forcing.
5. Prequential observation distribution is emitted from the prior state **before** current-observation assimilation; the innovation contributes to the anomaly-ranking score.
6. Current observation updates the hidden state only when its observation mask is valid.
7. State outputs: bounded normalized development proxy b in [0,1], interval rate proxy v, continuous learned descriptor phi, unresolved latent q. None is measured biomass, crop stage, or soil water.
8. Phenology descriptors and anomaly ranking are emitted separately. External cycle features are accepted only in the explicit cycle-dependent benchmark arm.

### Candidate process relation and units

The candidate kernel consumes interval-integrated APAR, dimensionless temperature response fT in [0,1], elapsed time in days, and an optional dimensionless senescence/management gate:

    delta_P = RUE * APAR * fT + residual_rate * delta_t - senescence_rate * delta_t * gate

- APAR is an interval integral, not NDVI and not a direct HLS band.
- RUE units/bounds, APAR unit, proxy unit, fixed proxy conversion and source note are mandatory PhysicsConfig fields; no production defaults are supplied.
- residual_rate and senescence_rate are process-unit/day rates. proxy_scale converts the process increment into normalized latent-proxy increment.
- The learned residual rate is added to the process increment and penalized through the normalized physics residual. This is a hybrid process prior, not a fully mechanistic biomass model.
- Missing APAR or temperature forcing disables the process increment for that interval. No NaN-to-zero physical imputation is allowed.
- The candidate kernel's RUE remains learnable within configured bounds; this does not prove identifiability. RUE, fAPAR, radiation scaling and proxy conversion can be confounded. The current kernel is synthetic-only pending calibration and review.

### Objective

    L = L_obs + lambda_phys*L_phys + lambda_dyn*L_dyn + lambda_phen*L_phen + lambda_reg*L_reg

Observation loss uses masked prequential Gaussian likelihood. Physics loss penalizes normalized unresolved-process rate only where APAR and temperature forcing are valid. Dynamics and phenology terms regularize rate/descriptor variation but do not impose monotonic growth or one fixed cycle. Default lambda_phys=0.1; physics is also structurally integrated in the transition. Loss weights require sensitivity/ablation study before any scientific conclusion.

### Defect Register — CPGNet

| ID | Status | Defect / risk | Required closure |
|---|---|---|---|
| CPG-01 | OPEN | MPC APAR/fAPAR observation operator absent; NDVI cannot be treated as APAR | Derive and validate HLS fAPAR and PAR integration with units |
| CPG-02 | OPEN | Temperature-response function not selected or validated | Source, derive and test domain-specific response |
| CPG-03 | OPEN | RUE, fAPAR, radiation and proxy scale are confounded | Identifiability analysis and independent calibration |
| CPG-04 | OPEN | q and latent phenology descriptors are not semantically identified | Synthetic recovery + independent agronomic review |
| CPG-05 | OPEN | HLS/S1 array extractors exist, but no path/ROI orchestration, Stage-1 weather loader, or S1 RTC file reader/resampler | Complete read-only archive loader and validate against actual Zarr/RTC/weather inputs |
| CPG-06 | OPEN | Predictive uncertainty not calibrated | Coverage/reliability tests on held-out synthetic mechanisms and real evidence |
| CPG-07 | OPEN | No independent crop domains | Leave-one-crop-domain-out evaluation before generalization claims |
| CPG-08 | OPEN | Independent physics-auditor review not performed | Auditor verdict before training/reporting |
| CPG-09 | OPEN | Current candidate kernel uses one global learned RUE coefficient | Evaluate a bounded hierarchical/field-conditioned efficiency prior with identifiability tests; do not claim universal RUE |

### Change log

- 2026-12-12: Added CPGNet research core, synthetic harness, four comparator modes, prequential anomaly innovations, explicit physics configuration and candidate-kernel registry. See Research/44_CPGNet_Implementation_Report.md.

## RADIANT optical emulator (PROSAIL + SRF, R0 gate)

- Dossier: `Research/physics_registry/radiant_hls_observation_v1.md`. Operator: PROSAIL (PROSPECT-5 + SAIL, `factor="SDR"`) integrated over per-sensor SRF (`scratch/radiant_aux/srf/`, pyspectral RSR mirror — primary ESA/USGS endpoints unreachable, recorded limitation); HLS L30/S30 are NBAR (D-ANGLE-1: token carries NBAR normalization geometry (tto=0, psi=0), observed VZA/VAA/SAA kept as metadata; auditor-approved with conditions).
- **Defect fixed 2026-12-11:** `prosail_reference` passed a scalar as PROSAIL's `rsoil0` (the soil reflectance *spectrum*), producing a flat grey soil and NIR reflectance > 1. Replaced by the standard brightness × dry/wet-mix parameterization (`rsoil` ∈ [0.5, 2.0], `psoil` fixed 0.5). No gate threshold was changed; the `[0,1]` oracle-target check stands.
- Emulator (`radiant/observations.py::OpticalEmulator`, `train_optical_emulator`): input standardization buffers fitted on the training split only, hidden 256 × 3 layers, AdamW lr 2e-3 with cosine decay. Diagnostic (L8, 20k test): max per-band RMSE 0.0023 and gradient correlation 1.000 — the R0 RMSE/correlation criteria are reachable with the improved emulator on unchanged thresholds.
- R0 gate status: v1 harness (hidden 96, no standardization, 100 epochs) **BLOCKED** for all five sensors (`scratch/results/radiant_r0_optical/`). v2 harness (standardization, hidden 256×3, 300 epochs) **passes the RMSE gate** (max per-band RMSE 0.0041 L8/L9, ≤0.0020 MSI, limit 0.01), **gradient correlation** (0.999+, limit 0.95) and relMAE (≤0.0091, limit 0.20) for all five sensors, but remains **BLOCKED solely on the unweighted gradient sign-agreement sub-criterion** (0.751–0.785 vs limit 0.95; reports `scratch/results/radiant_r0_optical/v2/`). That criterion counts the sign of near-zero finite-difference entries — 35% of entries have |ref| < 1e-4 (sign agreement 0.36 there) and `ant` has an identically zero PROSPECT-5 gradient, capping achievable agreement at ≈0.933. Per the owner decision of 2026-12-12, the sign-agreement sub-criterion is **magnitude-gated**: only finite-difference entries with |ref gradient| ≥ 1e-3 count (entries below the gate are excluded and reported as a fraction). Optical loss stays locked until both R0 criteria pass with the independent auditor's verdict.


- D23 implementation addendum (2026-12-12): TokenBatch.platform_id now distinguishes L8/L9/S2A/B/C; RADIANTModel routes optical tokens through a platform-keyed ModuleDict and refuses missing, mismatched, or ungated decoders. R0 uses the canonical six-band HLS set, selecting S2 B8A (nir08a) rather than broad B08. R0 checkpoints are emitted only after a passing gate and carry platform, band-order, and SRF hash metadata. Real training requires all five platform decoders.

- CPU parameter budget: default `max_parameters` is now 1,000,000 to accommodate the five independently gated 256×3 platform emulators plus the RADIANT core. A synthetic five-platform bank test verifies the model remains within this cap; no GPU is required.

- M1 soil treatment: soil_brightness is a per-pixel bounded trait [0.5, 2.0] with a prior centered at 1.0 (scale 0.35), passed to the optical operator; real low-LAI identifiability remains unvalidated.
- M2 reproducibility: run manifests hash git status, tracked diff and untracked file contents; real-data training refuses a dirty or unidentified git tree.
- M5/M6: R0 JSON and five-sensor H1 sign-summary tooling preserve eligible/excluded counts and report hashes; C5 has explicit positive and negative overlap tests.

### Defect Register — RADIANT / Stage-1 (auditor re-reviews 2026-12-12)

Audited commits: `c6d9d49` (H3/H4 raised), `7e81f32` (H3/H4 fixes, H5 raised), and subsequent hardening commits recorded in `done.md`.

| ID | Status | Defect | Fix / acceptance evidence |
|---|---|---|---|
| RAD-01 | FIXED (`7e81f32`, hardened after auditor M6) | H3 sign-summary trusted producer `passed`/`status` flags and could certify a failing R0 gate | `summarize_r0_signs.py` recomputes corr ≥ 0.95, gated sign ≥ 0.95, relMAE ≤ 0.20, RMSE ≤ 0.01, recomputes excluded fraction and requires real booleans, band count and non-negative RMSE; adversarial tests added |
| RAD-02 | FIXED (`7e81f32`) | H4 Stage-1 accepted any non-empty wind unit; km/h could be passed as m s⁻¹ | `stage1_tensor.verify_fetch_manifests` requires m s⁻¹ on every `wind_speed_10m*` column and requires `wind_speed_10m_mean`; `build_daily` range-checks u2 ∈ [0,25]; `weather_fetch` requests `wind_speed_unit=ms` for archive and previous-runs |
| RAD-08 | FIXED (hardening commit) | H5 NBAR residual was labelled as a BRDF-operator error although no HLS/c-factor enters the comparison | Label is now `emulator-vs-PROSAIL-SAIL residual on the NBAR-normalized submanifold`; c-factor analysis is a separate future study |
| RAD-09 | FIXED (hardening commit) | M7/M8/M11 NBAR script trusted checkpoint flags, had no disjointness proof and asserted unchanged thresholds as a literal | NBAR check requires a passing matching R0 report and SRF hash, proves row-disjointness from the R0 train draw, and records the source SHA of the threshold code |
| RAD-03 | OPEN | M5: no NBAR-submanifold (tto=0, ψ=0) R0 evaluation report; c-factor-vs-SAIL residual not yet labelled as operator approximation | Run the submanifold gate check on gate-passed decoders; persist report before unlocking the optical loss |
| RAD-04 | OPEN | No five-sensor R0 v3 reports / gate-passed decoder checkpoints | `scratch/radiant_aux/run_r0_v3_all.sh`; outputs `scratch/results/radiant_r0_optical/v3/` |
| RAD-05 | OPEN | Corrected 32-field Stage-1 payload not fully fetched/verified; ET0 cross-check outstanding | `scratch/radiant_aux/refresh_u2_weather.sh`; fail-closed verification + tensor rebuild |
| RAD-06 | OPEN | `RadiantSplit` draft `owner_authorized=false`; no spatial block/embargo/calibration decision | Owner locks four disjoint farm blocks with geometry-derived proposal |
| RAD-07 | OPEN | Real-training wiring and same-harness baselines not executed; independent auditor verdict was NOT READY | Implement fail-closed wiring, run baselines, request fresh `READY TO TRAIN` |

### Stage-1 weather equations and units

- FAO-56 Eq. 47 at 10 m: `u2 = u10_mean · 4.87/ln(67.8·10 − 5.42) = 0.7479 · u10_mean`, with `u10_mean` the **daily mean** in m s⁻¹ and `u2` in m s⁻¹. Dossier: `Research/physics_registry/stage1_wind_u2_v1.md`.
- Daily causal drivers (from `archive_era5`): Rs [MJ m⁻² d⁻¹], Tmin/Tmax/Tmean [°C], P [mm d⁻¹], ET0 [mm d⁻¹], u2 [m s⁻¹]; one row per day, no filling.
- Clock: daily; stage index = days since `start_date`. No forecast-vintage forcing enters RADIANT causal training.
- Unit contract is fail-closed: a missing `wind_speed_10m_mean`, a non-m s⁻¹ unit label, or u2 outside [0,25] aborts the tensor build.
