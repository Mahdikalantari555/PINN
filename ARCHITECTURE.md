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
| RAD-03 | CLOSED 2026-12-12 (report) | M5: no NBAR-submanifold (tto=0, ψ=0) R0 evaluation report; c-factor-vs-SAIL residual not yet labelled as operator approximation | `NBAR_SUBMANIFOLD_PASS` on the five v3 decoders (100,000 fresh draws, seed 4242, row-disjoint from the R0 train draw): max band RMSE 0.0049–0.0062, correlation 0.9993, relMAE ≤ 0.0094, **sign agreement 0.951–0.958 against the 0.95 limit** (0.972 on the full domain): a pass with little margin. Residual labelled as emulator error; the c-factor-vs-SAIL analysis remains a separate future study. Evidence: `Research/physics_registry/radiant_evidence_hashes_2026-12-12.json` |
| RAD-04 | CLOSED 2026-12-12 | No five-sensor R0 v3 reports / gate-passed decoder checkpoints | v3 at unchanged thresholds, n_test 100,000: max band RMSE 0.0041–0.0047 (≤ 0.01), correlation 0.9992 (≥ 0.95), relMAE 0.0088–0.0093 (≤ 0.20), magnitude-gated sign 0.971–0.972 (≥ 0.95; 41 % of entries eligible). Caveats: the five runs share one LHS design and differ only by SRF (two sensor families of evidence, not five independent confirmations; `decoder_family_compare.py`), and the reports record two git SHAs (`201658f`, `5fcf5b0`) because a parallel session committed an unrelated file mid-run; the R0 code path is identical at both |
| RAD-05 | CLOSED 2026-12-12 | Corrected 32-field Stage-1 payload not fully fetched/verified; ET0 cross-check outstanding | New archive `weather_stage1_u2_ms_v1` (old archive untouched, 270/270 files identical): `stage1_weather_verification.json` PASS (wind columns daily means in m s⁻¹, u2 = 0.7479·u10 within 5.3e-4, 2192-day grid); `et0_crosscheck.json` PASS on 32/32 fields under the rule fixed before the run (bias +0.009, r 0.998, RMSE/mean 0.046); Stage-1 tensor rebuilt |
| RAD-06 | OPEN (owner decision) | `RadiantSplit` draft `owner_authorized=false`; no spatial block/embargo/calibration decision | Polygon-measured proposals exist (`radiant_split_proposal_v2.md`): 250 m is unattainable for contiguous blocks (24 of 371 pairs violate, minimum 8.92 m); `owner_authorized=false`, `locked=false`. Needs the owner's explicit lock |
| RAD-07 | PARTIAL 2026-12-12 | Real-training wiring and same-harness baselines not executed; independent auditor verdict was NOT READY | Fail-closed wiring implemented and tested (`radiant/real_data.py`, `run_real_training.py`: locked split, geometry hash, weather and ET0 reports, frozen R0 bank, auditor verdict, clean tree; dry run on the real train partition only). Matched-baseline harness implemented (`radiant/matched_eval.py`, `run_matched_baselines.py`), **not run**: it refuses an unlocked split. No real training has run. Independent review of 2026-12-12 on `1101853`: **NOT READY**; RA-H1 and RA-H2 stop the training step (RAD-20, RAD-21), RA-M1 is open (RAD-22). Report: `Research/physics_registry/radiant_auditor_review_2026-12-12.md` |
| RAD-10 | FIXED 2026-12-12 | Since `c401061` (platform-keyed routing) the model decoded visible tokens only, so the `masked_observation` term compared a contamination-mixed **zero** with the observation it is registered to reconstruct; no gradient reached traits or states through the decoder | `_decode_optical` decodes every token that has a target (visible, or hidden with `reflectance_mask` true). Regression tests fail on the pre-fix code: hidden tokens get the decoder output, the masked loss produces a trait-head gradient |
| RAD-11 | FIXED 2026-12-12 | The encoder zeroed reflectance with `reflectance_mask`, not `token_mask`, so a hidden token's true reflectance reached the contamination head for that token | Reflectance values and band flags are restricted to visible tokens. Test: replacing every hidden reflectance leaves states, optical prediction, contamination and event probabilities bit-identical |
| RAD-12 | FIXED 2026-12-12 | `train_radiant` optimised `model.parameters()`, which included the gate-passed PROSAIL decoders: fitting them on real reflectance would silently retire the R0 verdict | `load_optical_decoder_bank` freezes the bank; a real run refuses trainable decoders and hashes the decoder tensors before and after training (`optical_decoder_unchanged`) |
| RAD-13 | FIXED 2026-12-12 | `tokens.load_scene` rejected a whole scene for a few clear-flagged out-of-range SWIR pixels (7 of 632 archived scenes, 132 pixels, 17 inside a farm) | Out-of-range values invalidate their own pixel only; a wrong scale factor is caught from the per-band median. All 632 scenes load |
| RAD-14 | LIMITATION (not fixable in code) | On this archive 99.6 % of train-partition pixel×scene tokens are clear-valid; Fmask-flagged pixels are invalid tokens and never enter the contamination loss, so the contamination head trains one-class | To be stated with any real result: contamination probabilities are not a validated cloud detector on this data |
| RAD-15 | LIMITATION | Coupled process fit is formally full-rank (6/6) but SLA stops on its upper bound in 6/6 runs and k_ext in 4/6, with fAPAR RMSE 0.64–1.03 × the observed standard deviation | Trait values from RADIANT are not recovered parameters; record `radiant_identifiability.json` with any trait interpretation |
| RAD-16 | FIXED for future runs | R0 reports carried `rmse_gate.gradient_gate_passed=false` and `rmse_gate.radiant_gate_passed=false` from before the gradient gate ran, inside reports whose status is PASSED | The producer now writes the authorized values into the nested block. The v3 reports on disk predate this; their authoritative flags are top-level `radiant_gate_passed` and `gradient_gate.passed`, and the sign summary recomputes every criterion from the numbers |
| RAD-17 | FIXED 2026-12-12 (`ccd6a21`) | Six tests read the sensor SRF files unconditionally. The files are owner-local and gitignored (only `srf_manifest.json` with their hashes is committed), so the tests passed on the machine holding them and failed in a clean checkout: the GitHub check would have been red | Selection logic runs on a synthetic asset in every checkout (narrow B8A against broad B08 rows, missing and duplicate bands). The real assets are compared with the committed manifest where they exist and reported as skipped where they do not |
| RAD-18 | FIXED 2026-12-12 (`877392d`) | `train_radiant` wrote `last.pt` before `best.pt`; a stop between the two writes left a resume checkpoint whose best value belonged to a newer epoch than the best weights on disk, and the resumed run finished on older weights under the newer value | `best.pt` is written first. Regression test interrupts a run before the best write of the last improving epoch and requires the resumed run to end on the uninterrupted run's weights; it fails on the previous order |
| RAD-19 | FIXED 2026-12-12 (`8403c11`) | `run_matched_baselines.py` scored any `best.pt`: a model fitted under another split, or on the synthetic twin, could be scored on the locked test partition. `weather_verification_problems` crashed on a report that is not a JSON object | The run manifest beside the checkpoint must record `run_kind` "real" and the SHA-256 of the same proposal file, checked before the test claim is written. A malformed report is reported as a failed check |
| RAD-20 | OPEN (auditor RA-H1, blocking) | The objective is NaN on every real chunk. `build_token_batch` stores NaN reflectance for invalid tokens (3,363 of 830,445 in the train partition) and `_masked_mean` in `radiant/losses.py` multiplies that NaN by a zero weight | `train_radiant` raises `FloatingPointError` at the first step. Not fixed; the owner chose to record the auditor's findings without fixing them in this change. Required: mask before differencing, a test that runs `radiant_objective` and `_batch_loss` on a `build_token_batch` batch with invalid tokens, and a loss-only smoke |
| RAD-21 | OPEN (auditor RA-H2, blocking) | Band masking (`masked_training_view`, mode `bands`) can hide every band of a token while `token_mask` stays true; `validate_token_batch` then refuses the context | 5 of the 17 epoch-1 seeds raise on a real-sized chunk; the test twin (2 × 14 × 8, no invalid token) is never rejected. Not fixed. Required: a token keeps at least one valid band, with a regression test over modes and seeds at real size |
| RAD-22 | OPEN (auditor RA-M1, blocking) | The run manifest records no learning rate, patience, epoch limit, command line, input paths or peak memory, which `Research/41_…` condition 7 requires | Not fixed. Further auditor findings (MEDIUM RA-M2…RA-M6, LOW RA-L1…RA-L14) are listed in the report and in `todo.md` |

### Stage-1 weather equations and units

- FAO-56 Eq. 47 at 10 m: `u2 = u10_mean · 4.87/ln(67.8·10 − 5.42) = 0.7479 · u10_mean`, with `u10_mean` the **daily mean** in m s⁻¹ and `u2` in m s⁻¹. Dossier: `Research/physics_registry/stage1_wind_u2_v1.md`.
- Daily causal drivers (from `archive_era5`): Rs [MJ m⁻² d⁻¹], Tmin/Tmax/Tmean [°C], P [mm d⁻¹], ET0 [mm d⁻¹], u2 [m s⁻¹]; one row per day, no filling.
- Clock: daily; stage index = days since `start_date`. No forecast-vintage forcing enters RADIANT causal training.
- Unit contract is fail-closed: a missing `wind_speed_10m_mean`, a non-m s⁻¹ unit label, or u2 outside [0,25] aborts the tensor build.
