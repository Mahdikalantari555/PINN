# PINN Architecture and Design Decisions

This file records cross-cutting architecture decisions and verified design boundaries. RADIANT and the Synthetic PIML Lab are separate experimental tracks; passing one track's tests does not validate the other.

## Existing RADIANT decisions

- D23: Owner authorization for RADIANT real-data work is recorded in `Research/41_RADIANT_Training_Authorization_2026-12-10.md` (split = group+year disjoint, not pixel-only; fail-closed CLI only). The `radiant train` CLI (`cli.py`) is a gate checker: it verifies manifest hashes, the authorization record, the locked `RadiantSplit`, official SRF presence, the exact `u2` unit contract and SAR-disabled status, then writes a BLOCKED report (exit 2) with no training, checkpoint or metric. The per-pixel `TokenBatch` builder is implemented (`scratch/experimental_wcfm/radiant/tokens.py`, including the D-ANGLE-1 NBAR geometry convention: token carries NBAR normalization geometry (tto=0, psi=0) with observed angles preserved in metadata). Real training wiring still requires: the R0 gate pass (now including the owner-approved magnitude-gated sign-agreement criterion), per-platform sensor/SRF routing (MTL platform IDs, five-platform decoder bank, strict gate checks, and six-band shared-SRF selection are now implemented; S30 canonical NIR uses B8A/nir08a), the corrected `u2` fetch contract (daily 10 m mean in m/s plus FAO-56 conversion implemented; 32-field re-fetch pending), and a non-authorized `RadiantSplit` draft plus leakage-safe calendar/persistence baselines (real calibration, spatial lock, and matched results pending), and an independent physics-auditor `READY TO TRAIN` verdict. No physics equation, parameter or loss was changed by this CLI.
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
