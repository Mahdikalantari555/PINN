# Synthetic PIML Lab — Implementation Status

**Status:** initial synthetic research harness and several application prototypes are implemented. The scientific acceptance criteria are not met; no model is validated on real remote-sensing data.
**Target package:** `scratch/synthetic_piml_lab/`
**Updated:** 2026-12-10

## Implemented software

- Deterministic primary synthetic generator with independent RNG streams, field/pixel/time hierarchy, weather, biomass, LAI, root-zone water, thermal-time phenology and idealized optical reflectance.
- Independent second generator (`independent_twin.py`) with distinct weather construction, depletion-based soil-water bucket, piecewise thermal-time canopy trajectory, and nonlinear reflectance mixing. It does not import the primary physical primitives. This reduces direct inverse crime but is not a validated agronomic reference model.
- Ground-truth and observation APIs are separate. This is an interface boundary, not a security guarantee; training code still deliberately accesses synthetic biomass targets for supervised experiments.
- Physical primitives include RUE/APAR growth, Beer-Lambert fAPAR and a one-layer water bucket. Primary and twin water closure, RUE radiation monotonicity/zero-radiation behavior, drought response and thermal-time phase progression have tests.
- Analytical RUE biomass baseline uses optical NDVI→fAPAR proxy, radiation, simple temperature/water limitation, VI-derived senescence and a persistent-drop harvest heuristic.
- RUE calibration selects a global multiplier and initial biomass over crop-specific synthetic RUE priors using disjoint calibration seeds, then evaluates frozen parameters on held-out seeds. It reports default-vs-calibrated errors. One-at-a-time sensitivity and pairwise profile-objective identifiability probes are available; these are finite-grid practical diagnostics, not structural proofs.
- Phenology-aware anomaly baseline is phase-gated and peer-relative; it is a heuristic, not an expert-validated detector.
- NDVI reconstruction baseline includes interpolation/persistence and a contiguous-gap benchmark stratified by gap length and interior/start/end position.
- Trainable CPU models include a matched MLP baseline and a simplified physics-regularized biomass model with a discrete RUE/APAR-minus-senescence residual. Comparison commands report in-domain and independent-generator performance; a paired multi-seed evaluator now reports mean/std across validation folds. This is a supervised synthetic PIML prototype, not a full mechanistic PINN.
- Cross-crop/cross-generator probe compares a source crop against same-crop and target-crop independent-twin validation.
- Daily FAO-56-form ET0 calculation requires explicit net radiation, temperature, wind, saturation/actual vapour pressure and pressure. A separate simplified ETa/energy closure caps latent heat by available energy and reports sensible heat and closure error. It is not a full satellite ET model or a complete surface energy balance.
- CLI commands cover smoke tests, NDVI gap benchmark, phenology anomaly, RUE baseline/calibration/sensitivity/cross-generator evaluation, trainable growth comparison and crop transfer.
- JSON manifests, common regression metrics and CPU CI workflows exist. The NumPy-only suite is separate from PyTorch CPU training tests and RADIANT tests.

## Latest verified runs

- Synthetic NumPy suite + CLI: [run 48612727871](https://github.com/Mahdikalantari555/PINN/actions/runs/48612727871) — PASS, 68 passed / 2 skipped; compile, crop-specific RUE, 8-seed sugarcane calibration, pairwise identifiability and all CLI smoke checks passed.
- Trainable NN/PIML CPU tests and smoke: [run 48610763834](https://github.com/Mahdikalantari555/PINN/actions/runs/48610763834) — PASS; 5 tests, compile, 100-epoch CPU training comparison and cross-crop smoke completed.
- RADIANT CPU checks: [run 48610451330](https://github.com/Mahdikalantari555/PINN/actions/runs/48610451330) — PASS.
- Earlier NumPy CI run [48609379155](https://github.com/Mahdikalantari555/PINN/actions/runs/48609379155) passed all tests and existing CLI smoke checks before the latest calibration-smoke addition.
- CI verifies software behavior and reproducibility only. It does not establish physical validity or real-world accuracy.

## Model diagnostics and failure interpretation

- The initial analytical RUE baseline was weak on the default seed (historical (R^2=-0.442), RMSE about (230 g,m^{-2})); do not tune against the test seed.
- A trainable NN and physics-regularized variant were compared under matched architecture and budget. On the 100-epoch CPU smoke, in-domain NN validation reached \(R^2\approx0.43\), while PIML reached \(R^2\approx0.42\); the PIML term did not improve this result. Independent-generator transfer remained very poor. Prior runs showed poor cross-generator performance; the small cross-crop smoke (5 epochs, tiny sample) is deliberately only a wiring test and is not meaningful performance evidence.
- Pairwise RUE profile smoke showed broad near-optimal ranges: the RUE multiplier from 2.0 to 3.0 and initial soil-water fraction from 0.29 to 0.34 remained within 1% of the best grid RMSE in one small seed/configuration.
- An eight-seed sugarcane calibration smoke selected initial biomass 20 and RUE multiplier 2.4, but worsened frozen validation mean RMSE from about 140.64 to 141.76 \(g\,m^{-2}\) (about 0.8%). This is effectively no improvement and reinforces that the current parameter fit is weakly identifiable / structurally misspecified; do not treat selected parameters as truth. This suggests practical parameter confounding and motivates multi-seed/profile expansion.
- The PIML residual is active but highly simplified. It uses an NDVI-derived fAPAR proxy and a weather-driven water proxy, and the same simulator family informs target construction. It may encode incorrect process dynamics; its loss weight has not been scientifically selected.
- The independent twin differs structurally, but both generators remain idealized and share broad crop/remote-sensing abstractions. Passing twin tests does not establish freedom from inverse crime in every experiment.

## Remaining critical research work

1. **RUE calibration:** inspect calibrated-vs-default validation metrics across multiple held-out seeds; assess parameter identifiability and uncertainty; calibrate against independently sourced agronomic references before real claims.
2. **Independent simulator:** broaden parameter distributions and scenario diversity; add misspecified-physics controls and verify that models fail gracefully under wrong equations.
3. **Physical tests:** add no-stress invariance, heat-optimum/threshold, nutrient response, irrigation/harvest mass balance, limiting cases, and independent reference solutions.
4. **Phenology anomaly:** validate phase detection and alert semantics; add spatial neighborhoods, management-event masking, controlled stress severity and false-alarm analysis.
5. **Trainable models:** fix poor generalization before adding capacity; compare data-only NN, physics-only, hybrid, and misspecified-physics losses; use multi-seed confidence intervals and matched tuning budgets.
6. **NDVI gaps:** add irregular cadence, realistic cloud/QA patterns, temporal holdouts and trainable reconstruction; separate interpolation from extrapolation.
7. **ET/energy:** add a complete forcing schema (humidity, wind, pressure, shortwave/longwave/net radiation), test FAO-56 reference cases, and distinguish ET0, ETc, ETa, LE and H.
8. **Transfer:** expand to crop × environment × sensor holdouts and report negative transfer.
9. **Dashboard:** defer until experiment/result schemas and CLI contracts stabilize.

## Explicit non-claims

- No real KSC/MPC observations have been used in these synthetic CI experiments.
- No validated crop-specific RUE, ET, stress or phenology parameters are available.
- No official Sentinel-2, Landsat, thermal or SAR observation operator has been implemented.
- No model has demonstrated reliable real-world crop-stress detection, ET estimation or synthetic-to-real transfer.
- The current system is a research harness/prototype, not a completed scientific PINN laboratory.


## Physics falsification control (2026-12-10)

- Added a matched negative-control arm, `pinn_misspecified`, to the CPU-trainable growth experiment. It reverses the sign of APAR-driven biomass growth while retaining the same MLP, optimizer, seed, and training budget as the data-only and correctly signed physics arms.
- Exposed the three-arm comparison through `physics-negative-control` CLI and added a CPU workflow smoke step.
- The negative-control arm is explicitly marked as deliberately misspecified and must not be interpreted as a candidate model.
- Dedicated PyTorch CPU workflow: [run 48614374981](https://github.com/Mahdikalantari555/PINN/actions/runs/48614374981) — **PASS**; tests, compile, CPU training, cross-crop, multi-seed and negative-control CLI smoke all completed. The three-epoch negative-control smoke produced near-identical RMSEs (NN 190.49, correct PIML 190.51, wrong-sign PIML 190.50 g m⁻²); this is a wiring check, not evidence that the evaluation can discriminate physical correctness. A longer preregistered seed sweep is still required.
- This is a falsification diagnostic only. It does not repair the weak RUE formulation or demonstrate real-world physical validity.


## Paired three-arm multi-seed falsification (2026-12-10)

- Extended the paired seed-sweep evaluator to run three matched arms: data-only NN, correctly signed RUE/APAR regularization, and deliberately wrong-sign APAR regularization. Each arm uses the same architecture, initialization seed, optimizer and epoch budget within a fold.
- Both in-domain and independent-generator validation now report mean/std metrics and paired RMSE deltas. The paired summaries are descriptive effect sizes and explicitly are not significance tests.
- Strengthened the PyTorch workflow from a 2-fold/3-epoch smoke to a 3-fold/10-epoch smoke; this remains a CI wiring/robustness check, not a powered scientific experiment.
- CI for commit `91dafe0c3c8cfc18f019cd1d8021fd1e5b5b0cca`: [run 48617513890](https://github.com/Mahdikalantari555/PINN/actions/runs/48617513890) — pending at documentation time.


## Paired three-arm CI result (2026-12-10)

- Strengthened CPU workflow [run 48618046363](https://github.com/Mahdikalantari555/PINN/actions/runs/48618046363) — **PASS** on commit `46046179fc76812c5d87bbe124ea055c3bae0ee8`. The targeted static physics-integrity audit reported 0 findings (0 HIGH, 0 MEDIUM, 0 waived); 8 trainable/transfer tests passed; compile, 100-epoch CPU smoke, cross-crop smoke, paired three-arm sweep and negative-control smoke all passed.
- Paired three-fold/10-epoch sweep (3 seeds; only 2 pixels/field and 50 days per fold; deliberately tiny smoke data):
  - In-domain mean RMSE: NN 148.54 ± 14.85; correct PIML 148.39 ± 14.76; wrong-sign PIML 148.48 ± 14.81 g m⁻². Mean paired ΔRMSE (PIML−NN) = −0.150; wrong−correct = +0.088.
  - Independent-twin mean RMSE: NN 123.03 ± 31.65; correct PIML 123.47 ± 31.79; wrong-sign PIML 123.44 ± 31.79 g m⁻². Mean paired ΔRMSE (PIML−NN) = +0.444; wrong−correct = −0.027.
- Interpretation: the correct physics term yields a negligible in-domain change and slightly worse independent-generator transfer. The deliberately wrong-sign control is essentially indistinguishable from the correct arm. This falsification test therefore does **not** establish that the current evaluation/model discriminates physically correct from incorrect process constraints. Negative R² and tiny validation samples further preclude predictive claims.
- These numbers are CI smoke diagnostics only, not a powered experiment or real-crop validation. The synthetic PIML remains **not ready for scientific use**; next work must address the structural formulation and identifiability before increasing model capacity.


## RUE evidence dossier (2026-12-10)

- Added `Research/physics_registry/synthetic_rue_growth.md`, based on inspected primary RUE literature, FAO BAMnut documentation, FAO AquaCrop v7.2 manual and a peer-reviewed regional AquaCrop evaluation.
- The dossier records the dimensional form, input roles, validity boundaries, and a code-to-evidence audit. It identifies key structural mismatches: latent LAI-derived fAPAR in simulator truth vs NDVI-threshold proxy in the model; hidden pixel-level RUE heterogeneity; initial biomass mismatch/confounding; unvalidated bucket-to-water-factor mapping; generic temperature response; omitted nutrient effects; and simulator-specific harvest timing.
- Decision: keep the current RUE module as a synthetic baseline only. Do not tune it further or increase NN capacity until the observation/process mismatch and identifiability issues are addressed. No real KSC training or claims are authorized by this dossier.


## Oracle-versus-proxy RUE recovery diagnostic (2026-12-10)

- Added evaluator-only latent fields (`fAPAR`, absorbed PAR, pixel RUE, growth increment, senescence and limitation factors) to both primary and independent-twin GroundTruth schemas. Model-facing ObservationDataset remains unchanged; no oracle field is exposed through `training_view()`.
- Added `rue_parameter_recovery.py`, CLI command `rue-recovery`, positive-control tests for both generators, and a NumPy CI smoke.
- NumPy workflow [run 48619277113](https://github.com/Mahdikalantari555/PINN/actions/runs/48619277113) — **PASS**; all synthetic-lab tests, compile and CLI smokes passed.
- Seed-742 smoke (3 fields × 8 pixels, 120 days, 24 pixel trajectories): oracle recovery RMSE = 2.26e-8 g DM MJ⁻¹ APAR; estimated mean RUE 2.46084235 vs true 2.46084234. This is a simulator identity/positive-control check only. The NDVI + assumed-bucket proxy estimated mean RUE 2.00920633 vs true 2.46084234 (bias −0.451636, RMSE 0.597017, R² −4.03). The current observation proxy is therefore demonstrably miscalibrated against the primary synthetic generator under this configuration.
- This negative result supports fixing/calibrating the observation-to-APAR mapping and water factor before further RUE tuning or increasing model capacity. It is not a real-crop RUE estimate and must not be generalized beyond this smoke configuration. Full details are in `Research/physics_registry/synthetic_rue_growth.md`.


## Final PyTorch verification after GroundTruth schema extension (2026-12-10)

- Trainable CPU workflow [run 48619277147](https://github.com/Mahdikalantari555/PINN/actions/runs/48619277147) — **PASS** on commit `94f2c91d3841befdba8555810c8cd0d566840487`. Static physics-integrity audit: 0 findings (0 HIGH, 0 MEDIUM, 0 waived); targeted trainable/transfer tests passed; compile, CPU training, cross-crop transfer, paired three-arm sweep and negative-control smoke all passed.
- The new evaluator-only GroundTruth fields are schema-compatible across the primary simulator and independent twin. `training_view()` remains truth-free; oracle fields are not consumed by trainable model features.
- Passing CI confirms software/schema behavior only. The independent physics-auditor verdict, full evidence dossier review, and powered scientific validation remain open.


## Independent-twin RUE proxy stress test (2026-12-10)

- Extended `rue-recovery` with `--generator primary|twin` and added an independent-twin CLI smoke to NumPy CI.
- Workflow [run 48619656181](https://github.com/Mahdikalantari555/PINN/actions/runs/48619656181) — **PASS**; all NumPy tests, compile and CLI smokes passed, including primary and twin recovery.
- On the 12-pixel sugarcane twin smoke (seed 743, 90 days), oracle recovery RMSE = 9.90e-8; the same NDVI/bucket proxy estimated mean RUE 2.24005 vs true 2.15000 (bias +0.09005, RMSE 0.44879; R² undefined because true RUE is constant). The primary smoke had negative bias (−0.45164) and RMSE 0.59702. Bias direction changes across the two idealized observation/process operators, so a single global NDVI-to-fAPAR correction would not be defensible.
- This reinforces the need for sensor/operator-aware calibration or an independently justified observation model. It does not imply the twin is agronomically realistic or that either proxy has field validity.


## NDVI-to-fAPAR calibration probe (2026-12-10)

- Added a NumPy-only weighted isotonic NDVI→fAPAR calibration diagnostic (`fapar_calibration.py`), with train-seed-only fit, primary holdout and independent-twin holdout; exposed as `fapar-calibrate`.
- NumPy CI [run 48619987850](https://github.com/Mahdikalantari555/PINN/actions/runs/48619987850) — **PASS**, including all tests, compile and new CLI smoke.
- Seed-821/822/823 smoke (16 bins, 1,080 pixel-days per split): fixed linear mapping RMSE 0.2401 vs isotonic 0.3346 on primary; fixed linear 0.2618 vs isotonic 0.2950 on twin. The fitted isotonic map is worse on both holdouts and is not adopted. It remains a diagnostic only.
- This negative result suggests the current observation operator does not admit a robust global monotone NDVI→fAPAR mapping under the tested soil/background variation. Further calibration should be evaluated with multi-seed confidence intervals and sensor/soil stratification; do not treat this fit as a production correction.


## Multi-seed fAPAR calibration follow-up (2026-12-10)

- Added `evaluate_fapar_calibration_seed_sweep` and CLI `fapar-calibrate-sweep`, comparing fixed linear and weighted-isotonic NDVI→fAPAR mappings across paired train/primary-validation/twin-validation seeds.
- NumPy CI [run 48620388106](https://github.com/Mahdikalantari555/PINN/actions/runs/48620388106) — **PASS**, including tests, compile and 3-fold sweep.
- Three-fold smoke (100 pixel-days per holdout per fold, 8 bins): primary RMSE fixed 0.3486 ± 0.0063 vs isotonic 0.2112 ± 0.0138; twin RMSE fixed 0.3062 ± 0.0206 vs isotonic 0.2626 ± 0.0245. Isotonic reduced RMSE in all 3 folds on both holdout families (mean paired ΔRMSE −0.1374 primary, −0.0436 twin).
- This supersedes the earlier single-seed negative result: the isotonic method appears promising in the current synthetic setup. However, the folds are tiny, and the calibrator is supervised by latent fAPAR unavailable in real data. Increase seeds/sample size and test crop/sensor/soil strata before selecting it; no field-ready claim.


## Eight-fold fAPAR calibration transfer result (2026-12-10)

- Expanded the paired calibration experiment to 8 disjoint seed triplets, 1,080 pixel-days per holdout per fold, 16 bins. NumPy CI [run 48620739192](https://github.com/Mahdikalantari555/PINN/actions/runs/48620739192) — **PASS**.
- Primary holdout: fixed linear RMSE 0.3034 ± 0.0196; isotonic 0.2348 ± 0.0479; mean paired ΔRMSE −0.0686; isotonic worse in 1/8 folds.
- Independent twin: fixed linear RMSE 0.2724 ± 0.0178; isotonic 0.3220 ± 0.0480; mean paired ΔRMSE +0.0496; isotonic worse in 8/8 folds.
- Decision: the calibrator improves in-domain fit but consistently fails cross-generator transfer at this larger protocol. Do not select a global mapping. This is a strong synthetic observation-operator dependence signal, not real sensor evidence. See the RUE dossier for full metrics and the superseded 3-fold result.


## SAVI-based fAPAR proxy comparison (2026-12-10)

- Added SAVI (Huete 1988, L=0.5) as a second model-facing index in the synthetic-supervised fAPAR calibration experiment. It is not labelled as fAPAR; a separate monotone map is fitted against latent fAPAR in the synthetic training split.
- NumPy CI [run 48621321942](https://github.com/Mahdikalantari555/PINN/actions/runs/48621321942) — **PASS**, including tests, compile and 8-fold NDVI/SAVI calibration sweep.
- Primary holdout (8 folds): fixed NDVI RMSE 0.3034 ± 0.0196; isotonic NDVI 0.2348 ± 0.0479; isotonic SAVI 0.2256 ± 0.0491. SAVI gives a small in-domain gain.
- Independent twin (8 folds): fixed NDVI 0.2724 ± 0.0178; isotonic NDVI 0.3220 ± 0.0480; isotonic SAVI 0.3364 ± 0.0422. Both calibrated mappings are worse in all 8 twin folds; SAVI does not resolve operator transfer.
- Decision: no global NDVI/SAVI→fAPAR mapping. SAVI is retained as a candidate feature for sensor-/soil-specific evaluation only. The fAPAR labels used for calibration are synthetic latent truth and unavailable operationally. Details and sources: `Research/physics_registry/fapar_observation.md`.


## Verification after SAVI calibration extension (2026-12-10)

- NumPy CI [48621321942](https://github.com/Mahdikalantari555/PINN/actions/runs/48621321942): **75 passed, 2 skipped**; compile and all CLI smoke commands passed, including the 8-fold NDVI/SAVI sweep.
- PyTorch CPU CI [48621321871](https://github.com/Mahdikalantari555/PINN/actions/runs/48621321871): **PASS**; static physics-integrity audit, trainable/transfer tests, CPU training, cross-crop and three-arm negative-control checks passed.
- These runs verify software only. They do not validate the simulator against agronomic field measurements, and no model is cleared for real KSC execution.

## MSAVI2 fAPAR-proxy transfer probe (2026-12-10)

- Added Qi et al. (1994) inductive MSAVI2 as a red–NIR feature and synthetic-supervised isotonic fAPAR-proxy arm. The implementation checks reflectance fractions and the MSAVI2 radicand; evaluator reports latent-fAPAR quartiles without exposing them to model inputs.
- Added tests for the published formula, invalid reflectance rejection, quartile reporting, and multi-seed paired effects. CI [run 48622990955](https://github.com/Mahdikalantari555/PINN/actions/runs/48622990955) — **PASS**; targeted static physics-integrity audit, all NumPy tests, compile, and all CLI smokes passed.
- Eight disjoint folds (1,080 pixel-days per holdout/fold, 16 bins): primary RMSE fixed NDVI 0.3034 ± 0.0196; isotonic NDVI 0.2348 ± 0.0479; isotonic SAVI 0.2256 ± 0.0491; isotonic MSAVI2 0.2228 ± 0.0503. MSAVI2 is the best in-domain mean, but the difference from SAVI is small and not statistically tested.
- Independent twin: fixed NDVI 0.2724 ± 0.0178; isotonic NDVI 0.3220 ± 0.0480; SAVI 0.3364 ± 0.0422; MSAVI2 0.3316 ± 0.0411. All calibrated mappings are worse than fixed NDVI in 8/8 folds; MSAVI2 does not resolve transfer.
- **Decision:** no global NDVI/SAVI/MSAVI2→fAPAR mapping. Keep MSAVI2 as a candidate feature only. Clouds are still not QA-masked, and no soil-endmember strata are available; this is synthetic diagnostic evidence, not field validation or clearance for real-data training.

## Soil-specific temporal FVC unmixing diagnostic (2026-12-10)

- Added `soil_unmixing.py`: per-pixel temporal soil/green endmember extraction and constrained two-endmember least-squares projection for **FVC only**.
- Added tests for primary and independent-twin synthetic mixture recovery, invalid inputs, unidentifiable endmembers, and an evaluator-only oracle-clear cloud-mask upper bound.
- Evidence dossier: `Research/physics_registry/soil_specific_fvc_unmixing.md`. The design follows soil-specific endmember work for Landsat/Sentinel-2 time series but is substantially simpler than the cited MESMA/SVR methods.
- Critical limitation: current observation schema has acquisition availability but no model-facing cloud QA. The oracle cloud mask is used only to quantify an upper bound in a test; it is not an operational input.
- Critical limitation: endmembers are fitted from the full per-pixel time series, so the method is retrospective/transductive. It cannot be called a causal or prospective estimator.
- FVC is not fAPAR/LAI/biomass. No conversion to APAR is implemented.
- CI result and any failure interpretation will be recorded after the new tests complete.

### Soil-specific temporal FVC unmixing — CI verification (2026-12-10)

- Synthetic PIML CPU workflow [48625105775](https://github.com/Mahdikalantari555/PINN/actions/runs/48625105775) — **PASS** after preserving the independent-twin negative-transfer result as an expected diagnostic. All package tests, compile and existing NumPy CLI smokes passed.
- Primary-generator FVC diagnostic is below the 0.12 test threshold. The independent twin remains in the 0.18–0.26 regression band; the first observed value was RMSE 0.2220709. This is a known failure of transfer, not an accepted model result.
- The cloud-clear comparison uses evaluator-only cloud truth as an oracle upper bound; current model-facing observations still lack QA. No operational cloud QA has been implemented.
- The module remains retrospective and per-pixel endmember estimates use the full time series. No causal/forecasting claim is permitted.
- Independent physics-auditor review has not been completed; no training or real-data use is authorized.

## Observation QA interface and HLS Fmask decoder (2026-12-10)

- Synthetic `ObservationDataset` now carries a model-facing imperfect cloud flag, separate from acquisition availability and evaluator-only cloud truth. False-negative/false-positive rates are configurable and QA uses an independent RNG stream.
- Tests verify commission/omission rates, process/sensor RNG isolation, and that QA-filtered FVC error improves over acquisition-only masking; evaluator cloud truth remains an oracle-only upper bound.
- Both synthetic CI workflows passed on commit `c7af82152319071f96b66dd7b860a9ec64dbf60d`: NumPy suite and all CLI smokes passed; PyTorch CPU tests, compile, training, cross-crop and falsification smokes passed.
- Added `hls_qa.py`, a strict HLS v2.0 Fmask decoder for the documented 8-bit contract; unit tests use constructed QA values only. It validates float32 integral values before uint8 conversion and excludes the current Zarr nodata sentinel 255.
- Synthetic Lab CPU workflow [48625666423](https://github.com/Mahdikalantari555/PINN/actions/runs/48625666423) — **PASS**, 90 passed / 2 skipped; compile and all existing CLI smokes passed. Static audit: 0 HIGH, 1 MEDIUM (fAPAR evaluator), 0 waived.
- HLS decoder default policy: cloud, adjacency, shadow, snow and high aerosol are masked; water remains a separate flag and is retained by default. Actual Stage-0 Zarr QA arrays and metadata have not been inspected by this code path; no real-data claim or KSC readiness is implied.
### Final verification after HLS QA integration (2026-12-10)

- Latest Synthetic Lab NumPy workflow [48625786988](https://github.com/Mahdikalantari555/PINN/actions/runs/48625786988) — **PASS**, 90 passed / 2 skipped; static audit 0 HIGH, 1 MEDIUM, 0 waived; compile and all CLI smokes passed.
- Latest trainable CPU workflow [48625787081](https://github.com/Mahdikalantari555/PINN/actions/runs/48625787081) — **PASS**; static physics audit, trainable tests, compile, CPU training, cross-crop transfer, paired three-arm falsification and wrong-sign control all passed.
- These workflows establish software integrity only. They do not validate actual HLS QA arrays, FVC accuracy, physical validity, or synthetic-to-real transfer.

## HLS L30/S30 band contract (2026-12-10)

- Added `hls_contract.py` and `Research/physics_registry/hls_band_contract.md`, based on the official NASA/USGS HLS v2.0 User Guide Tables 2, 3, 6 and 7.
- Encodes semantic band roles and product-specific code collisions; distinguishes NBAR surface reflectance, TOA reflectance and L30 TOA brightness temperature.
- Records source scale/fill, BRDF-adjustment and bandpass-adjustment exceptions. Default reflectance validation requires NBAR and rejects thermal BT; TOA-only bands require explicit opt-in.
- CI on commit `996eb8e7f6de1006797d75c7d2c9ba847ad33a45`: NumPy suite **94 passed / 2 skipped**, compile and all CLI smokes passed; static audit 0 HIGH, 1 MEDIUM, 0 waived. PyTorch trainable CPU workflow **PASS** on the same code state.
- No actual Zarr array names, dtype, scale/offset, fill values or per-scene metadata have been checked. Do not infer mappings for `nir08`, `lwir11`, `swir16`, or `swir22` from their aliases alone.

## HLS scene adapter (2026-12-10)

- Added `hls_observation.py` and `Research/physics_registry/hls_observation_adapter.md`; public package entrypoint is `adapt_hls_scene`.
- Requires explicit `input_encoding` (`raw_int16` or `scaled`); validates dtypes and identical array shapes, resolves semantic common NBAR channels, masks fill/non-finite values, and combines radiometric validity with optional HLS Fmask.
- L30 B10/B11 remain a separate TOA apparent brightness-temperature branch; never mixed into reflectance or labelled LST.
- Reflectance is not clipped to [0,1]; diagnostic reports out-of-range fraction.
- NumPy workflow [48627841753](https://github.com/Mahdikalantari555/PINN/actions/runs/48627841753): **PASS**, 103 passed / 2 skipped; compile and CLI smokes passed. Static audit 0 HIGH, 1 MEDIUM (existing fAPAR evaluator warning), 0 waived.
- PyTorch workflow [48627841730](https://github.com/Mahdikalantari555/PINN/actions/runs/48627841730): **PASS**; CPU training, cross-crop transfer, paired three-arm and misspecified-physics falsification passed.
- Real archive validation remains open: actual KSC Zarr aliases, scene metadata, stored dtype/scales/fill and Fmask values are not inspected.

## HLS/FVC interface compatibility fix (2026-12-10)

- `soil_unmixing.py` now accepts NaN fill values outside the supplied valid mask and negative valid surface reflectance; valid samples must remain finite. No clipping to [0,1] is performed before endmember fitting.
- Regression test added for masked fill and negative reflectance.
- NumPy CI [48628216337](https://github.com/Mahdikalantari555/PINN/actions/runs/48628216337): **PASS**, 104 passed / 2 skipped; compile and CLI smokes passed; static audit 0 HIGH, 1 MEDIUM, 0 waived.

- Added an end-to-end synthetic adapter → semantic blue/red/NIR selection → FVC test. Cloud and QA-nodata samples are excluded through the clear mask; no NaN fill leakage occurs.
- Latest NumPy workflow [48628496923](https://github.com/Mahdikalantari555/PINN/actions/runs/48628496923): **PASS**, 105 passed / 2 skipped; compile and CLI smokes passed; static audit 0 HIGH, 1 MEDIUM (existing fAPAR evaluator warning), 0 waived.
