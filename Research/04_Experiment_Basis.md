# Basis for the New Experiments — Physics-Guided Growth Anomaly Detection

**Date:** 2026-12-05 · **Status:** design only. Nothing described here is implemented or run.
Every threshold marked **proposed** must be fixed by the owner before any run.
**Claim ceiling:** L2 for every readout (synthetic perturbations on the real archive; no stress
ground truth). No output of these experiments may be called stress.

**Data contract correction (2026-12-06, owner decision).** The only data source of this repository is `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`. This document was written on 2026-12-05 for the 490-field Landsat archive, its METRIC products and a district weather series; none of them is part of the data any more. **Consequence:** X0 (§4.1), X2 (§4.3) and the weather test of X3 (§4.4) cannot be run at all; X1 (§4.2) would need the 490-field harness of `thesis_implementation`, which is outside this repository. The document is kept as the design record and as external evidence; it defines no experiment on the zarr. Data lists and rules are corrected in place.

---

## 1. The question

Does process knowledge improve the detection of growth anomalies beyond what a simple
cycle-phase template already gives, and if so, in which form?

Three sub-questions, each with one experiment:

- **Q1 — structure.** Is the hybrid arm's gain over the pure GRU due to the process model, or
  to any cycle-phase baseline? (X1; outside the zarr)
- **Q2 — loss.** Does a soft constraint change detection when there is no structural baseline,
  and does it depend on whether the constraint is always active? (X1, then X2; both outside the zarr)
- **Q3 — evapotranspiration.** Does an ET-consistency residual carry information that
  vegetation indices and phase do not, and is the ET archive clean enough to use it? (X0; not evaluable on the zarr)

## 2. What is already established

| # | Fact | Value | Source | Consequence for the design |
|---|---|---|---|---|
| B1 | Hybrid vs pure causal GRU | mean AUPRC 0.0927 vs 0.0794 (Δ +0.0133; 95 % t-interval over 3 seeds [+0.0038, +0.0228]) | `summary.json`, run `8e99f51c` | The starting point, not the conclusion |
| B2 | Hybrid vs best simple template | 0.0927 vs 0.0914 (`E1_gdd_phase`), Δ +0.0013, about one seed std | same | Q1 is open |
| B3 | Early-warning family | gradual-stall event detection 0.116 (hybrid), 0.026 (GRU), 0.565 (`E1_gdd_phase`); 216 events | same | Event detection, not AUPRC, is the readout that matters |
| B4 | Chance level | positive rates 0.038 / 0.045 / 0.031 / 0.187 by family, mean 0.0751; 34,383 observations | same | AUPRC must be reported as lift |
| B5 | Soft growth loss with a structural baseline | hybrid − no-loss ablation ≤ 4.4 × 10⁻⁵ | same | Hinge-type terms are inactive |
| B6 | Size of the loss terms | 0.10–0.19 % of total loss (hybrid); would be 0.07–0.09 % on the pure GRU | same | E6 (§4.2) is predicted to be a null |
| B7 | Stress pathway of the process model | VPD sensitivity at its lower bound (0.0100; factor 0.973 at 4 kPa); senescence onset at its upper bound | `summary.json`; `physics.py` lines 292–293 | The prior behaves as a cycle-age template |
| B8 | Clean error does not rank detectors | lowest clean RMSE (`E3_physical_rue`, 0.1797) has lift +0.005; `E1_gdd_phase` has RMSE 0.2038 and lift +0.016 | `summary.json` | Never select arms on reconstruction error |
| B9 | Phenological delay | every causal arm at or below chance (AUROC 0.43–0.48) | `summary.json` | This family cannot rank methods at present |
| B10 | Detection floor in the severity protocol | MDM80 above S6 for every deep arm; best 0.456; decision-relevant drop 0.165 | findings 25, 18; `scripts/build_mde_curve.py` | Readouts must be able to move at the floor |
| B11 | Lightweight detectors | AUC-PR 0.147 (LOF), 0.141 (robust z), 0.125 (magnitude), 0.119 (Isolation Forest), spatial-block holdout, 3 seeds | `.scratch/robust-zscore-growth-ad/outputs/REPORT.md` | Simple detectors stay in every comparison |
| B12 | Published soft-constraint result | AgriPINN: −9.0 % / −2.2 % RMSE vs strongest baseline, single seed; always-active residual | `02_Paper_Notes_AgriPINN.md` | Supervised regression only; shows an always-active residual is a different case |
| B14 | ET family kept out of every arm of the external study | `thermal_and_eta_inputs: excluded_by_design_anti_circularity` | `summary.json` | Not applicable on the zarr: no ET-family variable exists in the data |
| B15 | Cycle boundaries carry known error | the 159-row HLS cycle table is unvalidated; the spatial check contradicts two of its boundaries (fields 191 and 192) | `../cycles/README.md`; `../cycles/spatial_check_191_192.md` | Stage-conditioned quantities need a sensitivity run |

*Table 1. Evidence the experiments rest on. B1–B12 are historical results of the external 490-field study in `thesis_implementation`, kept as external evidence; they are not derived from the zarr. Paths are relative to `/home/mahdi/RS/Thesis/`; `summary.json` is that study's result file, `thesis_implementation/data/studies/physics_hybrid_growth/real_v1/summary.json`, not data of this repo.*

## 3. Design rules that follow

1. **Report the positive rate with every AUPRC**, and use lift (AUPRC minus positive rate).
2. **Event-level detection at a fixed false-alarm rate is the primary readout**: share of
   events alarmed before they end, at the threshold calibrated to a 5 % alarm rate on the
   calibration year, with the delay.
3. **Add a severity ladder** so that the minimum detectable magnitude can be estimated. The
   existing harness injects one magnitude per family.
4. **Field-level bootstrap** for every paired difference; seeds are paired across arms and
   are not the unit of inference.
5. **Separate history-free from history-conditioned predictors.** A template that never looks
   at the previous observation cannot absorb a slow decline; a GRU that does can.
6. **Matched capacity, splits and scenarios** across arms; scenarios fixed with seed 42.
7. **No ET-family variable exists in the data.** `LST`, `ETa` and `CWSI` are not in the zarr
   (corrected 2026-12-06).
8. **No selection on labels that do not exist.** Loss weights follow a pre-registered grid and
   a rule fixed before the run (§8).

## 4. Experiments

### 4.1 X0 — the ET-consistency residual without any training

**Purpose.** Find out whether `ETrF − Kc(stage) · (ET0/ETr)` carries information that
vegetation indices and cycle phase do not, and whether the ET archive is clean enough. No model
is trained.

**Status (2026-12-06): not runnable.** It needs METRIC ET products, the 490-field archive and a
district weather series; none of them is part of the data. Kept as the record of the design.

**Data it was designed for (none of it is part of the data since 2026-12-06).**

- `Data/Metric/products/{ETrF,ETaDaily,CWSI_ET}/<product>_L{8,9}_L2SP_<path><row>_<date>_AOI.tif`
  (538 scenes each; 490-field archive; Landsat dates only).
- `Data/RoI/Farms.geojson` (490 polygons) for field medians and 10th/90th percentiles.
- `Data/Processed/weather/weather_shared.parquet` (`et0_sum`), one value per date.
- `thesis_implementation/growth_anomaly/working/cycles_490_v3.parquet`
  (`t_start`, `t_end`, `length_days`, `kind`, `ratoon_no`).
- Split as in the hybrid study: training dates to 2020-12-31, calibration 2021, evaluation
  2022-01-01 → 2023-12-31; spatial holdout fields and dates from 2024-01-01 excluded.

**Steps.**

1. **Quality gate (regenerated).** Per scene: finite share over field pixels; implied reference
   `ETr = ETaDaily / ETrF` (median over pixels); ratio `ETr / ET0`. Flag a scene when the finite
   share is below 0.30, when plausibility bounds are violated on more than 1 % of pixels
   (`ETrF ≤ 3`, `CWSI_ET ≥ −1`, as widened on 2026-11-28 to keep genuine advection scenes), or
   when its ratio departs from the training-period median by more than **20 % (proposed)**.
   Exclude the degenerate scene 2016-10-01. Estimate the Landsat-9 versus Landsat-8 offset of
   `ETaDaily` and report it.
2. **Reference conversion.** FAO-56 crop coefficients multiply grass reference `ET0`; METRIC's
   `ETrF` is relative to an alfalfa-based `ETr`. Estimate `c = ETr / ET0` as the median over
   unflagged training scenes and report it by month.
3. **Crop-coefficient curve.** FAO-56 Table 12 for sugarcane: 0.40 initial, 1.25 mid-season,
   0.75 end of season. Stage lengths from Table 11, ratoon 25/70/135/50 days (low latitudes) or
   30/50/180/60 (tropics) and plant cane 35/60/190/120 or 50/70/220/140, stretched linearly to
   each cycle's observed length. `Kc_ref = c × Kc_FAO`. Variant V2 for comparison: the
   unstressed envelope, the 90th percentile of `ETrF` per phase bin in training cycles.
4. **Residual.** Per field and date: `r = ETrF − Kc_ref` and `q = min(1, ETrF / Kc_ref)`.
5. **Readouts (descriptive).** Distribution of `r` by phase, ratoon class and variety;
   persistence (Spearman correlation of `r` between consecutive acquisitions inside a cycle);
   variance of `r` explained by phase bin, month, NDVI and NDMI (fitted on training fields
   only); overlap of its extreme tail with vegetation-index anomalies. The 2026-11-28 screen
   found top-1 % overlap of 0.04–0.06 between ET-family and index-family flags (session record).
6. **Independent evidence.** None exists today (the 32-field benchmark has
   `hitl_evaluation: null`; no harvest records). The blind expert labels planned in `CropStress/`
   are the only candidate.

**Go/no-go (all thresholds proposed).**

| Gate | Condition | If it fails |
|---|---|---|
| G0-a | unflagged scenes ≥ 70 % of 538 | the ET archive is unusable for constraints; stop |
| G0-b | R² of `r` on phase bin, month, NDVI, NDMI ≤ 0.50 | `r` is redundant with what the models already see; X2 is not justified |
| G0-c | median within-cycle lag-1 Spearman ρ of `r` ≥ 0.40 | `r` is mostly scene noise; X2 is not justified |
| G0-d | `r` agrees with independent evidence better than a vegetation-index-only rule | cannot be evaluated before labels exist; X2 stays blocked |

*Table 2. X0 gates. The 70 % in G0-a comes from the 2026-11-28 screen, where 451 of 538 dates
were common to all feature sets (session record).*

**Outputs.** A dated report with the flagged-scene list and its reasons, `c` by month, the
sensitivity of `r` to ±20 % in mid-season `Kc` and ±25 % in stage lengths, and every readout
with n. Stored under `thesis_implementation/reports/` through an openspec change.

### 4.2 X1 — completing the design and separating physics from phase

**Purpose.** Q1 and Q2, inside the existing harness
(`thesis_implementation/src/ssl_anomaly/physics_hybrid/`), with matched capacity.

**Status (2026-12-06): outside this repository.** The harness reads the 490-field archive and a
district weather series, which are not part of the data; nothing in X1 can be run on the zarr.

The existing study covers three of the four combinations of "structural baseline" and "soft
loss". The fourth, and two controls that the result of B2–B3 makes necessary, are missing.

| Arm | Prediction baseline | Soft loss | What the residual learner sees | Status | Question |
|---|---|---|---|---|---|
| `E2_random_init` | train median | off | previous optical + weather | exists | random-encoder control |
| `E2_gru` | train median | off | previous optical + weather | exists | reference |
| `E4_hybrid_physics_gru` | RUE canopy ODE | on | previous optical + weather | exists | — |
| `E5_hybrid_no_phys_loss` | RUE canopy ODE | off | previous optical + weather | exists | — |
| `E6_gru_phys_loss` | train median | on | previous optical + weather | **new** | Q2, hinge form |
| `E7_gdd_template_gru` | `E1_gdd_phase` prediction | off | previous optical + weather | **new** | Q1 |
| `E8_rue_weather_only` | RUE canopy ODE | off | weather only | **new** | absorption |

*Table 3. X1 arms. All neural arms use the same GRU (5,505 parameters in the causal protocol),
seeds {13, 42, 2026}, 20 epochs and the scenarios.*

- `E6` completes the 2 × 2. It is a one-entry addition to `neural_specs` in `experiment.py`
  (line 337) using `PhysicsLossWeights()` on the `E2_gru` inputs. B6 predicts a null; it is run
  because the prediction is cheap to check and the cell is what the external proposal calls
  Approach A.
- `E7` replaces the process-model baseline by the empirical GDD-phase template. If `E7` matches
  `E4`, the process model adds nothing beyond cycle-phase conditioning. This is the decisive
  control for Q1. It needs the template passed as `prior_baseline` in
  `prepare_sequence_inputs`.
- `E8` removes the previous optical observation from the residual learner's inputs, so its
  prediction cannot follow a developing decline. It tests the absorption explanation of B3.

**Severity ladder.** Scale every family's magnitude by s ∈ {0.25, 0.5, 1, 2}: abrupt drop
−0.04 … −0.32 NDVI (the decision-relevant drop 0.165 lies at s ≈ 1), stall deficit 0.045 …
0.36, senescence ramp scaled likewise, phenological delay 95 … 760 °C·d. s = 1 reproduces the
committed scenarios, so existing results remain comparable.

**Readouts per arm × family × severity.**

- Primary: event detection rate before event end at the calibrated 5 % threshold; mean delay.
- Secondary: AUPRC with its positive rate, and lift.
- Floor: floor-anchored probit dose–response, as in `scripts/build_mde_curve.py`
  (`fit_floor_probit`), giving Δ*(0.8), the magnitude at which detection reaches 80 %, with a
  bootstrap interval; censored above s = 2.

**Statistics.** Paired across arms on identical scenarios. Field-level cluster bootstrap
(1,000 resamples, fields as clusters) for paired differences, using
`clustered_bootstrap_metric_diff` (`src/ssl_anomaly/evaluation/metrics.py`, line 230). This
requires exporting per-observation scores and labels for every arm and seed; today only the
hybrid arm's field roll-up is written.

**Decision rules (minimum effects proposed).**

| Rule | Comparison | Readout | Minimum effect | Decision if the interval includes zero |
|---|---|---|---|---|
| R1 | `E6 − E2_gru` | mean lift; event detection | +0.010 lift, or +0.10 event detection on at least two families | the hinge-form soft loss has no effect |
| R2 | `E4 − E7` | mean lift | +0.010 | the process model adds nothing beyond a phase template |
| R3 | each neural arm − `E1_gdd_phase` | gradual-stall event detection at s = 1 | +0.10 | the arm is not an early-warning detector |
| R4 | `E8 − E4` | gradual-stall event detection at s = 1 | +0.10 | history conditioning is not the limiting factor |
| R5 | each arm − `E1_gdd_phase` | Δ*(0.8) per family | lower, intervals non-overlapping, and ≤ 0.165 | the arm does not lower the detection floor |

*Table 4. X1 decision rules. +0.010 lift is about 13 % of the chance level (0.0751): smaller
than the hybrid-versus-GRU difference (0.0133), larger than hybrid-versus-template (0.0013).
+0.10 event detection is about a fifth of the hybrid-versus-template gap on gradual stalls
(0.116 vs 0.565).*

### 4.3 X2 — the ET residual as an always-active constraint (only if X0 passes)

**Status (2026-12-06): not runnable.** It needs the ET products of X0, which are not part of the
data.

**Purpose.** Q2 for the always-active form, which is the one AgriPINN shows to matter.

| Arm | Change | What it tests |
|---|---|---|
| `X2a` | auxiliary head predicting `ETrF` from the same inputs as `E2_gru`; Huber loss on `ETrF` on Landsat dates only; anomaly score unchanged | whether learning toward an ET target changes NDVI-anomaly detection |
| `X2b` | score fusion `A = (1 − w)·z_NDVI + w·z_ET`, w ∈ {0.25, 0.5} fixed in advance | whether the ET residual adds a complementary signal as a separate indicator |

*Table 5. X2 arms. Both need field-level `ETrF` series from X0 and inherit its quality gate.*

Two limits are fixed in advance. Arms of X2 can no longer be checked against `CWSI_ET` or any
ET-family indicator, so only blind labels can validate them. And `X2b` evaluated on synthetic
injections is tuned and tested on the same target, so its result is reported as a sensitivity
analysis, not as accuracy.

### 4.4 X3 — misspecification and input-perturbation tests

**Status (2026-12-06): not runnable.** Every test needs inputs that are not part of the data.

For whichever arm survives X1:

- **Crop-coefficient misspecification** (X0, X2): mid-season `Kc` ±20 %, stage lengths ±25 %;
  report the change in every readout. Template: AgriPINN's label-noise table.
- **Weather-input perturbation**: ±5 % on ET0, VPD and temperature inputs at inference; report
  the change in scores and event detection. The idea is taken from the date-palm preprint,
  where it is asserted but not tested (`03_`).

## 5. How the external proposal maps onto these experiments

| Proposal element | Status here | Experiment |
|---|---|---|
| Sentinel-2 inputs, 30 m grid, sensor-keyed dates | exists in the zarr as HLS S30, 30 m, 32 fields, 2020–2025 | the only archive; no join |
| Landsat thermal and ET inputs | `lwir11` (TOA brightness temperature, not LST) is in the zarr's L30 group; no ET input exists in the data (corrected 2026-12-06) | thermal: `Research/10_…`, `11_…`; ET: not evaluable |
| Weather with rolling sums, VPD, ET0 | not in the data (corrected 2026-12-06); it was an input of the external study's arms | not evaluable |
| Sensor-specific encoders, masked reconstruction | not built; not part of this harness | out of scope |
| Shared GRU with temporal prediction | `E2_gru` and the hybrid arms | X1 |
| ET constraint as soft loss | untested; not evaluable on the zarr | X0 → X2 (not runnable) |
| Phenology-aware growth constraint | already the base objective; constraint-like terms inactive (B5, B6) | X1 (`E6`) |
| Energy balance | not evaluable: `Rn`, `H`, `LE` and `G` are not in the data | — |
| Fused score with weights w1–w3 | needs labels for the weights | X2b, sensitivity only |
| Isolation Forest baseline | exists in the lightweight study (B11) | carry its number as a reference |
| SSL GRU autoencoder baseline | patch arms of findings 23–25 and `E2_gru` | X1 |
| Physics-informed GRU | `E4` | X1 |

*Table 6. Mapping of the external proposal (`01_`, Table 1) onto this basis.*

## 6. λ without labels

No labelled validation target exists, so λ cannot be chosen as AgriPINN chooses it.

- **Hinge-form loss (`E6`).** The current weights make the terms 0.1 % of the loss. Run the grid
  {1, 10, 100, 1000} × the current weights and report the whole curve; no value is selected.
- **Always-active residual (X2).** Normalise each loss term by its value on the training set at
  the first epoch, so that λ is dimensionless, and run λ ∈ {0.01, 0.1, 1}. Proposed selection
  rule, fixed before the run: the smallest λ at which the process residual on held-out
  calibration data falls by at least 50 % relative to λ = 0 while clean RMSE worsens by at
  most 5 %. Synthetic-injection metrics are never used for selection.

## 7. Data, splits and leakage controls

*Corrected 2026-12-06: the data is the zarr alone.*

- **Data:** `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`; 32 fields; `L30` 315 and
  `S30` 317 scenes with 57 dual dates (575 unique dates), 2020-01-05 → 2025-12-30. No weather,
  no ET products, no other archive.
- The chronological split of the external 490-field study (train to 2020-12-31, calibration 2021,
  evaluation 2022–2023) belongs to that study and is recorded in `01_` §4.1.
- The 32 fields are two parallel rows of one estate unit: a field-level split does not remove
  neighbour dependence (shared management, irrigation and scene effects), and no spatially
  independent holdout exists.
- Scenes with a same-day L30 and S30 overpass are held out together.
- Injections are made only in the evaluation fold; the alarm threshold comes from the calibration
  fold only.
- Cycle error: the 159-row cycle table is unvalidated; report the share of evaluation events that
  fall in cycles the spatial check disputed, and rerun once without them.

## 8. Compute (CPU, `geo` environment, 4 threads)

*Corrected 2026-12-06: the figures below belong to the external 490-field study. X0 is not
runnable, so its estimate is void.*

- Measured unit cost of the existing study: 70–73 s per trained arm and seed in the causal
  protocol; the committed run took 1,752.5 s for 24 units plus the deterministic baselines,
  about 73 s per unit on average; peak RSS 1,180.5 MiB.
- `E6` alone: 6 units, about 7 min (extrapolated). All three new arms: 18 units, about 22 min
  (extrapolated), plus the severity ladder, which multiplies evaluation fourfold; its cost is
  unknown until measured in `--smoke`.
- X0: 1,614 scene reads (3 products × 538), processed one scene at a time (about 2 MB per
  scene as float64). The 2026-11-28 screen processed 9 × 539 scene-products in 2,769 s (session
  record), which would put X0 near 15 min; to be measured.

## 9. Reporting requirements

Every report carries `data_source`, git SHA, split hashes, seeds, device, threads, wall time,
peak memory, number of fields, events and observations per cell, positive rate with every
AUPRC, the censoring rule, `validation_ladder_rung: "L2"` and `stress_ground_truth: "absent"`.
No placeholder or NaN-filled metric is acceptable; a cell that cannot be computed is reported
as absent with its reason.

## 10. What would falsify the physics-guided line

If `E6` equals `E2_gru` (R1), `E7` equals `E4` (R2), no neural arm passes R3, and X0 fails
G0-b or G0-c, then process knowledge has no detectable value in this archive at L2. The
honest report would then be that an empirical cycle-phase template is the best early-warning
detector found, and that neural arms add detection of abrupt drops only.

## 11. Out of scope

Any data other than the zarr (corrected 2026-12-06); latent physical states (the proposal's
Approach B); pixel-level scoring beyond the existing single-scene export utility; foundation
models; any L3 or L4 claim; the CropStress multi-method benchmark.

## 12. Implementation gates

- Three openspec changes in `thesis_implementation`, one per experiment: X0; X1 with the
  severity ladder, score export and bootstrap; X2, created only if X0 passes. The archived
  spec `physics-hybrid-growth-anomaly-study` needs the new requirements added.

*Corrected 2026-12-06: suspended. None of these changes can be created for this repository while
the data is the zarr alone; `thesis_implementation` is a different repository with a different
data contract.*
- Unit tests for every new arm and for the ladder; `--smoke` end to end; then the exact
  command is handed to the owner. The agent launches no long run.
- Before X1 runs, the finding-29 corrections listed in `01_` §11 should be recorded, so that
  the new report supersedes a corrected baseline.
