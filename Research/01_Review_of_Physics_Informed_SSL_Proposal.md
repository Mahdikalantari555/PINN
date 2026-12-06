# Review of the "Physics-Informed Self-Supervised Growth Anomaly Detection" Proposal

**Date:** 2026-12-05 · **Reviewer:** AI co-worker · **Status:** reviewer's assessment; the owner has
not decided. **Claim ceiling of every number quoted below:** L2 (synthetic perturbations on the
real archive; no stress ground truth).

**Data contract correction (2026-12-06, owner decision).** The only data source of this repository is `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`. §4 quotes results of an external study on the 490-field Landsat archive (kept as external evidence); §5 assesses an ET constraint whose inputs are not in the data; §6 is replaced by a zarr-only data table.

---

## 1. What was proposed

**Source.** A proposal pasted by the owner into chat on 2026-12-05 (Persian; not stored in either
repository). The external author appears not to have known the work already done in
`../../thesis_implementation/`. Summary of its content:

| Element | Proposal |
|---|---|
| Name | PI-SSL-GRU: Physics-Informed Self-Supervised crop Growth Anomaly Detection |
| Inputs | Sentinel-2 (indices + bands), Landsat 8/9 (indices, LST, ETa, ETrF, reflectance), meteorology (T, RH, P, wind, radiation, ET0, with 7/15/30-day aggregates, VPD, cumulative ET) |
| Outputs | Pixel-level growth-anomaly score, "physical inconsistency score", field-level score, temporal anomaly maps |
| Architecture | Five modules: multi-sensor input layer, sensor-specific encoders, shared GRU encoder (masked reconstruction + temporal prediction), physics-informed learning module, anomaly head |
| Constraints (priority order) | 1) ET vs atmospheric demand, `ETa ≈ Ks·Kc·ET0`, as a soft constraint; 2) phenology-aware growth consistency, `L_growth = ‖Ĝ(t+1) − G(t+1)‖²`; 3) energy balance `Rn = H + LE + G`, deferred; 4) full soil-water balance, conditional on data |
| Loss | `L = L_SSL + λ1·L_ET + λ2·L_growth + λ3·L_temporal`, λ by normalisation and sensitivity analysis |
| Score | `A = w1·E_reconstruction + w2·E_prediction + w3·E_physical`, weights tuned on development data |
| Grid and timing | 30 m reference grid; every observation keeps its real date and sensor; observation masks instead of interpolation |
| Compute | GRU, hidden 32–64, 1–2 layers, sequence 24–36, batch 128–256, under 1 M parameters, CPU-first |
| Experiments | E1 Isolation Forest; E2 SSL GRU autoencoder; E3 E2 + weather; E4 physics-informed GRU; ablations removing the ET constraint, the phenology constraint, all constraints |
| Evaluation | AUPRC (primary), AUROC, F1, detection delay, physical residual, calibration; synthetic injection, independent evidence, temporal/spatial consistency; split by field and period |
| Roadmap | Five phases starting with a new data-integration phase for Sentinel-2 |
| Decision left open | Approach A (physics as soft loss terms, recommended first) versus Approach B (learn latent physical states such as Ks) |

*Table 1. Content of the external proposal. Source: chat transcript, 2026-12-05.*

## 2. Verdict

The direction is legitimate, but the proposal as written should not be adopted:

1. **Its main question has already been run here.** On 2026-12-04 the physics-guided hybrid study
   (finding 29) tested whether a process prior plus soft physics loss improves growth-anomaly
   detection. The soft loss contributed nothing; the structural prior contributed a small gain
   over the pure GRU that is indistinguishable from simple cycle-phase templates (§4).
2. **Its recommended first step is the variant that came back null**, and the run artifacts show
   why: the loss terms are inactive (§4.2).
3. **Its evaluation cannot measure what it claims.** All deep arms sit at the detection floor of
   the severity protocol, and AUPRC without the positive rate is unreadable at these effect
   sizes (§4.3).
4. **Its ET constraint is under-specified**: with a free `Ks` it is an identity; with `Ks = 1` it
   is a crop-coefficient residual that `CWSI_ET` products, which are not in the data (§5), already approximate.

What is worth keeping: the anomaly-not-cause wording, the 30 m grid, real observation dates
with masks, soft rather than hard constraints, the ablation logic, and Approach A before B.

## 3. What the proposal gets right

- Outputs are called growth anomalies, not stress causes.
- Soft constraints with stated uncertainty, not hard physical laws for every pixel.
- Real acquisition dates, sensor identity, time gaps and masks instead of forced interpolation.
- A 30 m reference grid, which avoids false precision and is already the grid of both archives.
- Ablations are planned alongside the main comparison, and synthetic anomalies are explicitly
  not treated as proof of real-stress detection.
- Approach B (latent physical states) is deferred rather than attempted first.

## 4. Evidence in this project that bears on it

*External evidence. The study below ran on the 490-field Landsat archive with a district weather series. None of that data is part of this repository's data (owner decision 2026-12-06). The numbers are quoted as historical results and cannot be reproduced here.*

### 4.1 The same question was run on 2026-12-04

Study `physics_hybrid_growth`, git `8e99f51c`, owner-executed on CPU (4 threads). Panel: 431
fields × 357 dates (2013-03-30 → 2023-12-31), field-median zonal statistics of `stats.zarr`,
3,744 aligned cycles from `cycles_490_v3.parquet`. Split: train to 2020-12-31 (243
acquisitions), calibration 2021 (34), evaluation 2022–2023 (80). 34,383 scored evaluation
observations. `LST`, `ETa` and `CWSI` are excluded from every arm by design. Wall 1,752.5 s,
peak RSS 1,180.5 MiB.

| Arm | Prediction baseline | Physics loss | Parameters | Clean RMSE | Mean AUPRC ± std (3 seeds) | Lift |
|---|---|---|---|---|---|---|
| `E2_random_init` | train median | off | 33 | 0.1959 ± 0.0023 | 0.0697 ± 0.0021 | −0.0054 |
| `E2_gru` | train median | off | 5,505 | 0.2072 ± 0.0013 | 0.0794 ± 0.0028 | +0.0043 |
| `E4_hybrid_physics_gru` | RUE canopy ODE | on | 5,505 | 0.1888 ± 0.0030 | 0.0927 ± 0.0012 | +0.0176 |
| `E5_hybrid_no_phys_loss` | RUE canopy ODE | off | 5,505 | 0.1889 ± 0.0031 | 0.0927 ± 0.0012 | +0.0176 |
| `E1_climatology` (day of year) | none | — | 0 | 0.2111 | 0.0784 | +0.0033 |
| `E1_gdd_phase` | none | — | 0 | 0.2038 | 0.0914 | +0.0163 |
| `E3_physical_rue` | none | — | 7 fitted | 0.1797 | 0.0802 | +0.0051 |
| `E3_physical_gdd_curve` | none | — | 5 fitted | 0.2008 | 0.0898 | +0.0147 |

*Table 2. Causal (operational) protocol. "Lift" is mean AUPRC minus the chance level 0.0751
(mean positive rate over the four perturbation families). Deterministic arms have no seeds.
Source: `../../thesis_implementation/data/studies/physics_hybrid_growth/real_v1/summary.json`
(`protocols.causal.arms`, `deterministic_baselines`); lift computed 2026-12-05.*

| Perturbation family | Positive rate | Events | `E2_gru` | `E4` | `E1_gdd_phase` | `E3_physical_rue` | `E3_gdd_curve` | `E1_climatology` |
|---|---|---|---|---|---|---|---|---|
| Abrupt canopy drop (−0.16 NDVI) | 0.0377 | 216 | 0.0370 | 0.0502 | 0.0339 | 0.0348 | 0.0360 | 0.0295 |
| Gradual growth stall (0 → −0.18 over 64 d) | 0.0447 | 216 | 0.0550 | 0.0819 | **0.1130** | 0.0758 | 0.0909 | 0.0527 |
| Radiation-decoupled senescence | 0.0314 | 216 | 0.0601 | 0.0656 | 0.0596 | 0.0422 | 0.0645 | **0.0722** |
| Phenological delay (380 °C·d) | 0.1866 | 216 | 0.1657 | 0.1732 | 0.1592 | 0.1679 | 0.1676 | 0.1594 |

*Table 3. AUPRC by perturbation family, causal protocol, mean over 3 seeds for neural arms. An
AUPRC below the positive rate is below chance. Source: `summary.json`
(`by_perturbation_family`, `perturbations`).*

| Perturbation family | `E2_gru` | `E4` | `E1_gdd_phase` | `E3_physical_rue` | `E3_gdd_curve` | `E1_climatology` |
|---|---|---|---|---|---|---|
| Abrupt canopy drop | 0.062 | 0.068 | 0.125 | 0.079 | 0.097 | 0.046 |
| Gradual growth stall | 0.026 | 0.116 | **0.565** | 0.088 | 0.250 | 0.009 |
| Radiation-decoupled senescence | 0.202 | 0.213 | 0.222 | 0.222 | 0.218 | 0.218 |
| Phenological delay | 0.196 | 0.147 | 0.250 | 0.176 | 0.245 | 0.255 |
| Mean delay, growth stall (days) | 27.4 | 64.6 | 39.0 | 33.8 | 57.6 | 20.0 |

*Table 4. Share of the 216 events per family detected before the event ends, at the alarm
threshold calibrated to a 5 % calibration-set alarm rate. Source: `summary.json`
(`event_detection_rate`, `mean_detection_delay_days`).*

Offline (bidirectional, non-operational) protocol: `E2_gru` 0.1036 ± 0.0011, `E4` 0.1017 ±
0.0041, `E5` 0.1018 ± 0.0042, `E2_random_init` 0.0911 ± 0.0051. The hybrid and the pure GRU
are tied there (Δ −0.0019, 95 % t-interval [−0.0149, +0.0110]).

### 4.2 Four things finding 29 does not say

1. **The hybrid does not clearly beat the strongest simple baseline.** `E1_gdd_phase`, the
   empirical median NDVI per 150 °C·d growth-degree-day bin, reaches 0.0914 against the
   hybrid's 0.0927: a difference of +0.0013, about one seed standard deviation (0.0012). The
   hybrid is higher in 2 of 3 seeds (+0.0021, +0.0019) and lower by 0.0001 in the third.
   Against the parametric GDD curve (`E3_physical_gdd_curve`, 0.0898) the difference is
   +0.0029. The finding's headline and its three contrasts (`H_hybrid`, `H_loss`, `H_residual`)
   compare `E4` only with `E2_gru`, `E5` and `E3_physical_rue`.
2. **On the early-warning family the simple template is far better.** For gradual growth
   stalls `E1_gdd_phase` detects 56.5 % of 216 events (mean delay 39 days) where the hybrid
   detects 11.6 % (delay 65 days) and the pure GRU 2.6 %. The hybrid is better on abrupt drops
   (0.0502 vs 0.0339) and slightly better on senescence (0.0656 vs 0.0596). Event detection on
   senescence is 0.20–0.22 for every trained arm and every template, including day-of-year
   climatology.
3. **The soft physics loss is inactive, not merely unhelpful.** `E4` and `E5` differ by at most
   4.4 × 10⁻⁵ in per-seed mean AUPRC. In the final epoch the physics terms of `E4` are
   0.10–0.19 % of its total loss (`loss_bounds = 0`, `loss_phen` 6 × 10⁻⁶ to 2 × 10⁻⁵,
   `loss_smooth` 3 × 10⁻⁴ to 5 × 10⁻⁴, against `loss_obs` 0.0454–0.0466). The pure GRU
   violates the same constraints about as rarely: applying `E4`'s weights to `E2_gru`'s
   reported terms would add 0.07–0.09 % to its loss. These are hinge penalties on constraint
   violations, and neither arm violates. A loss of this form cannot change the model unless its
   weights rise by about two orders of magnitude.
4. **The stress pathway of the fitted process model is switched off.** The RUE canopy model's
   VPD sensitivity was fitted at its lower bound (`k_vpd = 0.0100`; bounds 0.01–0.80), so the
   atmospheric-demand factor is 0.973 at VPD = 4 kPa, and the senescence onset sits at its
   upper bound (`gdd_sen = 3800 °C·d`). The prior that gives `E4` its advantage is in practice
   a smooth cycle-age template driven by temperature and radiation. That is consistent with
   point 1: an empirical cycle-age template does nearly as well.

*Source: `summary.json` (`per_seed.train.final_loss`, `branch_a_physics.rue_params`);
`../../thesis_implementation/src/ssl_anomaly/physics_hybrid/physics.py` lines 292–293 (fit
bounds), line 33 (`VPD_REF_KPA = 1.2`).*

A plausible mechanism for point 2, not tested in that study: the neural arms condition their
prediction on the previous optical observation, so a slow decline is partly absorbed into the
prediction. Finding 20 measured this absorption for the field-level autoencoder
(α ≈ 0.38–0.50 of persistent drops at S4–S6) and found none for the frozen climatology
(`../../thesis_implementation/docs/findings/20_reconstruction_invariance.md`). The GDD-phase
template does not look at the previous observation.

### 4.3 The detection floor

The proposal's evaluation plan assumes that AUPRC on injected anomalies can rank models. In
this project it has not been able to:

- Under the corrected severity protocol no deep arm reaches MDM80 (80 % detection at 5 %
  cycle-level false alarms) inside the ladder; the best detection anywhere is 0.456 at S6 on
  SAVI, and S6 is a 0.40 index drop, about 6.1 × the across-field MAD of 0.066 (finding 25).
  The field-level arms, including the `B1` climatology, were already censored above S6
  (finding 18).
- The decision-relevant drop is fixed at 0.165 index units in `scripts/build_mde_curve.py`
  (`DELTA_REQ`), the top of the realistic-stress range; no arm reaches 80 % detection there.
- In the lightweight detector study (spatial-block holdout, 3 seeds) AUC-PR is 0.147 ± 0.002
  for local outlier factor, 0.141 ± 0.002 for robust z-score, 0.125 ± 0.001 for the magnitude
  baseline and 0.119 ± 0.002 for Isolation Forest
  (`/home/mahdi/RS/Thesis/.scratch/robust-zscore-growth-ad/outputs/REPORT.md`).

So a physics-informed model has to be judged by a readout that can move at the floor: the
minimum detectable magnitude and event-level detection at a fixed false-alarm rate, with
field-level confidence intervals. Finding 29 reports t-intervals over 3 seeds only, which is
below the owner's own standard (field-level bootstrap; review of 2026-11-27).

### 4.4 The proposal's "phenology-aware growth constraint" is already the base objective

`L_growth = ‖Ĝ(t+1) − G(t+1)‖²` is one-step-ahead forecasting error. In the hybrid study
every arm is trained on exactly that (Huber loss on the observed NDVI), and the proposal's
separate `L_temporal` names the same quantity a third time. None of the three is a constraint.
The only constraint-like terms in the study (monotone canopy inside the vegetative GDD window,
bounded step change, physical bounds) are the inactive ones of §4.2 point 3.

## 5. Assessment of the proposed constraints

*Corrected 2026-12-06: none of the quantities discussed in this section (`ETa`, `ETrF`, `CWSI_ET`, `LST`, ET0, weather) is in the zarr. The ET constraint is therefore not evaluable in this repository. The assessment is kept as the record of why it was rejected for this project.*

**ET versus atmospheric demand (`ETa ≈ Ks·Kc·ET0`).**

- *Specification gap.* If `Ks` is free per pixel and date, the relation holds by definition
  (`Ks := ETa / (Kc·ET0)`). If `Ks` is fixed at 1, the residual `ETa − Kc·ET0` is a
  crop-coefficient stress index, which is what the METRIC `CWSI_ET` products approximate. The
  proposal does not say which.
- *Reference mismatch.* FAO-56 crop coefficients apply to grass reference `ET0` (Allen et al.,
  1998, Table 12); METRIC's `ETrF` is the fraction of an alfalfa-based reference `ETr` (Allen
  et al., 2007). Tabulated `Kc` values cannot be placed next to `ETrF` without a conversion.
- *Circularity.* METRIC derives `ETa` from the surface energy balance with `LST` as the
  controlling input. A model that also sees `LST` can learn the "physical" residual from its
  own inputs; the residual is then a feature transform, not independent evidence.
- *Product quality.* The 2026-11-28 feature-screen session recorded `ETaDaily` inflated about
  1.5–2× on roughly 80 summer dates (implied `ETr` 15.8–17.2 mm d⁻¹ against 11.3–11.6 on
  unflagged neighbours) and a Landsat-9 versus Landsat-8 offset of −1.41 mm d⁻¹. That session's
  report under `.scratch/stress-feature-screen/` is no longer on disk (checked 2026-12-05), so
  the flagged-date list must be regenerated before any ET term is used. The same session found
  that ET-family anomaly flags barely overlap vegetation-index flags (top-1 % Jaccard
  0.04–0.06); which family is right is unknown.
- *Consequence for validation.* `LST`, `ETa` and `CWSI` are the only quasi-independent evidence
  family in the archive and are kept out of every arm for that reason. An ET-constrained model
  consumes that evidence. The constraint therefore needs a different independent check
  (blind expert labels, harvest records).

**Phenology-aware growth consistency.** Covered in §4.4. A real constraint would need a stage
reference. The stage depends on cycle boundaries: the 2026-11-29 session record states that
the audit of `cycles_490_v3` failed on a fresh stratified sample (two confirmed bad panels,
fields 172 and 331; not re-verified for this review), and a replacement protocol is still a
draft (`../CropStress/03_Crop_Growth_Cycle_Extraction_Protocol_v0.1.md`). Any
stage-conditioned quantity inherits that error. That table belongs to the 490-field archive,
which is not part of the data; the zarr's own 159-row cycle table is likewise unvalidated
(`04_` B15).

**Energy balance.** `Rn`, `H`, `LE` and `G` existed in the METRIC product archive outside this
repo (not part of the data since 2026-12-06), and METRIC closes the balance by construction. The residual is a quality-assurance check on METRIC, not a
constraint on a learning model. The proposal is right to defer it.

**Other points.**

- There is no weather in the data (corrected 2026-12-06). The district series that existed on
  2026-12-05 was one point shared by all fields, so ET0 and VPD could not have separated fields on
  the same date.
- Water and salinity stress both close stomata and reduce ET. ET-type constraints cannot
  disentangle them, which is the promise in the thesis title.
- The fused score `w1·E_rec + w2·E_pred + w3·E_phys` needs weights tuned on labels that do not
  exist; tuned on synthetic injections it would be tuned on its own evaluation target.

## 6. Data facts (the zarr, checked 2026-12-06)

| Fact | Value | Source |
|---|---|---|
| Location | `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`, groups `L30` and `S30`; the only data of this repository | owner decision 2026-12-06 |
| Grid and extent | EPSG:32639, 30 m, 100 × 164; bounding box of the 32 farm polygons plus a 210 m buffer; not polygon-masked | zarr attributes `grid` |
| Dates | 2020-01-05 → 2025-12-30; `L30` 315 scenes, `S30` 317, 57 dates in both (575 unique) | zarr `time` |
| Bands | `L30`: blue, green, red, nir08, swir16, swir22, lwir11. `S30`: blue, green, red, nir08, nir08a, rededge05, rededge06, rededge07, swir16, swir22 | zarr `bands` |
| Values | `data` float32, already scaled upstream (×0.0001); `lwir11` stored verbatim; no NaN anywhere in the store | zarr `data`; checked 2026-12-06 |
| QA | `fmask`: bit-packed HLS QA stored as float32 (cast to uint8 before bit tests; 255 = nodata); no nodata over farm pixels | zarr `fmask`; checked 2026-12-06 |
| Cadence | median gap 5 days (`S30`) and 7 days (`L30`); longest 35 and 57 days | zarr `time`; checked 2026-12-06 |
| Scene selection | clear scenes only: upstream cloud fraction at most 0.10 (largest in the store 0.093 for `L30`, 0.081 for `S30`) | zarr `cloud_fraction` |
| Not in the store | weather of any kind; ET, ETrF, CWSI, LST and LAI products; Sentinel-1; farm attributes (variety, ratoon class); harvest, irrigation, yield and ECe labels; validated cycle boundaries | — |
| Farm boundaries | the one auxiliary file: the boundary geometry the zarr attributes name (`grid.roi`, with sha256); used for geometry only | zarr attributes |
| Derived tables in this repository | 159-row cycle table, unvalidated; two of its boundaries are contradicted by the spatial check | `../cycles/README.md`, `../cycles/spatial_check_191_192.md` |

*Table 5. Data facts. The table of 2026-12-05 described archives that are outside the data
contract since 2026-12-06 and has been removed.*

Consequences: the proposal's phase 1 (Sentinel-2 ingestion, 30 m alignment, sensor-keyed timing)
already exists inside the zarr. Its ET and weather inputs have no counterpart in the data, and
variety and ratoon class are not part of the data either.

## 7. Approach A versus Approach B

**Approach A (soft loss terms).** The project's evidence is that the hinge-type growth
regularisers do nothing once a structural prior is in place, and would add under 0.1 % to the
loss without one (§4.2). That does not rule out a soft constraint in general: AgriPINN's
process residual is always active (the time derivative of biomass against a growth equation)
and changes training for every sample. The two forms must not be confused. An always-active
ET residual, `ETa − Kc(stage)·ET0` with `Ks = 1`, pulls the model toward a crop-coefficient
index; whether that would help detection is an open question that cannot be tested here: `ETa` and ET0
are not in the data (corrected 2026-12-06; `04_`, X0–X2 are suspended).

**Approach B (latent `Ks`).** Keep it deferred. All three closest papers either admit that the
latent states are not identifiable (Shi et al., 2026; Miranda et al., 2025) or avoid the issue
(Mujeeb, 2026; see `03_`). Without irrigation records a latent water-stress coefficient in an
irrigated, saline system would mix water status with salinity and management, and nothing in
the archive could validate it.

## 8. Naming

"Physics-informed" overclaims here: there is no equation residual in the PINN sense, `Kc` is an
empirical agronomic relation, and `ETa` is itself a model output. Willard et al. (2022) place
residual and hybrid designs in a separate category from physics-based losses. "Physics-guided"
(the wording of finding 29) or "process-constrained" is accurate. The proposed
"physical inconsistency score" is a derived proxy and must be labelled as such wherever it is
shown.

## 9. What to take to the advisor

Not a five-module framework. Two facts and two questions:

- A first physics-guided experiment exists (external study on the 490-field archive). Under the causal protocol the hybrid arm scores
  above the pure GRU (0.0927 vs 0.0794 mean AUPRC), but its gain over the best simple
  cycle-phase template is +0.0013, the soft physics loss contributes nothing, and on slow
  growth stalls the simple template detects 56.5 % of events against the hybrid's 11.6 %.
  Everything is L2.
- Questions: (1) is the physics-guided line the thesis core or one chapter beside the
  CropStress multi-method benchmark? (2) is an L2 claim enough for the committee, or is blind
  expert labelling (L4) required first?

## 10. Corrections to statements made in the chat review of 2026-12-05

- The chat review called the untested "pure GRU + physics loss" arm "the obvious first
  experiment" and said its wiring had not been checked. It has now been checked: the arm is a
  one-entry addition to `neural_specs` in `experiment.py`, and the measured loss shares predict
  a null for that form of the loss (`04_`, X1).
- The chat review repeated finding 29's headline without noticing that `E1_gdd_phase` is not
  beaten. §4.2 corrects this.
- The chat review quoted the archived note that the benchmark's cycle extraction "never
  worked". The code was fixed in the working tree when that was written and is now committed
  (`62197e5`, `75f4a86`); the report on disk still predates the fix and a rerun is in progress
  (Table 5).

## 11. Follow-up corrections in `thesis_implementation` (not applied)

| Item | Where | What is wrong | Suggested fix |
|---|---|---|---|
| Finding 29 headline and contrasts | `docs/findings/29_physics_hybrid_v2_fixed.md` | Contrasts omit `E1_gdd_phase` (0.0914) and `E3_physical_gdd_curve` (0.0898); family AUPRCs are averaged without their positive rates; intervals are over seeds | Add `E4 − E1_gdd_phase` and `E4 − E3_gdd_curve`; report lift and event detection by family; add field-level bootstrap |
| Runbook wall time | `docs/physics_hybrid_growth_study.md` §2.2 | "~4–7 minutes total across all 5 arms" | Measured 1,752.5 s (29.2 min) for 4 neural arms × 3 seeds × 2 protocols plus deterministic baselines |
| Task status | `openspec/changes/archive/2026-12-04-physics-guided-hybrid-growth-ad/tasks.md` | Task 3.5 (owner-gated real-archive execution) is unchecked although the run exists | Tick with a pointer to the run, or leave and note |
| Report of cycle source | `reports/mpc_benchmark/` | Output on disk is from the day-of-year fallback; the fix is committed (`62197e5`, `75f4a86`) and a rerun is in progress | Verify the rerun (`cycle_id` non-null, `cycle_extraction.status == "ok"`), then label |

*Table 6. Corrections that follow from this review. None is applied; they touch files owned by
parallel sessions and go through an openspec change.*

## Sources

- Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration:
  Guidelines for computing crop water requirements* (FAO Irrigation and Drainage Paper 56). FAO.
  https://www.fao.org/4/x0490e/x0490e0b.htm
- Allen, R. G., Tasumi, M., & Trezza, R. (2007). Satellite-based energy balance for mapping
  evapotranspiration with internalized calibration (METRIC)—Model. *Journal of Irrigation and
  Drainage Engineering, 133*(4), 380–394.
- Miranda, M., Charfuelan, M., Valdenegro Toro, M., & Dengel, A. (2025). *Informed learning for
  estimating drought stress at fine-scale resolution enables accurate yield prediction*
  (arXiv:2510.18648). arXiv. https://arxiv.org/abs/2510.18648
- Mujeeb, M. J. (2026). *Physics-guided cross-attention for spatial generalization in
  satellite-based date palm stress detection* [Preprint]. SSRN 6889918. See `03_`.
- Shi, Y., Srivastava, A. K., Behrend, D., Gaiser, T., Thuy, N. H., Zhang, X., Sobeih, T.,
  Ewert, F., Halder, K., & Han, L. (2026). AgriPINN: A process-informed neural network for
  interpretable and scalable crop biomass prediction under water stress. *Smart Agricultural
  Technology, 15*, 102539. https://doi.org/10.1016/j.atech.2026.102539
- Willard, J., Jia, X., Xu, S., Steinbach, M., & Kumar, V. (2022). Integrating scientific
  knowledge with machine learning for engineering and environmental systems. *ACM Computing
  Surveys, 55*(4), Article 37. https://doi.org/10.1145/3514228
