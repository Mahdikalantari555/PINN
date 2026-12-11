# Pixel-level phenology-aligned benchmark protocol (A1/A2)

Date: 2026-12-11  
Status: **protocol draft for registration; not an approved G2 gate**

## 1. Objective

Evaluate whether multi-year phenology-aligned EVI2 anomalies provide a stronger and more interpretable label-scarce growth-anomaly reference than the legacy magnitude comparator and the physics-informed M0/PISSM family.

This protocol is separate from historical D7/D8 AC-20. It must not retroactively relabel or replace historical scores. G2 owner verdict and G3 prohibition remain unchanged until a new benchmark is registered and reviewed.

## 2. Compared methods

| ID | Method | Primary output | Interpretation |
|---|---|---|---|
| A0 | Legacy pre-onset magnitude z-score | Absolute magnitude deviation | Diagnostic comparator only; not registered A2 |
| A1-DOY | Multi-year DOY EVI2 baseline | Absolute residual / training between-year spread | Calendar-time anomaly |
| A2-DAE | Multi-year DAE-aligned EVI2 baseline | Absolute residual / training between-year spread | Emergence-relative anomaly |
| A2-AGDD | Multi-year AGDD-aligned EVI2 baseline | Absolute residual / training between-year spread | Thermal-time anomaly |
| A2-DAE-OU | OU innovation layer on A2-DAE residuals | Causal standardized innovation | Project extension; secondary result |
| A2-AGDD-OU | OU innovation layer on A2-AGDD residuals | Causal standardized innovation | Project extension; secondary result |
| M0/PISSM | Frozen physics-informed comparator | Existing registered score | Include in a direct ranking only after common pixel support and observation-scale comparability are demonstrated; otherwise report separately |

Raw signed residuals must always be retained. OU scores are reported separately and must never replace the primary A1/A2 raw-residual scores.

### Comparability gate for M0/PISSM

A1/A2 operate on HLS EVI2. The current PISSM implementation uses a SAVI-derived biomass proxy and field-level weather/forcing. These are not automatically the same observation scale or spatial support. Until a training-only, auditable common representation is validated, A1/A2 and M0/PISSM must be reported in separate panels; no direct rank or superiority claim is allowed. The legacy D7/D8 AC-20 comparator is also not a substitute for this common-support comparison.

## 3. Data and provenance contract

- Input: read-only MPC-derived HLS L30/S30 pixel cubes, Fmask QA, ROI geometry and Stage-1 daily weather/AGDD.
- Use only the audited UTM 39N grid and its registered affine. Do not infer georeferencing from Zarr dimensions.
- HLS reflectance values in the current Zarr are already stored as DN × 1e-4; do not apply the scale factor a second time.
- Exclude fill, cloud, cloud-adjacent, shadow, snow and water pixels before calculating NDVI/EVI2.
- Before index calculation, map S30 red/NIR into the L30 reflectance domain using same-day, same-pixel clear pairs strictly before the held-out year. Fit per-field robust affine transforms on training dates only.
- If fewer than five pre-test dual-sensor dates or 500 paired training pixels are available, the fitted slope is outside [0.5, 1.5], or training-pair RMSE exceeds 0.05 reflectance units, exclude S30 for that field and use the L30-only date axis; do not blend uncalibrated sensors or retain empty S30-only dates.
- Same-day L30/S30 observations may be averaged only after successful training-only harmonization and per-sensor QA.
- Record calibration cutoff, pair counts, slopes, intercepts, RMSE, fallback frequency, pixel cube, tensor, ROI, weather and output hashes; retain git SHA, software versions, dates, band definitions, QA policy and grid contract.
- No weather fetch is performed inside the diagnostic runner. The Stage-1 weather batch manifest must exist and pass its own provenance checks.

## 4. Temporal alignment and emergence

- A1-DOY uses calendar day-of-year.
- A2-DAE uses days after a WISE-style satellite green-up proxy.
- A2-AGDD uses cumulative growing degree days rebased to the same green-up proxy.
- The green-up proxy is not a verified crop-emergence date. Record candidate event date, confirmation date, momentum, annual event count and selected-anchor coverage.
- The default WISE-style implementation processes the complete calendar-year series and uses post-candidate season momentum; it is retrospective, not an online anchor. Sequential OU scoring after this anchor does not make the anchor causal.
- An optional `online_trailing` project extension now uses past-only trailing smoothing and scores A2 only from the confirmation date onward. It is not the published WISE algorithm and must be evaluated as a separate arm. The first confirmed event is fixed at confirmation; later events must not retroactively replace it. Do not claim operational early warning until its KSC anchor coverage, cadence sensitivity and detection behavior are validated.
- The retrospective implementation retains the strongest candidate event per pixel/calendar year; the online mode fixes the first confirmed event. DAE/AGDD records are capped at the end of the anchor calendar year. This is a declared single-dominant-cycle assumption, not a universal crop rule, and may truncate cross-year crop cycles. If multiple events or cross-year cycles are common, the benchmark is blocked until cycle identity is explicitly resolved.
- AGDD uses the current Stage-1 base temperature (9 °C) and daily weather source. Its crop-specific suitability and weather completeness must be audited before interpretation.

## 5. Splits and leakage control

- Primary split: leave-one-year-out (LOYO). The requested held-out year is passed explicitly; the default is 2025 only because that is the current local runner default, not because it is guaranteed to be complete.
- Training years must be strictly disjoint from the held-out year. A pixel-season is eligible only when at least three distinct training years and sufficient common coordinate support remain.
- Baseline curves, between-year spread, OU parameters and any alert thresholds are fitted using training years only.
- OU residuals are cross-fitted by leaving one training year out before fitting the OU process.
- OU innovations are scored sequentially in date order after the retrospective anchor. This is causal conditional on that anchor, not an online end-to-end detector; no early-warning claim is allowed until a past-only anchor mode is evaluated.
- Do not extrapolate outside the common training support; unsupported observations remain NaN and are reported.
- Secondary robustness split: spatial-block/leave-one-field-out. It must not mix pixels from the same held-out field into training if the claim is cross-field generalization.

## 6. Synthetic injections and negative controls

The benchmark must reuse the existing registered injection definitions where possible and register any new arm before execution.

Positive injections (apply to the EVI2 pixel series before scoring; preserve an untouched copy):
- gradual growth suppression after green-up;
- abrupt persistent growth shock;
- one-date transient disturbance;
- configurable onset and severity ladder.

Negative controls:
- phenology shift with no vigor loss;
- normal harvest/senescence or seasonal decline;
- weather-driven phase delay without persistent growth loss;
- cloud/missing-observation gaps;
- L30/S30-only date or sensor-offset perturbation.

Injection labels are evaluation truth only. They must never enter baseline fitting, emergence detection, threshold calibration or OU fitting.

## 7. Metrics and reporting

Primary:
- pixel-level AUPRC on the held-out synthetic injection labels;
- detection delay from injected onset;
- false-positive rate on each negative-control arm.

Secondary:
- precision/recall at a threshold calibrated from clean training data only;
- per-field and per-year distributions;
- spatial-block bootstrap confidence intervals;
- anchor coverage, event multiplicity, valid-observation coverage, unsupported fraction and no-extrapolation rate;
- raw residual and OU innovation results shown side by side.

Report per-pixel coverage and per-field summaries before any spatial aggregation. A map is a visualization of the scores, not independent validation.

## 8. Acceptance and claim limits

1. Run Stage-0 and Stage-1 gates successfully on the actual archive.
2. Audit cadence and pixel QA coverage; reject unsupported pixels rather than silently filling long gaps.
3. Audit per-field S30-to-L30 training-only calibration support, coefficients and residuals by season; verify the fallback rate before using merged observations.
4. Review WISE candidate anchors and multiple-event frequency on representative KSC trajectories.
5. Verify weather units, daily coverage, base temperature and AGDD rebasing.
6. Run every baseline and M0 on identical held-out pixels, dates, injections and negative controls.
7. Re-run with registered seeds and spatial blocks; publish all failures and coverage exclusions.
8. Register frozen thresholds and the benchmark before any gate result is interpreted.
9. Obtain owner review before changing G2 or permitting G3.
10. Do not use retrospective WISE-anchor output for operational early-warning claims. Validate `online_trailing` separately on KSC and compare methods only on common supported dates.

No superiority claim is allowed from synthetic CI alone. Synthetic tests validate software contracts; they do not establish crop-domain validity or real-world stress detection. The first benchmark release must also show that A2-DAE/A2-AGDD reduce false alarms on a phase-shift-only negative control relative to A1-DOY.
