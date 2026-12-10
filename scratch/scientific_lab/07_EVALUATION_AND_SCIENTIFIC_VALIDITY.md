# 07 — Evaluation and Scientific Validity

## 1. Evaluation is part of the task definition

A task is incomplete until its target semantics, split, forecast information set, metric, aggregation, and uncertainty policy are specified.

## 2. Split protocols

### Temporal holdout

Train on earlier periods and evaluate on later periods. All learned preprocessing, normalization, calibration, and thresholding use training data only.

### Farm holdout

Hold out entire farms. This measures transfer among farms within the same estate; it does not establish geographic or crop-system transfer.

### Joint farm-temporal holdout

Hold out farms and future periods. Use only if sample size supports stable estimates.

### Spatial block holdout

Use spatially contiguous blocks where pixel-level dependence would otherwise leak across random splits.

### Weather/regime holdout

Hold out defined forcing regimes only when the regime definition is preregistered and the sample size is adequate.

### Forecast origin protocol

For forecasting, every sample has a forecast origin. Inputs must be available at or before that origin. Future weather is permitted only if it represents an explicitly available forecast product and its forecast issue time is recorded.

## 3. Leakage checklist

- No random pixel split as sole evidence for spatial transfer.
- No future observation in forward forecasting.
- No target-derived feature leaking target information.
- No preprocessing fitted on validation/test.
- No threshold or calibration tuned on test labels.
- No duplicate pixels, overlapping windows, or adjacent observations crossing split boundaries without explicit dependency controls.
- No farm-level aggregate derived from held-out targets used as input.
- No use of post-event information for early-warning claims.

## 4. Metrics

### Continuous prediction

- MAE, RMSE, R².
- Skill versus persistence, climatology, and task-specific baselines.
- Horizon-specific error.
- Bias and error distribution.
- Per-farm and per-time summaries.

### Reconstruction

- Masked-only metrics on intentionally withheld valid observations.
- Stratification by gap length, sensor, season, and phase.
- Preserve observed input values and report whether outputs are interpolated or extrapolated.

### State estimation

- Error only against independent or known synthetic truth.
- State observability and identifiability diagnostics.
- Parameter/state uncertainty and correlation.
- Plausibility constraints separately from observation fit.

### Event/anomaly detection

- Precision-recall and event-level recall.
- False alarms per farm/time unit.
- Detection delay.
- Event matching policy.
- Threshold calibration on training/validation only.
- Event labels and uncertainty protocol must be documented.

### Physical consistency

- Constraint violation rate/magnitude.
- Process residual distribution.
- Conservation/balance residuals where applicable.
- Out-of-domain state/parameter rates.
- Stability under forcing perturbations.

### Computational performance

- Wall time, CPU utilization, peak RAM.
- Model parameter count and trainable parameter count.
- Inference throughput.
- Artifact size and run reliability.

## 5. Aggregation and uncertainty

Retain prediction-level records. Report pooled metrics and group-aware metrics. Do not average incompatible metrics or collapse all observations to one scalar before evaluation.

Use paired bootstrap over the correct independent unit (e.g., farm, temporal block, or event) rather than assuming pixels are independent. Report confidence intervals, seed variability, and number of independent groups. With only 32 farms, state the limitations of farm-level uncertainty estimates.

## 6. Physical contribution analysis

For a lower-is-better score:

[
\Delta_{physics}=S_{baseline}-S_{physics}
]

Positive values indicate improvement. Use matched samples, identical split, target, preprocessing, and comparable compute budgets. Report per-farm effects and confidence intervals. For higher-is-better metrics, define the sign convention explicitly.

Ablations should isolate:
- physics features;
- physics loss;
- hybrid process;
- data assimilation;
- individual process modules;
- sensor contributions;
- data volume and missingness.

## 7. Baselines

At minimum consider:
- persistence;
- seasonal/calendar climatology;
- interpolation/local trend for reconstruction;
- simple linear/regularized models;
- task-specific classical methods;
- current strongest project baseline.

A deep model is not useful as a comparator if a trivial baseline is missing.

## 8. Target provenance and evidence boundaries

Each target must be labeled as one of:
- direct observation;
- independently measured reference;
- remotely sensed derived product;
- model-derived product;
- proxy label;
- synthetic truth;
- expert annotation.

Examples:
- NDVI from HLS is an observed/derived spectral index, not direct biomass.
- ETaDaily from a METRIC-derived product supports product emulation claims, not independent actual-ET validation.
- Synthetic simulator states support recovery under simulator assumptions, not real-world state accuracy.

## 9. Scientific reporting

Every result report includes:
- hypothesis and preregistration timestamp/version;
- dataset and target provenance;
- split and sample counts;
- baseline and model definitions;
- seed count and budgets;
- metrics and uncertainty;
- failure cases and negative results;
- physical diagnostics;
- resource use;
- evidence tier;
- reproducibility level;
- limitations and next falsification experiment.

## 10. Research integrity gates

No result may be called an improvement unless it:
1. beats a relevant baseline on the same evaluation protocol;
2. has uncertainty or repeated-run evidence appropriate to the task;
3. passes leakage and split checks;
4. reports target provenance;
5. includes failure/stratified diagnostics;
6. does not rely on invalid physical assumptions.

No stress detection, causal attribution, independent ET, or cross-region transfer claim may be made without the corresponding evidence.
