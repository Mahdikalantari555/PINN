# Independent synthetic crop-growth experiments

**Purpose:** stress-test temporal estimators under controlled, reproducible crop and sensor simulations. This is isolated from real-data pipelines and cannot establish real-world crop-stress accuracy.

## Repository audit and implementation plan

Built against current checkout `d084be3` (shallow clone; predecessor diffs are unavailable). Reused repository concepts but not model code as a synthetic generator:

- `scratch/pissm_growth_core.py`: trusted as an equation/reference library, **not called by the simulator**.
- `scratch/train_real_pinn.py`: current causal GRU + normalized canopy-growth ODE; F1–F5 engineering fixes are recorded in `Research/36_F1F5_Retrain_Assessment_FA.md`, but prediction skill is not demonstrated.
- `scratch/pissm_full.py`: state-space candidate retained for reference; owner G2 decision in `Research/23_` did not admit it.
- `scratch/audit/`: static auditor and runtime contracts; global audit still reports the separate residual-model dead-physics HIGH finding.
- `Research/25_`, `35_`, `36_`, `37_`, `38_` and `ARCHITECTURE.md`: source for growth-state scope, validation ceiling, current model ceiling L1, and opportunity mapping.

Implementation plan: (1) independent daily biomass + soil bucket simulator; (2) noisy asynchronous HLS/S1-like observations with separate ground-truth arrays; (3) common causal interface for AGDD, persistence/interpolation, Kalman local trend, GRU and physics-regularized GRU; (4) disjoint synthetic farm/parameter splits and configurable ablations; (5) CPU run, plots, report and tests. No changes to real-data readers or model scripts.

## Simulator

State evolution is based on biomass in g dry matter m⁻² and available root-zone water:

```text
APAR = shortwave_radiation × 0.48 × (1 − exp(−k × LAI))
M[t+1] = clip(M[t] + RUE × APAR × fT × fW × fHeat × fOther × sink − senescence × M[t])
W[t+1] = clip(W[t] + (rain + latent_irrigation − ET_demand) / root_capacity, 0, 1)
B = M / farm_capacity
```

This differs from the normalized-B state equation in `train_real_pinn.py` and calls no existing model equation. The simulator randomizes farm capacity, RUE, soil-water capacity, temperature response, sensor bias, and observation noise. Scenarios include normal, short/persistent water limitation, heat, combined limitation, harvest/reset, natural senescence, and test-only novel suppression. Stress, reset, phenology and recovery labels live only in `ground_truth.npz`; the model's input object contains weather, observations and quality masks.

Sensor channels: L30/S30 NDVI, L30 NDMI, an OPTRAM-like S30 moisture proxy, Sentinel-1 VV/VH-like features, and relative BT-like values. Revisit dates differ by sensor; clouds/missing bands and noise are explicit. The thermal feature is **relative BT-like data, not LST or CWSI**. OPTRAM-like and SAR channels are optional synthetic inputs, not truth.

## Models and protocol

- AGDD curve: pooled training-only AGDD-to-optical-proxy curve; no extracted crop-cycle boundary.
- Persistence: causal last observed optical proxy.
- Interpolation: two-sided, noncausal reconstruction reference; not used for online alerts.
- SSM: local-linear-trend Kalman filter; scores the forecast innovation before current observation update.
- GRU: one causal GRU (20 hidden units) predicting latent relative canopy from weather and previous observations; no event/stress labels.
- Hybrid: same GRU plus a latent fW head supervised only by the current synthetic OPTRAM-like observation proxy (not latent water truth), and a robust RUE/APAR/GDD transition residual. `lambda_phys=0` is the matched physics-loss ablation. The loss is robust to, but does not exempt, reset jumps.

The GRU trains on a configurable sparse fraction of latent canopy labels; the simulator supplies dense validation/test truth only for synthetic model selection and evaluation. Alert score is positive forecast-minus-observed optical proxy residual, with threshold calibrated from validation normal/senescence/harvest controls. This threshold calibration uses simulator control knowledge and is optimistic relative to field deployment.

## Commands (from repo root)

```bash
# Generate a split; inputs and truth are separate files.
.venv/bin/python scratch/synthetic_experiment.py generate \
  --output-dir scratch/results/synthetic_experiments/generated/train \
  --split train --farms 8 --days 180 --seed 42

# Complete small experiment, including a feature-ablation suite.
.venv/bin/python scratch/synthetic_experiment.py run \
  --output-dir scratch/results/synthetic_experiments/demo \
  --seed 42 --train-farms 28 --val-farms 8 --test-farms 18 \
  --days 210 --epochs 18 --label-fraction 0.12 --ablation-suite

# Compare already completed runs.
.venv/bin/python scratch/synthetic_experiment.py compare \
  scratch/results/synthetic_experiments/demo another/run \
  --output scratch/results/synthetic_experiments/comparison.md
```

`run` also accepts `--cloud-probability`, `--interval-scale`, `--feature-ablation` (`full`, `no_weather`, `no_moisture`, `no_thermal`, `optical_only`). `--ablation-suite` trains same-sized GRUs under the four input ablations. Change `--label-fraction`, farm counts, sensor interval and cloud probability to test label efficiency, training size and observation frequency.

## Results from the checked-in demonstration configuration

Command recorded below, seed 42, 21/7/16 train/validation/test farms, 180 days, 10% sparse canopy labels, 16-epoch cap and feature-ablation suite; the final CPU run took about 12 s. These are results from this **synthetic simulator only** (2,880 test farm-days):

| Model | Canopy MAE | RMSE | R² | Synthetic event recall | Water-limitation MAE |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.056 | 0.083 | 0.864 | 0.308 | — |
| Local-trend SSM | 0.066 | 0.098 | 0.808 | 0.385 | — |
| GRU | 0.137 | 0.171 | 0.417 | 0.000 | 0.121 |
| Hybrid physics | 0.234 | 0.264 | −0.387 | 0.000 | 0.374 |

At the validation-control threshold, GRU and hybrid both had zero precision/recall/F1 on the scored test optical acquisitions (AUPRC 0.046 and 0.039 respectively); SSM event recall was also paired with a 1.0 harvest false-alarm rate. Thus this run does **not** demonstrate useful stress detection, and the hybrid residual harmed growth reconstruction relative to the simpler baselines. GRU input-ablation MAEs were 0.132 (no weather), 0.138 (no moisture), 0.141 (no thermal), and 0.146 (optical-only). The machine-readable results and scenario-level estimates are in `metrics.json` and `generalization.json` under the demo output. Scenario results cover only two test farms per scenario and are descriptive, not inferential.

The manifest stores the Git `HEAD`, whether the worktree was dirty, and SHA-256 fingerprints for the runner and model/simulator source files. A dirty worktree does not identify a Git commit containing the experiment; use those hashes to identify the exact executed source alongside the configuration and seed.

## Outputs

Each run writes its config and manifest, separate per-split input/ground-truth NPZs, best validation checkpoints, training curves/logs, metrics, scenario breakdown, predictions, two plots and a research-oriented report. Generated outputs live under git-ignored `scratch/results/synthetic_experiments/`; do not mix them with real observations.

## Limits

The synthetic equations and parameter ranges are interpretable stress-test assumptions, not calibrated sugarcane parameters. Synthetic validation does not demonstrate real-world growth or stress accuracy. Harvest, senescence and water limitation can be spectrally confounded; event false alarms are reported separately. Absolute biomass/yield, soil moisture, LST, CWSI, or causal stress diagnosis are not established by this pipeline. Real-data evaluation needs a separately approved protocol and independent evidence.
