# Design — RADIANT v2

## 1. Architectural principle

RADIANT v2 is a **hybrid asynchronous state-space estimator** with a modular process model and explicit sensor observation models. It is not a single monolithic neural network and does not assume that one encoder or one physics coupling strategy wins for every task.

The implementation remains isolated in `scratch/experimental_wcfm/radiant/`. Prefer a versioned v2 module/config or explicit adapter over destructive replacement of v0.1. Preserve old checkpoints, configs, metrics, and status reports as historical evidence.

## 2. Data contract and adapters

### 2.1 Dataset profile

Use the current HLS archive as the initial profile:
- 32 KSC farms; approximately 2020–2025.
- HLS L30 and S30 acquisitions remain distinct tokens with scene IDs, exact acquisition dates, band names, QA, reflectance scaling, and source provenance.
- Current known local Stage-0 path is recorded in `AGENTS.md`; resolve it through an environment/profile setting, never hard-code it in model code.
- Stage-1 weather is optional until the local source manifest, date coverage, variable units, spatial assignment, and hashes pass validation.
- Stage-2 Sentinel-1 is optional until a separate manifest verifies VV/VH, linear-power/dB semantics, orbit/pass, incidence angle, acquisition time, and grid alignment.
- The 490-farm METRIC archive and all METRIC-derived products remain outside this RADIANT data profile.

### 2.2 Observation representation

Every acquisition token includes:
`(timestamp, sensor_id, values, per-channel mask, QA, scene_id, geometry, source_hash)`.

Use actual acquisition timestamps and elapsed days. Same-day L30/S30 are paired/related observations, not independent samples for split or scoring. Nodata is absent; cloud/shadow remain masked/contaminated observations when the experiment requires them. Never convert missing channels into physical zero.

### 2.3 Forcing

Daily process forcing is separate from satellite tokens. Each variable carries units, source, issue time (for forecast forcing), validity mask, and provenance. Missing values block only the dependent process branch or task; do not silently impute them. A true forecast may use only weather forecasts available at its forecast origin, not future reanalysis.

## 3. State and parameter design

Start from the smallest state vector that can explain the selected observable task. Candidate state variables:
- Green canopy amount / biomass-like latent state.
- Canopy pigment/optical state only if observation sensitivity supports it.
- Canopy water proxy only if the optical/SAR observation model can constrain it.
- Root-zone water only when the water-balance forcing and independent identifiability tests justify it.
- Senescent/residue fraction only when the observation operator and event semantics support it.

For every state, document physical unit, support, bounds, initialization, process equation, observation sensitivity, and identifiability. Do not call a latent variable measured biomass, LAI, or soil water. LAI may be a derived transform with explicit SLA uncertainty, not a direct observation.

Parameterization:
- Separate global/shared parameters, farm-level random effects, and pixel-level states.
- Use partial pooling only when the grouping structure and sample size justify it.
- Constrain ordered parameters by construction (e.g. `theta_fc = theta_wp + positive_gap`) rather than independent sigmoid heads.
- Estimate only parameters that are identifiable under the available observation model. Fix or tie the rest to sourced priors and report combinations.
- Use sensitivity/profile-likelihood or posterior-correlation diagnostics on independent twin draws.

## 4. Process model and observation update

Separate three operations:

1. **Daily process propagation**: `x[d+1] = F(x[d], u[d], theta, event[d])`. Daily time step and all fluxes have explicit units. Use a validated integration scheme and account for every source/sink/boundary flux.
2. **Acquisition-time observation likelihood**: `y[k] ~ p(y | H_sensor(x[t_k], geometry[k], sensor_parameters), QA[k])`. It is evaluated only at actual acquisition times.
3. **Observation update/inference**: an explicit filter/smoother update of the state posterior. Compare one-shot amortized inference against sequential updates; do not call a pooled encoder a full data-assimilation system unless it actually updates the posterior at observation times.

Implement separate modes:
- `smooth_reconstruction`: retrospective; may use observations before and after a target gap.
- `causal_nowcast`: only observations available at cutoff; prove invariance to later observations.
- `true_forecast`: free-running future state propagation; no future satellite observations and only forecast forcing with recorded issue time.
- `forecast_proxy`: explicitly labelled when only reanalysis/perturbed forcing is available.

## 5. Sensor observation models

### 5.1 Optical

Use sensor-specific band definitions and official HLS spectral response functions where available. PROSAIL reference + emulator is a candidate observation operator. The emulator must pass disjoint oracle accuracy and gradient tests before it contributes gradients to RADIANT training.

HLS has a small number of broad bands. Do not freely estimate all PROSAIL leaf/canopy parameters. Use a reduced/structured parameterization, informative sourced priors, and identifiability tests. If the RTM route is not valid, retain data-only reconstruction as a baseline and mark physical optical coupling blocked; do not label a learned MLP decoder as PROSAIL.

### 5.2 Sentinel-1

Use a distinct modality encoder that receives actual VV/VH values, masks, orbit/angle metadata, and time. A sensor embedding alone is not S1 fusion. WCM is an observation model, not a generic latent state constraint; validate it in linear power, check zero-canopy/soil-only limits, and quantify sensitivity to incidence angle and soil terms. Keep S1 disabled when Stage-2 inputs are absent or unverified.

### 5.3 Thermal

Disabled by default. HLS `lwir11` is TOA brightness temperature in this project, not LST. No thermal/energy-balance/CWSI route may be enabled without a validated corrected surface-temperature and meteorological contract.

## 6. Model candidates

Benchmark rather than assume:
- GRU/GRU-D encoder.
- TCN or compact state-space model (SSM).
- Small Transformer encoder.
- Hierarchical state-space inference with observation-time updates.
- Physics-only process + observation model.
- Capacity-matched data-only and physics-guided variants.

Use modality-specific encoders and a small fusion layer. Keep parameter count, sequence length, batch size, and CPU threads configurable. Default target is <=250k trainable parameters unless a preregistered comparison demonstrates that more capacity is needed and CPU budgets permit it.

## 7. Physics-ML coupling arms

Run controlled arms:
A. Data-only.
B. Physics-derived features/priors.
C. Physics-informed objective (with each term independently switchable).
D. Differentiable process model with learned initial state/parameters.
E. Observation-time assimilation/filtering.
F. Hybrid process + assimilation + bounded discrepancy.

Each arm must share the same target rows, masks, splits, seed policy, optimizer budget, and evaluation harness. The physical contribution is measured by paired differences and uncertainty intervals. No unconstrained residual may cancel the process model.

## 8. Learning and uncertainty

Primary real-data training is self-supervised/weakly supervised against withheld observed optical/SAR acquisitions, not against latent biomass or unverified proxy targets. Use:
- Masked observation likelihood with per-band QA/validity masks.
- Robust heteroscedastic or Student-t observation noise only after checking calibration.
- Weak-constraint process residual, with explicit physical scale and independently validated weighting.
- Priors/regularization on identifiable parameter groups.
- Sparse event prior and bounded model-discrepancy penalty, independently ablated.
- Separate masked-future objective only for the correct forecast task.

Uncertainty must distinguish observation noise, forcing uncertainty, parameter uncertainty, process discrepancy, and emulator uncertainty. Report calibration/coverage and failure slices, not only point error.

## 9. Training and evaluation protocol

- Dataset: owner-local verified 32-farm HLS archive; no silent archive substitution.
- Initial temporal split candidate: 2020–2023 train, 2024 validation, 2025 locked test, plus a predeclared spatial field block and embargo. Exact IDs/rows are frozen only after owner review and authorization.
- Same-day multi-sensor observations are kept together for split/paired scoring.
- Baselines: persistence, calendar interpolation, small data-only models, and current strongest task baseline in the same harness.
- At least three seeds for the final candidate and strongest baseline; paired cluster bootstrap at the farm/block/time unit appropriate to the split.
- Metrics: reflectance/index MAE/RMSE/R², skill vs baseline, negative log likelihood, calibration/coverage, per-farm and phenology-stratified error, missingness/cloud slices, parameter identifiability, runtime, peak RAM.
- Preserve prediction-level rows; never reduce the evaluation to a scalar average before metrics or subgroup diagnostics.
- The 32 farms are one contiguous estate. Report within-estate validation, not geographic transfer.

## 10. CPU and artifact policy

Owner machine profile in `AGENTS.md` is CPU-only. Use chunked Zarr reads, bounded pixels/windows, one BLAS thread by default, configurable workers, deterministic seeds, and early stopping. Do not materialize the full farm × pixel × day × sensor tensor in RAM.

Every run must write outside tracked source directories to an ignored/configurable run root:
- resolved config and config hash;
- git SHA and dirty status;
- data/source hashes and adapter version;
- split manifest hash and authorization record;
- seed, environment, CPU/thread/RAM settings;
- per-epoch train/validation objective components;
- checkpoint and prediction-level Parquet;
- baseline comparison, uncertainty intervals, error slices;
- report with claim level, blockers, and skipped checks.

## 11. Gate semantics

- G1 owner authorization is limited to the exact scope in `Research/20_G1_Authorization_2026-12-07.md`; it is not blanket RADIANT training permission.
- The prior PISSM-Full G2 rejection is not automatically a RADIANT result. RADIANT must pass its own synthetic feasibility/identifiability and physics gates.
- G3 remains forbidden for production promotion unless a separate owner decision changes it. This change may specify isolated experimental code, but real-data training/evaluation requires a RADIANT-specific owner authorization after R0–R4 and independent review.
- A task marked `BLOCKED` is not complete. Do not mark training complete from code presence, synthetic smoke, or a mocked decoder.
