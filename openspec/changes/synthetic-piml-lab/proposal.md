# Synthetic Physics-Informed Remote Sensing Research Laboratory

**Status:** proposed; design-only. No application in this proposal is implemented or scientifically validated.
**Target package:** `scratch/synthetic_piml_lab/`
**Relationship to RADIANT:** independent research sandbox. Reuse generic utilities only through explicit, tested interfaces; do not merge the laboratory's simulator assumptions into RADIANT's process model.

## 1. Research objective

Build a self-contained, CPU-first laboratory to test ten PIML/PINN research applications using internally generated synthetic Earth-observation data only. It must not require satellite archives, meteorological APIs, field measurements, annotations, paid data, or network access at experiment runtime.

The scientific question is not whether PINNs always win. It is when physical constraints improve sample efficiency, reconstruction, estimation, adaptation, representation learning, and anomaly detection—and when they introduce bias or optimization difficulty.

**Claim boundary:** synthetic experiments can establish software correctness, controlled mathematical behavior, parameter recovery under stated assumptions, and comparative performance within the simulator. They cannot establish real-world remote-sensing accuracy, sensor fidelity, agronomic validity, or field-level stress detection.

## 2. Architectural boundary

Keep five independently testable layers:

1. **Synthetic Earth Observation Simulator** — hierarchical environment → field → pixel → sensor observations; configurable crops, soils, weather, management, phenology, stress, spatial heterogeneity, sensor effects, clouds, missingness and noise.
2. **Physics Library** — small, independently tested equation modules with explicit units, assumptions, parameter provenance, valid ranges, numerical methods and reference cases.
3. **Ground-Truth Store** — latent states and event masks generated independently from sensor observations. Training APIs must not expose truth tensors; evaluation receives truth through a separate interface.
4. **Experiment Engine** — dataset manifests, deterministic seeds, CPU training, model/baseline registry, split policies, loss ablations, metrics, checkpoints and resource profiling.
5. **Research Dashboard** — a later UI over the same public Python APIs; no scientific logic may live only in GUI callbacks.

Suggested package layout:

- `simulator/`: environment, fields, pixels, phenology, events, observation operators
- `physics/`: RUE, water balance, ET/energy balance, VI relationships, spatial/temporal constraints
- `data/`: schema, truth isolation, manifests, splits
- `models/`: conventional, semi/self-supervised, physics-informed and hybrid baselines
- `experiments/`: ten application adapters and shared runner
- `evaluation/`: metrics, uncertainty, ablations, diagnostics
- `dashboard/`: deferred UI
- `tests/`: unit, property, metamorphic, integration and leakage tests

## 3. Ten application modules

Each application is an independent experiment adapter, not a separate monolithic platform:

1. Physics-informed semi-supervised learning.
2. Physics-informed few-shot adaptation.
3. Physics-based self-supervision.
4. RUE-informed biomass/growth modelling.
5. Phenology-aware anomaly detection.
6. Optical–thermal–SAR multimodal learning.
7. Physics-informed domain transfer.
8. Active learning with a synthetic annotation oracle.
9. Physics-informed evapotranspiration estimation.
10. Physics-informed NDVI trajectory reconstruction.

Each adapter declares: task contract, inputs/targets, allowed label regimes, physical assumptions, baseline set, applicable losses, split policy, metrics, compute budget and claim boundary.

## 4. Simulator and truth requirements

Use a hierarchical generative graph:

- Environment: climate trajectories, soil properties, radiation and weather forcing.
- Field: crop/domain identity, planting window, management and field-level parameters.
- Pixel: spatially varying latent vegetation, soil water, biomass, LAI and stress processes.
- Sensor: reflectance/backscatter/thermal observation operators, acquisition cadence, resolution, noise, bias, cloud QA and missing observations.

The simulator must expose independent random streams for process truth, sensor noise, missingness and train/evaluation sampling. It must preserve latent truth before observation corruption. Ground truth includes continuous states, stress type/severity, phenological phase, event times, and pixel/field anomaly masks.

A split-aware API must make it impossible for training code to access evaluation truth accidentally. Active-learning oracle access is permitted only through an explicit query interface that records queried sample IDs and label budget.

## 5. Physics library contract

Every physical module must include:

- Equations and symbol definitions.
- SI or explicitly declared units and conversions.
- Input/output tensor shapes and semantics.
- Parameter bounds, provenance and uncertainty.
- Assumptions and domain of validity.
- Stable numerical implementation and limiting-case behavior.
- Unit, bounds, sign/monotonicity, conservation/closure, gradient and reference-solution tests where applicable.

Do not promote empirical relationships to universal laws. NDVI/SAVI/EVI–LAI/fPAR links are sensor-, canopy- and domain-dependent observation relationships. RUE is a simplified growth model with assumptions, not a universal crop law. ET must distinguish instantaneous flux/rate from daily depth; energy balance must state sign conventions and closure tolerance.

## 6. Shared experimental protocol

Label regimes: 0%, 1%, 5%, 10%, 25%, 50%, 100%. Zero-label runs are valid only when the objective is genuinely unsupervised/self-supervised or uses known physical constraints without hidden-label access.

Support independent ablations for data, physics, temporal, spatial, sensor-consistency and regularization terms. A disabled loss must contribute exactly zero and be reflected in the run manifest.

Baseline families: analytical physical, classical ML, conventional neural, semi/self-supervised, physics-informed and hybrid physical-neural. Match data access, optimization budget, tuning budget and compute budget across comparisons.

Splits: random (diagnostic only), temporal, spatial/field, crop-domain, environmental-domain and sensor-domain holdouts. Group correlated observations (including same-day multi-sensor views) before splitting. No random split alone may support generalization claims.

Record seed, simulator/version/config hash, model/config, parameter values, loss weights, split IDs, label budget, code revision, software/hardware, runtime, peak memory, checkpoints and metrics. Report multi-seed variation and uncertainty, not only the best seed.

## 7. Ten application-specific evaluation contracts

| Application | Core comparisons | Primary evaluation |
|---|---|---|
| 01 Semi-supervised | supervised, semi-supervised, PINN, hybrid | RMSE/MAE/R², stress AUPRC, label-efficiency curve |
| 02 Few-shot | scratch, transfer, constrained fine-tune, meta-learning | target-domain performance vs 1/5/10/20 labels |
| 03 Self-supervised | masked, temporal, contrastive, physics-informed, hybrid | reconstruction + frozen/low-label downstream task |
| 04 RUE | NN, analytical RUE, PINN, hybrid RUE | biomass/trajectory error, parameter sensitivity |
| 05 Phenology | classical detector, temporal NN, phase-aware model | AUPRC/F1/FPR/detection delay/transition error |
| 06 Multi-sensor | optical, SAR, thermal, early/late fusion, physics fusion | modality ablation and missing-sensor robustness |
| 07 Transfer | fine-tune, domain adaptation, physics transfer | source-to-target gap before/after adaptation |
| 08 Active learning | random, uncertainty, diversity, physics-guided, hybrid | AUPRC vs label budget and labels-to-target |
| 09 ET | analytical, NN, PINN, hybrid | ET error, energy residual, consistency by temporal scale |
| 10 NDVI reconstruction | interpolation, climatology, GRU, TCN, physics/RUE | error by gap ratio, gap length and growth phase |

## 8. Implementation sequence

1. **Foundation:** schemas, independent truth/observation generation, deterministic manifests, split isolation, unit-aware physics interface, CPU smoke.
2. **First vertical slice:** RUE + phenology + NDVI reconstruction using one shared simulator and common baselines/evaluator.
3. **Energy/water branch:** soil-water balance and ET with explicit temporal units and independent reference solutions.
4. **Learning regimes:** semi-supervised, few-shot and self-supervised adapters.
5. **Advanced domains:** multi-sensor, transfer and active learning.
6. **Dashboard:** only after headless experiment APIs and result schemas stabilize.

Keep every application independently runnable. Default configurations must be small enough for a laptop CPU; larger configurations are opt-in.

## 9. Acceptance gates

- Software gate: shape/unit/gradient/numerical/reproducibility/truth-isolation tests pass.
- Synthetic scientific gate: known states/parameters/events can be recovered in controlled identifiable scenarios; robustness and failure cases are reported.
- Real-world gate: explicitly out of scope; requires independent real observations and reference evidence.

The ten-application platform is not complete until each application has a synthetic scenario, a conventional baseline, relevant loss ablations, controllable label budget, reproducible split/manifest, CPU execution and unified result export. Dashboard completion is a separate interface gate.

## 10. Additional research safeguards

- **Independent simulator/model implementations:** avoid an inverse crime. The simulator used to generate evaluation truth should not share the exact discretization, parameterization or observation implementation with the model under test. Include at least one deliberately misspecified simulator family.
- **Identifiability before performance:** test whether each parameter is recoverable from the available synthetic observations; report parameter correlations and freeze/remove non-identifiable parameters.
- **Uncertainty and calibration:** evaluate predictive intervals, calibration and out-of-domain uncertainty; confidence scores must not be presented as calibrated without tests.
- **Metamorphic tests:** verify physically expected responses under controlled perturbations (e.g., more radiation, less water, sensor dropout) without relying only on one expected numeric output.
- **Negative controls:** include shuffled forcing, disabled/incorrect physics, irrelevant constraints and deliberately wrong physical coefficients to reveal when physics hurts.
- **Optimization fairness:** tune baselines and PINMs comparably; report failed runs, convergence and wall-clock cost.
- **Sensor realism tiers:** label sensor operators as idealized, perturbed or externally validated. Sentinel-2-like/Landsat-like/Sentinel-1-like labels do not imply official sensor fidelity without spectral response, geometry, calibration and noise validation.
- **No synthetic-to-real overclaim:** synthetic-to-real transfer is a future hypothesis; no synthetic benchmark result can be described as real-world accuracy.

## 11. Initial non-goals

Do not start with a large dashboard, a giant all-purpose model, a highly detailed crop simulator, GPU dependencies, external API access, or ten independent training stacks. First prove one end-to-end vertical slice and the scientific validity of its evaluation protocol.
