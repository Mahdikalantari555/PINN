# PINN Scientific Laboratory: Architecture and Research Roadmap

**Date:** 2026-12-10  
**Status:** Proposed architecture and execution plan; not an implementation-completion claim.  
**Decision scope:** 32-farm KSC archive, approximately five years of HLS (Landsat/Sentinel-2), Sentinel-1, and weather data. Expansion to the wider 490-farm archive is explicitly out of scope for this phase.

## 1. Research mission

PINN should become a reproducible experimental laboratory for discovering **when, why, and how physical knowledge improves machine learning for remote sensing**.

The project has three coordinated ambitions:

1. Identify the conditions under which physical knowledge improves learning.
2. Develop reusable physical-process components and model interfaces.
3. Build competitive models for remote-sensing reconstruction, forecasting, and latent-state estimation.

The primary scientific priority is **causal attribution of model improvements to specific forms of physical knowledge**, not maximizing a single leaderboard score.

A successful experiment may show that a physical constraint does not help, harms performance, or only helps under a particular data regime. Negative results are first-class research outcomes.

## 2. Scope and non-goals

### In scope

- The existing 32-farm KSC archive and its approved five-year data window.
- HLS optical observations, Sentinel-1 observations where provenance and alignment are verified, and daily weather forcing.
- CPU-first experiments with small and medium models.
- Reconstruction, forward forecasting, physical-state estimation, and later stress-detection research.
- Controlled synthetic experiments as a separate validation environment.
- Reproducible experiment tracking, statistical comparison, and scientific diagnostics.

### Out of scope for this phase

- Expansion to 490 farms.
- A full production GUI before the benchmark and experiment contracts stabilize.
- Claims of operational stress detection without independent labels or defensible validation scenarios.
- Treating synthetic performance as evidence of real-world performance.
- Treating METRIC-derived ET targets as independent measurements of actual ET.
- Replacing all existing implementations before auditing and reproducing them.

## 3. Core scientific design principle

Separate three concerns:

- **Physical process:** what equations and state transitions describe the system?
- **Learning architecture:** how are observations and temporal dependencies represented?
- **Physics integration method:** how does physical knowledge enter learning or inference?

No model architecture should own the physics engine. RADIANT is one potential consumer of shared components, not the foundation on which the entire laboratory depends.

## 4. Target architecture

The laboratory is organized into five layers.

### 4.1 Data and scientific provenance layer

Responsibilities:

- Read-only adapters for HLS, Sentinel-1, and weather data.
- Explicit sensor, acquisition, spatial-grid, and temporal provenance.
- Units, scaling, QA masks, missingness, and validity metadata.
- Immutable dataset manifests and content hashes.
- Farm geometry and spatial-block definitions.
- Reproducible feature and target construction.

Data adapters must fail closed when required provenance, units, masks, or alignment metadata are absent. They must not silently infer sensor geometry, convert invalid values, or treat missing observations as valid measurements.

### 4.2 Physics Engine

A model-agnostic library of deterministic process kernels and observation operators.

| Module | Main processes | Initial priority |
|---|---|---|
| Radiation | PAR, fAPAR, APAR | P0 |
| Thermal | GDD and temperature response | P0 |
| Growth | RUE and biomass dynamics | P0 |
| Water | Root-zone balance and water limitation | P1 |
| Phenology | Emergence, development, senescence, harvest/reset | P1 |
| Observation | Canopy/index observation operators | P1 |
| Energy | ET-related processes and energy balance | P2 |
| SAR | Water Cloud Model and SAR observation operator | P2 |

P0/P1/P2 indicate implementation order, not scientific validation status.

Reuse and audit existing implementations before introducing duplicates, especially:

- `scratch/pissm_growth_core.py`
- `scratch/water_balance.py`
- Existing ET and NDVI experiment code
- Existing Torch process equations in `scratch/train_real_pinn.py`

Each process module must declare:

- Input and output names.
- Physical units and expected ranges.
- Validity and missing-data behavior.
- Parameter definitions and admissible bounds.
- Assumptions and calibration status.
- Uncertainty or an explicit statement that uncertainty is not yet represented.
- Diagnostics and conservation/consistency checks where applicable.

The reference implementation should remain lightweight and deterministic. NumPy can serve as the reference backend, with optional PyTorch implementations for differentiable experiments. Do not require every physics module to import PyTorch.

For each differentiable kernel, test NumPy/PyTorch numerical parity and verify gradients independently.

### 4.3 Model Laboratory

Architectures should implement common interfaces and consume standardized observations, forcing, process modules, and objectives.

Initial architecture families:

- Persistence and calendar/statistical baselines.
- MLP.
- GRU.
- State-space models (SSM).
- Transformer only when justified by the experiment.
- Hybrid process models.
- RADIANT as an advanced physical-state-estimation candidate.

Do not implement every architecture-method combination immediately. Begin with a small matched benchmark and extend only when the scientific question requires it.

### 4.4 Experiment and evaluation engine

Responsibilities:

- Experiment configuration and schema validation.
- Dataset/split selection.
- Model and physics-method composition.
- Seed and resource-budget control.
- Training, checkpointing, and failure recovery.
- Metric calculation at the observation level.
- Statistical comparison and uncertainty estimation.
- Artifact and provenance tracking.

The runner must be independent of any GUI. A CLI/API experiment must be executable headlessly on CPU.

### 4.5 Research Control Center / GUI

The future GUI may provide:

1. Experiment Designer.
2. Live Run Monitor.
3. Model and Ablation Comparison.
4. Physics Inspector.
5. Result and artifact browser.

The GUI is deferred until the underlying experiment schema, runner, and result format are stable. A lightweight desktop interface such as PySide6 may be evaluated later; GUI technology must not leak into the scientific core.

## 5. Physics integration taxonomy

The laboratory must distinguish at least four methods of incorporating physical knowledge.

### A. Physics-informed features

Derive physically meaningful predictors (e.g., GDD, APAR, ET0, VPD, water-balance estimates) and provide them to a data-driven model.

Question: does physical feature construction improve learning over optical/weather inputs alone?

### B. Physics-informed objectives

Add physically motivated residuals, constraints, or regularizers to the data objective.

Question: do physical constraints improve generalization, plausibility, or data efficiency?

Loss terms must be dimensionally and statistically justified. Report each component separately and test sensitivity to its weighting. Avoid unconstrained trainable weights that can trivially suppress a physical penalty.

### C. Hybrid differentiable process models

Use a neural network to infer selected parameters, states, or residual corrections while a differentiable process model advances the system.

Question: does an explicit process transition improve prediction or state estimation?

The process model must be independently tested; a differentiable implementation is not automatically a valid physical model.

### D. Physics-informed data assimilation

Use irregular observations to update latent physical states over time, rather than only encoding the complete sequence into a single initial-state estimate.

Question: can sequential observation updates improve state reconstruction and forecasting under sparse or irregular observations?

These methods may be combined, but every experiment must identify which integration method changed.

## 6. Research experiment families

### Family 1 — Physical contribution (highest priority)

Determine whether physical knowledge provides measurable value.

- Compare data-only, physics-feature, physics-loss, and hybrid-process approaches.
- Remove one physical process at a time.
- Vary the amount of training data (initial targets: 10%, 25%, 50%, 100%).
- Compare multiple seeds under identical splits and budgets.
- Report conditions where physics helps, has no effect, or harms performance.

### Family 2 — Physical consistency

Determine whether learned behavior respects process assumptions.

- Process residuals and constraint violations.
- State and parameter bounds.
- Water and biomass trajectory plausibility.
- Behavior under controlled forcing perturbations.
- Out-of-distribution forcing and missing-observation tests.

A low physics loss alone is not proof of physical validity.

### Family 3 — Temporal dynamics

Compare temporal representations and observation schedules.

- GRU versus SSM and justified alternatives.
- Forward forecasting at 15-, 30-, and 60-day horizons where data support the protocol.
- Reconstruction of deliberately withheld observations.
- Sensitivity to irregular acquisition intervals.
- Error stratified by phenological phase.

Two-sided interpolation/reconstruction must never be reported as forward forecasting.

### Family 4 — Generalization

Evaluate transfer under increasingly demanding splits.

- Temporal holdout.
- Farm holdout.
- Joint farm-temporal holdout.
- Weather-regime holdout when sample size supports it.

The 32 farms belong to one operational estate. Farm holdout is useful internal transfer evidence, but it is not independent geographic validation across regions or crop systems.

### Family 5 — Scientific discovery

Investigate what the models reveal about physical processes.

- Parameter identifiability and parameter correlations.
- Sensitivity and uncertainty propagation.
- Confounding between process parameters and observation operators.
- Conditions where physical constraints fail.
- Candidate hypotheses linking weather, phenology, canopy response, and water limitation.

Do not interpret latent variables as measured physical quantities without independent validation.

## 7. Initial benchmark tasks

Start with observable targets and tasks whose evaluation can be made defensible.

1. **NDVI reconstruction:** reconstruct intentionally withheld observations. Clearly distinguish interpolation from causal/forward prediction.
2. **NDVI forward forecasting:** use only information available before the forecast origin. Evaluate fixed horizons.
3. **ETaDaily emulation:** reproduce the existing METRIC-derived target experiment. Describe it as emulation of a model-derived product, not independent actual ET validation.
4. **Physical-state estimation:** evaluate states only where independent observations, validated synthetic truth, or defensible proxy evidence exists.
5. **Stress detection:** defer as a primary real-data claim until independent labels or a carefully specified validation design are available.

Reproduce existing baselines and their original protocols before changing model architecture or adding new physical modules. Historical scores from different scripts or splits must not be combined into one comparison table.

## 8. Evaluation and statistical protocol

### 8.1 Split integrity

Use explicit, immutable split manifests.

- Temporal holdout tests future prediction.
- Farm holdout tests transfer to unseen farms within the same estate.
- Joint holdout tests combined spatial and temporal transfer.
- Random pixel splits alone are insufficient for claims of spatial generalization.
- Fit normalization, calibration, thresholds, and learned preprocessing on training data only.
- Any target-derived feature must be audited for leakage.

The split must match the intended deployment question and be fixed before model comparison.

### 8.2 Metrics

For continuous targets:

- MAE, RMSE, and R².
- Skill relative to persistence and appropriate climatological baselines.
- Horizon-specific and phenology-stratified errors.

For physical behavior:

- Constraint violation rate and magnitude.
- State-bound violations.
- Process residual diagnostics.
- Parameter sensitivity and identifiability diagnostics.

For uncertainty:

- Interval coverage and width.
- Calibration diagnostics.
- Paired bootstrap confidence intervals where appropriate.

For computational feasibility:

- Wall-clock training and inference time.
- Peak RAM.
- Parameter count.
- Number of trainable parameters and experiment budget.

For anomaly/stress tasks, use event-aware metrics and precision-recall analysis only after defining valid labels, event windows, and false-alarm costs.

### 8.3 Attribution of physical contribution

For metrics where lower is better, define:

[
Delta_{mathrm{physics}}
=
S_{mathrm{baseline}}-S_{mathrm{physics}}
]

Positive values indicate improvement. Report paired uncertainty intervals and per-farm results, not only pooled means.

A physical method should not be declared superior from a single seed, a cherry-picked subset, or a comparison with unequal training budgets.

## 9. Synthetic and real-data evidence boundaries

Maintain two separate experimental tracks.

**Synthetic track**

- Controlled latent truth and process perturbations.
- Known event times and state values.
- Tests of identifiability, robustness, and failure modes.
- Explicit simulator documentation and parameter provenance.

**Real-data track**

- Verified archive and forcing provenance.
- Sensor-specific QA and geometry.
- Locked spatial/temporal splits.
- Comparison against strong, task-appropriate baselines.
- Clear distinction between observed targets, proxy labels, and model-derived products.

Synthetic success is evidence that a method works under the simulator assumptions; it is not evidence of real-world remote-sensing performance. Simulator misspecification must be investigated.

## 10. RADIANT integration and audit gate

RADIANT remains an advanced candidate, not the default model for all tasks.

Before any performance claim or broad training run, audit and resolve the following issues already identified during source inspection:

1. **Sequential assimilation:** the current encode-then-rollout design is closer to amortized initial-state estimation than sequential observation assimilation. Implement observation updates only if the research question requires them.
2. **SAR fusion:** verify that actual VV/VH observations enter the intended inference path; a SAR loss alone does not establish encoder-level sensor fusion.
3. **Physical units and constraints:** audit biomass-to-LAI conversion and enforce physically ordered soil-water parameters (e.g., wilting point below field capacity).
4. **Event transitions:** ensure harvest/canopy-removal transitions consistently update living biomass and residue states.
5. **Configuration integrity:** remove or wire configuration parameters that currently do not affect computation.
6. **Observation geometry:** correct day-of-year and solar/view/relative-azimuth calculations; obtain sensor geometry and spectral response metadata before making PROSAIL-based claims.
7. **Evaluation integrity:** apply group filters to actual evaluation samples, compute metrics over individual observations, and verify state indices against the declared state schema.
8. **Independent validation:** validate the simulator, observation operators, gradients, and data adapter contracts before training on the operational archive.

These are audit findings to verify against the current source before implementation; this document does not claim that they have been fixed.

## 11. Implementation roadmap and gates

### Phase 0 — Scientific audit and benchmark lock

- Audit current RADIANT and Physics Engine code.
- Reproduce the strongest existing NDVI and ETaDaily baselines with their original protocols.
- Verify archive, weather, sensor, and target provenance.
- Define immutable split manifests.
- Define common module and experiment contracts.

**Exit gate:** baseline runs are reproducible, split integrity is tested, and unresolved data/provenance limitations are documented.

### Phase 1 — Minimal Physics Engine

Implement and validate Radiation, Thermal, and Growth kernels by reusing existing code.

- Explicit units, ranges, validity, and assumptions.
- NumPy reference implementation.
- PyTorch differentiable implementation where required.
- Numerical parity and gradient tests.
- Process-level physical sanity tests.

**Exit gate:** kernels pass independent tests and their calibration/validation status is explicit.

### Phase 2 — Matched experimental benchmark

- Persistence and calendar baselines.
- MLP and GRU data-only baselines.
- Physics-informed feature variants.
- Physics-informed loss variants.
- Hybrid process variant.
- Matched splits, seeds, and resource budgets.

**Exit gate:** complete per-observation metrics, paired comparisons, and ablations are available.

### Phase 3 — Advanced methods

- Add SSM and evaluate RADIANT.
- Add water and phenology processes.
- Explore uncertainty and sequential data assimilation.
- Add SAR only after its observation path and provenance are verified.

**Exit gate:** each advanced method has a clearly stated research question and beats or meaningfully complements a matched baseline.

### Phase 4 — Scientific analysis

- Identifiability and sensitivity analysis.
- Cross-farm and temporal transfer analysis.
- Failure-case analysis.
- Uncertainty and robustness assessment.
- Formulate hypotheses for confirmatory experiments.

**Exit gate:** claims are supported by reproducible evidence and limitations are explicit.

### Phase 5 — GUI and publication packaging

- Build the GUI over the stable experiment API.
- Add experiment browsing, monitoring, comparison, and physics diagnostics.
- Produce publication-quality figures and tables.
- Run confirmatory experiments and document artifacts.

**Exit gate:** the workflow can be independently reproduced from manifests and documented commands.

## 12. Experiment record contract

Every run must record at least:

- Unique experiment and run identifiers.
- Git commit and dirty-worktree status.
- Configuration and configuration hash.
- Dataset manifest and source hashes.
- Split manifest and split hash.
- Target definition and provenance.
- Model architecture and physics integration method.
- Physics modules and parameter values/bounds.
- Random seed and deterministic settings.
- Software environment and hardware.
- Training budget, duration, and peak memory.
- Checkpoints and prediction-level outputs.
- Metrics, uncertainty estimates, diagnostics, and failure reason.

A run without enough provenance to reproduce its data, split, and configuration must not support a scientific claim.

## 13. Immediate next pull request

**PR #8 — Scientific Laboratory Foundation**

Recommended scope:

1. Audit and fix verified RADIANT implementation defects without claiming predictive performance.
2. Define shared typed contracts for Physics Engine modules, including units, validity masks, and uncertainty metadata.
3. Implement and verify NumPy/PyTorch parity for Radiation and Growth kernels, including gradient checks.
4. Add an experiment registry, configuration validation, run manifest, source/data hashes, seeds, and artifact tracking.
5. Establish the NDVI benchmark with persistence, calendar, and existing strong baselines under locked temporal and farm-level splits.
6. Add tests for leakage prevention, split integrity, reproducibility, and metric correctness.

Explicitly exclude a new large architecture, full GUI, 490-farm expansion, broad RADIANT training, and real-data stress-detection claims.

### Acceptance criteria

- Baselines run on identical, versioned splits.
- Evaluation metrics are computed from per-observation predictions, not aggregate scalars.
- Source, data, target, and split provenance are recorded.
- NumPy/PyTorch process parity and gradient checks pass for the initial kernels.
- A clean CPU run can be reproduced from its manifest.
- Known limitations and failed tests are visible rather than silently skipped.

## 14. Research decision rule

The laboratory should optimize for **reliable knowledge**, not the number of architectures or experiments.

For every proposed experiment, ask:

1. What specific scientific hypothesis is being tested?
2. What is the strongest appropriate baseline?
3. What is the one controlled factor being changed?
4. What evidence would falsify the hypothesis?
5. What data, split, and independent validation support the claim?
6. What result would justify the next experiment?

If these questions cannot be answered, the experiment is not ready to run.

---

**Final research principle:** PINN is a model-agnostic laboratory for testing the contribution of physical knowledge to learning in remote sensing. The Physics Engine, model families, and experiment system must remain modular, independently testable, and reproducible. The first milestone is not a new state-of-the-art model; it is a trustworthy benchmark that can tell us when physics helps, when it does not, and why.
