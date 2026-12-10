# 01 — Vision, Scope, and Scientific Principles

## 1. Vision

Build a reusable Research Platform for Physics-Informed Remote Sensing that supports a progression from data inspection to predictive modeling, physical-state inference, scientific discovery, and decision-support simulation.

The platform must support questions such as:

- Can NDVI be reconstructed at intentionally withheld acquisition dates?
- Can future vegetation-index trajectories be forecast without future observations leaking into inputs?
- Does RUE-informed learning improve predictions over matched data-only baselines?
- Which physical terms help under sparse observations?
- Does Sentinel-1 add information after controlling for acquisition timing, data quality, and model capacity?
- Can a latent state be estimated uniquely from the available observations?
- Under which forcing regimes does a process model fail?
- Can a candidate relationship be discovered and independently tested?
- Can the platform simulate plausible crop responses to weather or management scenarios?

The goal is not to force all tasks into one universal neural network. The goal is a universal **framework** that makes task-specific models and scientific comparisons reusable.

## 2. Three product workspaces

### 2.1 Experiment Lab

A scientist should be able to compose a run from independently registered components:

- Dataset and data profile.
- Task and target definition.
- Input channels and temporal context.
- Model architecture and parameterization.
- Physical process modules and integration strategy.
- Objective/loss composition.
- Optimizer and training budget.
- Evaluation protocol and split manifest.
- Seed, compute constraints, and output policy.

The same specification should be runnable through CLI, API, or GUI.

### 2.2 Scientific Discovery

This workspace is for inference about relationships and mechanisms, not only prediction:

- Parameter estimation and calibration.
- Sensitivity and uncertainty propagation.
- Identifiability and equifinality analysis.
- Symbolic regression / equation search.
- Hypothesis registration and falsification criteria.
- Controlled perturbation and counterfactual simulation.
- Evidence ledger with provenance and limitations.

A discovered equation is a candidate hypothesis until it survives held-out testing, dimensional analysis, stability checks, and comparison with simpler alternatives.

### 2.3 Agricultural Digital Twin

The digital twin is an evidence-aware process representation of a farm, field, or pixel through time:

- State reconstruction from irregular observations.
- Daily or sub-daily process rollout when forcing supports it.
- Forecasting with explicit forecast origin and horizon.
- Scenario simulation under modified weather or management inputs.
- Spatial aggregation and map generation.
- Uncertainty propagation and state observability diagnostics.

The twin must expose uncertainty and unsupported states. It must not imply that every latent state is directly observed.

## 3. Scientific priority

The first research priority is **attribution of the contribution of physical knowledge**.

For each claimed improvement, determine:

1. Which physical knowledge was introduced?
2. Through which pathway did it enter the learning system?
3. What was held constant?
4. Which baseline is appropriate?
5. Does the effect persist across seeds, farms, time periods, and data regimes?
6. Does the model remain physically plausible?
7. Can the effect be explained, or is it an incidental optimization benefit?

A more complex model is not automatically a better scientific result. A negative result is valuable if the experiment is controlled and reproducible.

## 4. Framework versus model

**Universal Framework ≠ Universal Model.**

A shared platform should support task-specific models:

- NDVI gap filling may favor interpolation-aware temporal models.
- Forward forecasting requires causal temporal inputs and horizon-aware evaluation.
- ET estimation requires energy/water-process reasoning and careful target provenance.
- Growth-state estimation requires a process model and observability analysis.
- Anomaly detection requires phase-aware normality definitions and event-aware evaluation.

The framework unifies data contracts, physics components, experiment definitions, evaluation, and provenance—not necessarily the network architecture or loss.

## 5. Evidence tiers

Every scientific claim should carry an evidence tier:

| Tier | Evidence | Permitted claim |
|---|---|---|
| E0 | Code exists or unit tests pass | Implementation behavior only |
| E1 | Synthetic controlled experiment | Works under stated simulator assumptions |
| E2 | Real archive, proxy or derived target | Performance against that target/proxy |
| E3 | Independent reference data or defensible external validation | Validated against that independent reference |
| E4 | External region/season/system replication | Transfer evidence within the tested domain |

Do not promote claims between tiers without new evidence. For example, emulating a METRIC-derived ET product is not independent validation of actual ET.

## 6. Scope and constraints

### Initial scope

- Current 32-farm KSC archive.
- Approximately five years of data, subject to verified archive inventory.
- HLS L30 and S30, Sentinel-1, weather, farm boundaries, and available reference products.
- CPU-first development and modest experiment budgets.
- Reuse of existing PINN scripts, physics kernels, and RADIANT scaffold after audit.

### Explicit non-goals for the first milestone

- Rebuilding the repository from scratch.
- Moving or deleting existing research code.
- A production-grade GUI before experiment contracts stabilize.
- Kubernetes, distributed training, microservices, or mandatory cloud execution.
- Training every architecture and every physics combination.
- Expanding immediately to the 490-farm archive.
- Making stress-detection claims without independent labels or a defensible evaluation design.
- Treating simulated truth as real-world ground truth.

## 7. Operating principles

- **Scientific validity before convenience.**
- **Modularity before breadth.**
- **Explicit provenance before automatic inference.**
- **Matched comparisons before model ranking.**
- **Small vertical slices before large rewrites.**
- **Fail loudly on invalid data or configuration.**
- **Preserve raw data and immutable experiment outputs.**
- **Record assumptions as metadata, not hidden defaults.**
- **Make uncertainty and failure visible.**
- **Every component should be independently testable.**
