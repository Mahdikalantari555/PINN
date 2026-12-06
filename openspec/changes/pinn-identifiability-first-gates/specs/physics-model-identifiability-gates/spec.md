# physics-model-identifiability-gates Specification

## Purpose

Define falsifiable research requirements for deciding whether a physics-guided sugarcane growth
model is structurally identifiable, practically estimable, uncertainty-aware, and scientifically
defensible using the available data (the HLS zarr only; no meteorological data exists). This capability
governs research gates only; it does not authorize production implementation.

## ADDED Requirements

### Requirement: Reduced parameter identifiability

The research framework SHALL distinguish identifiable parameter combinations from individually
unidentifiable physiological parameters. The initial RUE formulation SHALL investigate the
reduced parameter κ = ε_RUE × fPAR_max, or an equivalent identifiable parameterization. It
SHALL NOT report ε_RUE as an independently measured physiological RUE unless independent
evidence establishes its identifiability.

#### Scenario: Scale ambiguity

- **WHEN** the latent growth state is rescaled without changing the observation trajectory
- **THEN** the analysis SHALL identify the corresponding parameter transformation and report
  only identifiable combinations.

### Requirement: Explicit parameter confounding

The framework SHALL evaluate identifiability of the VPD response, senescence, harvest
termination, observation-function parameters, and process noise. A parameter with an unbounded
or non-finite profile-likelihood interval SHALL NOT remain freely estimated in the accepted M0
parameterization. Parameters with excessive pairwise dependence SHALL be fixed,
reparameterized, or removed.

#### Scenario: VPD response

- **WHEN** there is no weather series in the data (corrected 2026-12-06), or a shared district
  series cannot provide sufficient independent variation to identify a field-local VPD response
- **THEN** k_VPD SHALL be removed from the learnable M0 parameter vector or fixed using a cited
  external prior with a sensitivity analysis.

#### Scenario: Senescence and harvest

- **WHEN** the fitted termination rate materially changes between models with and without an
  explicit harvest-termination state
- **THEN** the physiological interpretation of the termination rate SHALL be rejected and its
  status SHALL be recorded as unidentifiable.

### Requirement: Sparse-observation state dynamics

The model SHALL distinguish daily latent-state propagation from satellite observation times.
Satellite likelihood contributions SHALL occur only at valid acquisition dates. For a gap of
Δd days, process uncertainty SHALL propagate according to an explicitly specified process-noise
model, including a non-negative variance contribution QΔd. No missing satellite acquisition
SHALL be represented as a fabricated observation.

#### Scenario: Missing acquisition

- **WHEN** no satellite observation exists on a day
- **THEN** the latent state and its uncertainty SHALL propagate without adding an observation
  likelihood.

### Requirement: Constrained observation functions

Observation functions SHALL be specified independently of the latent-state definition and
constrained to an explicitly documented parametric family. Their parameters SHALL be fitted
using training data only. The framework SHALL report channel-wise residual and information
contributions for NDVI, SAVI, and NDMI. A channel with insufficient information SHALL be
excluded or explicitly marked non-identifiable. No LAI or biomass product is part of the data; nothing SHALL be treated as
independent biomass or LAI ground truth.

### Requirement: Relative latent growth interpretation

The latent growth state B SHALL be reported on a relative scale unless an independent physical
measurement anchors its absolute scale. The model SHALL distinguish relative growth dynamics
from absolute biomass estimation.

### Requirement: Probabilistic uncertainty propagation

The model SHALL preserve state uncertainty during missing observations and distinguish
uncertainty caused by observation noise, process noise, and parameter uncertainty. A missing
observation SHALL NOT cause uncertainty to decrease merely through an arbitrary interpolation or
imputation rule.

### Requirement: Causal nowcast and forecast separation

Every prediction SHALL declare its information protocol. There is no weather input in the data
(corrected 2026-12-06), so both protocols are defined by optical and thermal observations alone.
The nowcast protocol MAY use observations through the current acquisition date. The forecast
protocol SHALL use only observations available at the decision time; it has no exogenous input
unless the owner later changes the data contract. Only the forecast protocol MAY support an
early-warning claim.

#### Scenario: Future perturbation invariance

- **WHEN** future satellite observations are changed while the permitted information
  set remains unchanged
- **THEN** the causal prior at the tested time SHALL remain invariant within an owner-pre-registered
  numerical tolerance.

### Requirement: Falsifiable feasibility diagnostics

Before M0 production implementation, the research process SHALL define and evaluate:

- D1: structural rank and identifiable parameter combinations.
- D2: profile likelihood, finite parameter intervals, and parameter dependence.
- D3: parameter recovery under known simulated parameters and sparse acquisition sampling.
- D4: saturation and parameter censoring.
- D5: harvest-termination confounding.
- D6: cross-sensor agreement.
- D7: daily versus acquisition-step propagation.
- D8: preservation and simpler-model comparison arms.

All numerical acceptance thresholds SHALL be approved before diagnostic execution.

### Requirement: Research claim governance

The framework SHALL retain an explicit distinction between statistical estimability,
physiological identifiability, and external agronomic validation. Without independent field
evidence, its maximum claim SHALL remain L2 growth-anomaly sensitivity. A failed identifiability
or recovery gate SHALL trigger model simplification or fallback to the empirical A2 baseline,
rather than stronger physiological claims.

### Requirement: Strict implementation authorization

Production implementation SHALL remain blocked until owner-approved pre-registration and the
required feasibility gates have passed. A diagnostic-only experiment SHALL require separate
authorization and SHALL NOT modify production detectors, existing checkpoints, frozen data
splits, or canonical cycle records.
