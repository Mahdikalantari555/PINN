# External capability delta: physics-hybrid-growth-anomaly-study

**Status:** Reference only. **Not applied by this change.** This file is not a local OpenSpec
delta spec and MUST NOT be archived into `PINN/openspec/specs/`.

**Target repository:** `thesis_implementation`
**Target capability:** `thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md`
**Reason for separation:** the user corrected the repository destination. This change lives in
`PINN`. Amending the existing capability requires a separate OpenSpec change in
`thesis_implementation`, with its own proposal, delta specs, design, tasks and review.

The content below records the assumptions that the M0 pathway must not inherit. It is a
proposal for that future change, not an authorization to edit the previous study, its results,
its detector, its checkpoints, or its frozen splits.

## Assumptions in the existing capability that must not transfer to M0

- Exact crop-cycle boundaries are mandatory inputs.
- `t_start` is the origin of the daily growth dynamics.
- Seven RUE parameters are fitted directly.
- Branch A output is defined as physical NDVI.

These assumptions were questioned by the independent review of Specification v2. They remain
valid as historical description of the completed L2 study; they are deprecated only for the
next-generation M0 pathway.

## Proposed delta text for the future thesis_implementation change

### MODIFIED Requirement: Research archive admission and cycle independence

The next-generation M0 pathway SHALL use actual satellite acquisition dates from the zarr; there
is no meteorological archive in the data (corrected 2026-12-06). Exact crop-cycle boundaries SHALL NOT be mandatory inputs for M0.
The 159-row HLS cycle table in `PINN/cycles/` MAY be used as noisy auxiliary duration evidence in
separately declared experiments. They SHALL NOT be treated as independently verified harvest or planting
ground truth. Existing archive admission, holdout isolation, and provenance requirements SHALL
remain in force.

#### Scenario: M0 without exact cycle extraction

- **WHEN** M0 is evaluated using valid satellite observations
- **THEN** it SHALL be possible to propagate the latent growth state without requiring exact
  SOS, POS, or EOS boundaries.

#### Scenario: Missing or disputed cycle information

- **WHEN** cycle boundaries are missing, censored, or disputed
- **THEN** M0 SHALL preserve its uncertainty and SHALL NOT fabricate exact cycle boundaries.

### MODIFIED Requirement: Process-based latent growth dynamics

The next-generation model SHALL represent growth through a latent state B(t), whose scale and
observation mapping are explicitly constrained. The initial formulation SHALL investigate an
identifiable reduced growth parameterization such as κ rather than treating ε_RUE as a measured
parameter. The daily state transition SHALL be separated from satellite observation likelihoods.
The model SHALL retain process uncertainty between acquisition dates. Any retained
environmental response parameter SHALL have a documented identifiability argument and
uncertainty interval.

#### Scenario: Parameter saturation

- **WHEN** the trajectory enters a region where additional parameter increases do not change
  the predicted observations
- **THEN** the affected parameter SHALL be reported as censored or only partially identifiable.

### MODIFIED Requirement: Sparse observation likelihood

The model SHALL evaluate optical observation likelihoods only at actual valid acquisition times.
Daily state propagation SHALL NOT create artificial daily satellite observations. The likelihood
SHALL explicitly distinguish missing observations from observed values.

### MODIFIED Requirement: Causal and retrospective protocols

The existing causal and retrospective protocol distinction SHALL be retained and strengthened.
The causal nowcast SHALL exclude current optical observations from its prior. A separate forecast
protocol SHALL be required for early-warning claims; with no weather in the data it has no
exogenous input (corrected 2026-12-06). The retrospective protocol SHALL remain non-operational and SHALL NOT be
used as evidence of early-warning capability.

### ADDED Requirement: Adaptive model selection

The research framework SHALL compare mechanistic, statistical state-space, and hybrid
physics-guided candidate formulations against common data, identifiability, uncertainty, and
validation requirements. No neural architecture or model family SHALL be mandatory before
feasibility results are available.

#### Scenario: Mechanistic model fails identifiability

- **WHEN** the required physical parameterization fails the pre-registered identifiability or
  recovery gates
- **THEN** the framework SHALL allow a simpler statistical or hybrid alternative without
  retaining unsupported physiological claims.

### ADDED Requirement: Relative growth and honest output semantics

The model SHALL distinguish relative latent growth, observed vegetation indices, growth-anomaly
scores, and uncertainty. It SHALL NOT interpret a growth residual as confirmed water stress,
salinity stress, disease, or independently measured biomass.

## Preserved requirements for that future change

- Fail-closed holdout isolation.
- Strict train/calibration/evaluation separation.
- Existing historical E1–E5 results and provenance.
- L2 claim ceiling in the absence of independent agronomic validation.
- Existing production detector and frozen checkpoint integrity.

## Not authorized here

This reference does not authorize deleting Branch A code, editing the existing capability,
rerunning the archived study, or changing any cycle row, checkpoint, split, or data artifact.
