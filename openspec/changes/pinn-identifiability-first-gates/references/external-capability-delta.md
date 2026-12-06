# External capability delta: physics-hybrid-growth-anomaly-study

**Status:** Reference only. **Not applied by this change.** This file is not a local OpenSpec
delta spec and MUST NOT be archived into `PINN/openspec/specs/`.

**Target repository:** `thesis_implementation`  
**Target capability:** `thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md`  
**Reason for separation:** the user corrected the repository destination. This change lives in
`PINN`. Amending the existing capability requires a separate OpenSpec change in
`thesis_implementation`, with its own proposal, delta specs, design, tasks and review.

The content below records the assumptions that the `PISSM` / M0 pathway must not inherit. It is
a proposal for that future cross-repo change, not an authorization to edit the previous study,
its results, its detector, its checkpoints, or its frozen splits.

## Assumptions in the existing capability that must not transfer to M0/`PISSM`

- Exact crop-cycle boundaries are mandatory inputs.
- `t_start` is the origin of the daily growth dynamics.
- Seven RUE parameters are fitted directly.
- Branch A output is defined as physical NDVI.

These assumptions were questioned by the independent review of Specification v2. They remain
valid as historical description of the completed L2 study; they are deprecated only for the
next-generation `PISSM` / M0 pathway.

## Proposed delta text for the future thesis_implementation change

### MODIFIED Requirement: Research archive admission and cycle independence

The next-generation M0/`PISSM` pathway SHALL use actual satellite acquisition dates from the zarr
(`Stage 0`) and declared weather/S1 extensions only when explicitly verified with provenance
(`Stage 1`/`Stage 2` per `PINN/AGENTS.md`). Exact crop-cycle boundaries SHALL NOT be mandatory
inputs for M0. The 159-row HLS cycle table in `PINN/cycles/` MAY be used as noisy auxiliary
duration evidence in separately declared experiments. They SHALL NOT be treated as independently
verified harvest or planting ground truth. Existing archive admission, holdout isolation, and
provenance requirements SHALL remain in force.

#### Scenario: M0 without exact cycle extraction

- **WHEN** M0/`PISSM` is evaluated using valid satellite observations
- **THEN** it SHALL propagate the latent growth state without requiring exact SOS, POS, or EOS boundaries.

#### Scenario: Missing or disputed cycle information

- **WHEN** cycle boundaries are missing, censored, or disputed
- **THEN** M0/`PISSM` SHALL preserve its uncertainty (`Q·Δt`) and SHALL NOT fabricate exact cycle boundaries.

### MODIFIED Requirement: Process-based latent growth dynamics

The next-generation model SHALL represent growth through continuous-time latent state
`(B_{p,t}, φ_{p,t}, s_{p,t})` plus bounded causal cycle vigor `α_{f,c}`. The initial formulation
SHALL use identifiable reduced growth parameterization `κ = ε_RUE × fPAR_max` rather than
treating `ε_RUE` as a measured parameter. Continuous/daily state transition SHALL be separated
from sparse satellite observation likelihoods (`L_d = 1` on missing days), retaining gap-aware
process uncertainty (`Q·Δt`, bounded OU) and enforcing strict `G5` admission on thermal cues.

#### Scenario: Parameter saturation

- **WHEN** the trajectory enters a region where additional parameter increases do not change
  the predicted observations
- **THEN** the affected parameter SHALL be reported as censored or only partially identifiable.

### MODIFIED Requirement: Sparse observation likelihood

The model SHALL evaluate optical/thermal observation likelihoods only at actual valid acquisition
times, collapsing same-day dual-sensor `L30/S30` observations into a single joint update. State
propagation SHALL NOT create artificial daily satellite observations and SHALL distinguish
missing, QA-invalid, and saturated/censored observations.

### MODIFIED Requirement: Causal and retrospective protocols

The existing causal and retrospective protocol distinction SHALL be retained and strengthened.
`causal_nowcast_early` SHALL exclude `y_{t+1:T}` and use `y_{1:t}` with `w_{≤t}` (prior uses
`y_{<t}` only). `true_forecast_risk` (`Stage 1`) SHALL strictly require published forecast weather
`w_fcst_{t+1:t+h}` rather than historical reanalysis after `t`. Retrospective smoothing SHALL
remain non-operational and SHALL NOT support early-warning claims.

### ADDED Requirement: Staged comparator & adaptive selection

The research framework evaluates `PISSM` and `PISSM + BOCPD` alongside the empirical `A2`
stage-aligned baseline (`Zhao 2025`) and an internal `Stage 1 EnKF` water-balance comparator
against common data, identifiability, uncertainty, and `LOFO/LOYO` validation requirements.

#### Scenario: Mechanistic parameterization fails identifiability

- **WHEN** a retained physical term fails `D2` or `D3` gates
- **THEN** the framework SHALL simplify/drop the term or fall back to `DOY/OU` or `A2` without
  retaining unsupported physiological claims.

### ADDED Requirement: Relative growth and honest output semantics

The model SHALL distinguish relative latent growth, observed vegetation/moisture/thermal channels,
pixel- and field-level `anomaly_score`, and uncertainty. It SHALL NOT interpret residuals as
confirmed water stress, salinity stress, disease, or independently measured biomass without
`Stage 3` field evidence.

## Preserved requirements for that future change

- Fail-closed holdout isolation (`LOFO` + `LOYO` + paired `L30/S30` holdout).
- Strict train/calibration/evaluation separation.
- Existing historical `E1–E7` / Finding 29 results and provenance (`8e99f51c`).
- L2 claim ceiling without independent agronomic validation.
- Existing production detector and frozen checkpoint integrity.

## Not authorized here

This reference does not authorize deleting Branch A code, editing the existing capability,
rerunning the archived study, or changing any cycle row, checkpoint, split, or data artifact.
