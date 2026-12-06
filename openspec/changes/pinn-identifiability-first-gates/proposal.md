# PINN Identifiability-First Research Gates

**Change ID:** `pinn-identifiability-first-gates`
**Repository:** `PINN` (local git repository at `/home/mahdi/RS/Thesis/PINN`)
**Reference research documents:** ``Research/05_...` through `08_...` (moved into this repository)
**Status:** Draft. Owner approval required. No implementation authorization.

**Data contract (owner decision 2026-12-06):** the only data is `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`. There is no weather, no METRIC product, no 490-field archive and no Sentinel-1. Tasks and requirements that assumed a daily weather series are marked corrected or not evaluable.

## Repository correction

An earlier draft named `thesis_implementation` as the destination repository. That was wrong.
This change is created in `PINN` only. No file in `thesis_implementation/` or
`thesis_research/` is modified by it. The existing `physics-hybrid-growth-anomaly-study`
capability remains in `thesis_implementation/openspec/specs/` and is treated here as an
external reference, not as a modified capability of this repository.

## Why

The existing physics-hybrid study shows that a process-shaped RUE prior can improve causal
synthetic growth-anomaly detection under the evaluated L2 protocol. It does not establish that
the fitted parameters are independently identifiable physiological quantities. The gap between
those two claims is the reason for this change.

The independent technical review of Specification v2 found structural scale ambiguity between
RUE and the observation functions, practical non-identifiability of the VPD response,
confounding between senescence and harvest, and the need to carry process uncertainty across
sparse satellite acquisitions. The Phenology Module Acceptance Gate added a further set of
AC-01–AC-20 criteria and seven corrections R1–R7.

The archive has no independent harvest, irrigation, soil salinity (ECe), biomass, or yield
measurements. Physiological interpretation and causal stress attribution therefore cannot be
assumed. Exact crop-cycle extraction is not a prerequisite for the initial latent growth model
M0; M0 instead needs actual observation dates, daily environmental forcing, a relative latent
growth state, and explicit uncertainty propagation. (Corrected 2026-12-06: the daily environmental
forcing named in the original draft is not part of the data.)

This change establishes an identifiability-first research framework before selecting or
implementing the next model architecture.

## Architecture decisions recorded so far

| Topic | Decision |
|---|---|
| Development strategy | Sequential |
| Model paradigm | Adaptive |
| Implementation policy | Strict |
| First objective | Identifiability and feasibility |
| Primary scientific target | Growth anomaly |
| Cycle extraction | Not a prerequisite for M0 |
| Neural architecture | Undecided |
| Phenology | Probabilistic, optional extension |
| Validation | Fail-closed research gates |

Adaptive means the final model is not predetermined as a classical PINN, a state-space model,
a hybrid neural network, or a mechanistic model. Three candidate families are research options,
not approved architectures:

1. Mechanistic daily growth dynamics.
2. Statistical state-space latent growth with sparse emissions.
3. Hybrid physics-guided ML with a bounded learned residual.

## What Changes

- Add a dedicated identifiability and feasibility capability for the next-generation
  physics-guided growth model.
- Reparameterize the RUE dynamics around an identifiable reduced parameter such as
  κ = ε_RUE × fPAR_max rather than treating ε_RUE as independently measured.
- Require explicit treatment of parameter confounding, saturation, process noise, and sparse
  satellite observations.
- Establish causal nowcast and forecast as separate operational protocols.
- Define probabilistic phenology as an optional subsequent capability, not a prerequisite for M0.
- Establish pre-registered diagnostic gates D1–D8 and a strict authorization boundary before
  production implementation.
- Require comparison against the existing A2 empirical baseline and preserve the previous
  physics-hybrid study and Finding 29 as historical L2 evidence.

## New Capabilities

- `physics-model-identifiability-gates`: structural identifiability, practical parameter
  estimation, uncertainty, simulation recovery, and research authorization.

## Modified Capabilities

None in this repository.

**External reference, not modified here:** `thesis_implementation` capability
`physics-hybrid-growth-anomaly-study`. Its cycle-dependent and physiological-parameter
assumptions are documented as deprecated for the M0 pathway in
`references/external-capability-delta.md`. Amending that capability requires a separate change
in `thesis_implementation`; this change does not do it.

## Non-Goals

- No immediate implementation of M0.
- No replacement of the existing detector or frozen checkpoints.
- No automatic acceptance of the previous RUE parameter estimates.
- No exact SOS/POS/EOS extraction requirement.
- No immediate HSMM implementation.
- No water-versus-salinity causal classification.
- No claim of independently measured biomass, LAI, or physiological RUE.
- No changes to existing cycle rows, production data, holdout manifests, or any file in
  `thesis_implementation/` or `thesis_research/`.

## Scientific Claim Boundary

The maximum supported claim remains L2 until independent agronomic validation becomes
available. The model may estimate relative growth dynamics and detect departures from expected
growth trajectories. It must not report confirmed water stress, salinity stress, disease, or
independently measured biomass from the current archive alone.

## Implementation Authorization

Production implementation is prohibited until owner-approved numerical pre-registration is
complete and the required feasibility diagnostics have passed. Diagnostic-only research work,
if separately authorized, must remain isolated from production models, detectors, checkpoints,
and pipeline artifacts.

## Authorization gates

| Gate | Meaning | Status in this change |
|---|---|---|
| G0 — Specification approval | Approve proposal, delta specs, equations, data sources, pre-registered values | Draft, awaiting owner approval |
| G1 — Diagnostic authorization | Separate authorization for identifiability analysis and diagnostic-only tools | Not granted |
| G2 — Feasibility acceptance | D1–D3 pass, uncertainty treatment accepted | Not evaluated |
| G3 — M0 implementation | Separate implementation change after gates and owner approval | Forbidden |

D2 and D3 require numerical work. Strict therefore means no production implementation before
feasibility is accepted; it does not mean that an independently authorized diagnostic script is
impossible. If the owner intends to forbid all code, including diagnostic tools, D2 and D3
cannot be evaluated and the framework must say so explicitly.

## Scope decision pending confirmation

The owner recommended a **design-only comparison** of the three candidate families: define all
three, but run no experimental comparison until D1–D3 have passed. This is recorded as the
proposed scope. The alternatives are M0-first (only a minimal state-space candidate) or a
diagnostic comparison of all three families during G1. This draft does not choose among them
without owner confirmation.

## Values deliberately not fixed by the agent

| Item | Status |
|---|---|
| D2 maximum parameter correlation | Proposed 0.9, unapproved |
| D4 saturated-day fraction threshold | Undecided |
| D3 recovery-bias and interval-coverage criteria | Requires pre-registration |
| D6 cross-sensor agreement criterion | Undecided |
| AC-20 minimum effect size | Undecided |
| Alarm budget | Undecided |
| Final model family | Adaptive, undecided |

These values are not chosen from the observed results. They must be fixed by the owner before
execution.
