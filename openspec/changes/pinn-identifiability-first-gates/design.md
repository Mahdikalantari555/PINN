# Design

## Context

This is a research-gate change in the `PINN` repository. It does not implement a model.
Motivation and claim boundary are in `proposal.md`. The scientific and review basis is
`Research/06_Design_Spec_v2_Identifiable_Physics_Guided_Baseline.md`,
`Research/07_Technical_Review_v2.md`, and
`Research/08_Phenology_Module_Acceptance_Gate.md`. The previous L2 study and
Finding 29 are preserved as historical evidence; they are not reinterpreted as physiological
identification.

Current constraints that shape the design:

- The archive has no independent harvest, irrigation, ECe, biomass, or yield labels.
- There is no weather forcing in the data (owner decision 2026-12-06); `k_VPD` cannot be estimated
  at all.
- Satellite observations are sparse and irregular (the zarr: median gap 5 days for S30 and 7 days
  for L30; longest gaps 35 and 57 days).
- Existing cycle tables are L2 candidate evidence, not validated harvest/planting truth.
- The earlier draft wrongly targeted `thesis_implementation`. The external capability
  implications are recorded only in `references/external-capability-delta.md`.

## Goals / Non-Goals

**Goals:**
- Define a reduced, identifiable M0 growth-state formulation and the diagnostics that can
  falsify it.
- Make uncertainty, sparse observation handling, and nowcast/forecast semantics explicit.
- Keep model-family selection adaptive and evidence-driven.
- Define a stop/fallback path when identifiability fails.

**Non-Goals:**
- No production code, detector, checkpoint, split, cycle row, or data artifact change.
- No neural-architecture choice, HSMM implementation, or exact cycle extraction.
- No water-versus-salinity or disease attribution.
- No modification of `thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md`.

## Decisions

### 1. Identifiability before architecture selection

The first objective is D1-D3 feasibility, not model novelty. A model family is admissible only
after its parameterization has a named identifiable combination, a finite uncertainty story,
and a recovery path under sparse acquisitions.

Alternatives considered:
- Start with a PINN-class architecture: rejected because it fixes a family before the reduced
  parameterization is known to be identifiable.
- Start with a hybrid neural model: rejected for the same reason and because it adds latent
  capacity that can hide confounding.
- Design-only comparison of three families (recommended): accepted as the default proposal.
  It defines mechanistic, statistical state-space, and hybrid candidates at the design level,
  but runs no family comparison until D1-D3 pass.
- M0-first minimal state-space only: viable fallback if the owner wants the narrowest path.
- Diagnostic comparison of all three families during G1: deferred; it risks spending diagnostic
  budget before the common identifiability contract is stable.

### 2. Relative latent growth state, not NDVI-as-state

The state is a relative latent canopy-growth variable `B_i(d)`, not NDVI and not absolute
biomass. NDVI, SAVI, and NDMI are observation channels `y_c = g_c(B, phi_c) + eps_c`.
The scale of `B` must be fixed by an explicit anchor (training percentile or cited fPAR
convention) and reported as relative.

Alternatives considered:
- Use NDVI directly as the growth state (v1/N1 pattern): rejected because it collapses the
  observation model into the state and makes the residual circular.
- Estimate absolute biomass/LAI: rejected because no independent biomass or LAI ground truth
  exists; METRIC LAI is a model output, and no LAI or biomass product is in the data.

### 3. Reduced RUE parameterization around kappa

The candidate daily transition (kept as the v2 record; it is not fittable on the zarr, which has
no PAR, temperature or VPD — corrected 2026-12-06):

`B_i(d+1) = clip(B_i(d) + DeltaB_i(d) - gamma_sen g_sen(d) B_i(d) + eta_i(d), 0, B_max)`

`DeltaB_i(d) = kappa * fPAR(B_i(d)) * PAR_d * f_T(T_d) * f_W(d) * g(B_i(d))`

where `kappa = eps_RUE * fPAR_max` (or an equivalent absorbed form). `eps_RUE` is not reported
as an independently measured physiological parameter. `k_VPD` is excluded from the learnable M0
vector unless a profile-likelihood interval is finite (there is no weather series in the data, so
this cannot be tested); the
default proposal is literature-fixed sensitivity or removal. The termination term is reported as
phenomenological until D5 resolves harvest confounding.

Alternatives considered:
- Fit seven free RUE parameters as in the previous study: rejected for scale ambiguity and
  bound-hit signatures.
- Keep `k_VPD` learnable by default: rejected: there is no weather series in the data, and the district series that existed on
  2026-12-05 gave no field-local VPD identification.
- Interpret senescence as physiological: rejected until a harvest-termination arm is stable.

### 4. Daily propagation, sparse likelihoods

The state would propagate every day on weather forcing, which the data does not contain
(corrected 2026-12-06). Observation likelihood is evaluated only at actual valid acquisition
dates `tau_t`:

`L_d(k) = p(y_{i,tau_t} | k, B_i(tau_t), phi) if d == tau_t else 1`

For a gap of `Delta_d` days, uncertainty propagates with a non-negative process variance term
`Q * Delta_d` (or an explicitly stronger covariance model for nonlinear transitions). Missing
satellite observations never create synthetic observations.

Alternatives considered:
- Daily emission product over every day: rejected (review C1); it invents observations.
- Per-acquisition stepping: retained only as diagnostic arm D7/N4, not the default.
- Fill gaps by interpolation: rejected because it hides uncertainty.

### 5. Causal nowcast and forecast are separate protocols

The causal prior at time `t` may condition on `y_{1:t-1}` (there is no weather `w` in the data;
corrected 2026-12-06) and is labelled `nowcast`. Early-warning claims require a `forecast` protocol that uses weather only up to the
decision time or an issued forecast. The repaired invariance test is:

`G(Y_{1:T}, W_{1:T}, t) = G(Y_{1:t-1}, W_{1:t}, t)` for all pre-registered `t`.

The formula keeps `W` for the day a weather input exists; today none does. Tolerance `epsilon`
and the date set are owner-pre-registered values.

Alternatives considered:
- Keep future arrays as function arguments while claiming they are unused: rejected as
  ambiguous and self-contradictory.
- Call reanalysis-through-`t` a forecast: rejected (review C3).

### 6. Phenology is optional and never a reset trigger

M0 does not require exact cycle extraction. Probabilistic phenology is a later module with
prior/posterior separation: prior for detection, posterior for offline analysis only. State
transitions may change hazard/interpretation but never reset `B`; resets require explicit
management evidence (SWIR, coherence), never the residual itself. The Phenology Module
Acceptance Gate (`08`) is a precondition record for that optional module, not a gate passed by
this change.

Alternatives considered:
- Hard cycle extraction before M0: rejected by owner proposal and by disputed cycle evidence.
- Let residual-driven state transitions reset growth: rejected because it reintroduces
  circularity through the back door (review C5).

### 7. Diagnostics and fallback

D1-D8 are pre-registered gates. D1-D3 are the minimum feasibility set before any M0
implementation change. If D2 or D3 fails, the result is not "add parameters" or "claim
convergence"; the fallback is to simplify, fix or remove non-identifiable terms, evaluate the
empirical A2 baseline, and document the negative result.

## Risks / Trade-offs

- [No weather in the data] -> keep k_VPD out entirely; never claim local water/salinity attribution.
- [Sparse observations make process noise important] -> require Q*Delta_d and D3 recovery under
  sparse sampling; reject interpolation.
- [Phenological delay can look like stress] -> add `phenological_shift` as a separate residual
  family in later modules and keep A2 as comparator.
- [Diagnostic work can drift into implementation] -> G1 is a separate authorization; no
  production detectors/checkpoints/cycle rows/data artifacts may change.
- [Owner-proposed design-only comparison may be too narrow or too broad] -> record it as the
  recommended scope and keep M0-first / diagnostic-comparison as explicit alternatives pending
  owner confirmation.

## Migration Plan

No deployment or production migration. This change produces research-gate artifacts only.
Execution sequence after owner review: approve G0 -> owner fixes numeric pre-registration
values -> separately authorize G1 diagnostic work if desired -> evaluate D1-D3 (and D4-D8 when
prerequisites exist) -> produce feasibility report -> only then consider a separate G3
implementation change in the appropriate repository.

Rollback: withdraw the draft change before archive; no runtime behavior exists to roll back.

## Open Questions

- Owner confirmation of scope: design-only comparison (recommended), M0-first, or diagnostic
  comparison of all three families.
- Owner pre-registration values: D2 correlation floor (0.9 proposed), D4 saturation fraction,
  D3 recovery/coverage criteria, D6 cross-sensor criterion, AC-20 minimum effect, alarm budget,
  invariance epsilon and pre-registered date set.
- Scale anchor for `B`: training NDVI percentile or literature fPAR convention.
- `k_VPD`: literature-fixed sensitivity or removed from M0.
- HSMM clock for a later M1: day clock with GDD covariate (recommended) or GDD clock. (A GDD clock
  needs temperature data that is not in the data.)
- Nowcast/forecast label acceptance for early-warning claims.
