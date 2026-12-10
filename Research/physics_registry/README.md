# Physics Evidence Registry

This directory contains the evidence dossiers required by `skills/physics-research-first/SKILL.md`.

**No dossier means no physical implementation.** Each process kernel, observation operator, physical prior, and physics-informed loss must have a dedicated versioned Markdown dossier before code is written or changed.

## Naming

Use one file per independently versioned physical component, for example:
- `radiation_apar_v1.md`
- `rue_growth_v1.md`
- `root_zone_water_balance_v1.md`
- `prosail_hls_observation_v1.md`
- `sentinel1_wcm_observation_v1.md`

## Required dossier template

Copy this template into the component file and complete every field. Write `UNKNOWN` when evidence is unavailable; never insert an assumed value silently.

```markdown
# <Component ID and version>

- Status: proposed | researched | reviewed | implemented | validated | retired
- Owner / reviewer:
- Related model/task:
- Last reviewed:

## Scientific question and system boundary
- Process / observable:
- Spatial and temporal scale:
- Control volume / boundary:
- Intended output and claim ceiling:

## Equation and derivation
- Equation (LaTeX):
- Symbols, sign conventions, and units:
- Dimensional analysis:
- Initial and boundary conditions:
- Discrete events / discontinuities:

## Evidence
- Primary source(s), DOI/URL, equation/page/section:
- Independent validation/manual:
- Exact statements supported by each source:
- Sources inspected in full vs abstract/metadata only:

## Inputs and outputs
| Variable | Role: observed/forcing/latent/derived/proxy/unavailable | Unit | Source/provenance | Validity/mask |
|---|---|---|---|---|

## Parameters
| Parameter | Unit | Bounds/prior | Source | Fixed/calibrated/estimated | Identifiability |
|---|---|---|---|---|---|

## Domain of validity and assumptions
- Crop/system:
- Climate/soil/canopy:
- Sensor/product/geometry:
- Spatial and temporal resolution:
- Assumptions and known failure modes:

## Numerical implementation
- Integration/discretization:
- Time step and stability:
- Positivity/bounds:
- Tolerances:
- Backend parity:

## Uncertainty and identifiability
- Observation uncertainty:
- Forcing uncertainty:
- Parameter uncertainty:
- Structural/emulator uncertainty:
- Sensitivity/Jacobian/profile/posterior results:
- Identifiable combinations:
- Frozen/removed parameters:

## Falsification and acceptance tests
- Dimensional consistency:
- Limiting cases:
- Bounds and monotonicity:
- Conservation/closure:
- Reference implementation/benchmark:
- Finite-difference/autograd:
- Synthetic recovery with independent generator:
- Failure cases and acceptance thresholds:

## Implementation mapping
- Code paths:
- Test paths:
- Architecture record section:
- Static/runtime audit result:
- Independent auditor verdict:

## Claim boundary and unresolved questions
- Claims supported:
- Claims not supported:
- Open blockers:
```

## Review policy

A dossier marked `proposed` or `researched` is not approval to implement. Review must confirm sources, units, validity domain, and data compatibility. After code exists, update the dossier with test evidence and link it to `ARCHITECTURE.md`. A changed equation or validity domain requires a new dossier version or an explicit revision history.
