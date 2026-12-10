# Design — RADIANT Defect Repair

## Defect register

| ID | Defect | Required correction | Evidence |
|---|---|---|---|
| R1 | `f_water` name conflicts with flood-memory implementation | Resolve state meaning/unit, rename and migrate references | state-contract and serialization tests |
| R2 | Planting reduces live biomass by ~90% | Define cycle reset separately from harvest/removal; explicit initial-state/residue semantics | event sign, limiting-case, mass-accounting tests |
| R3 | Canopy removal adds residue without reducing live biomass | Transfer removed fraction from live biomass to residue; distinguish partial removal and full harvest | jump mass-balance tests |
| R4 | Full future weather may enter forecast path | Add forecast origin, issue-time, valid-time and source-kind metadata; restrict forcing to what was available at origin | post-origin perturbation invariance test |
| R5 | Dynamics loss penalizes residual magnitude, not process closure | Add separate process-transition closure; retain residual magnitude as its own regularizer | analytic one-step and conservation tests |
| R6 | `theta_wp` and `theta_fc` independently bounded | Enforce ordered pair by construction, with sourced bounds | property tests over random raw parameters |
| R7 | Unused process/config fields | Audit every input; wire with evidence or remove/mark unsupported | consumed-input/config tests |
| R8 | Sensor embedding is not S1 VV/VH encoding | Add distinct VV/VH encoder with masks/geometry or keep S1 disabled | perturbation and fail-closed tests |
| R9 | Optical physical path assumptions | Require real geometry, official SRF mapping, oracle/emulator gates | geometry/SRF/error/gradient gates |

## Event semantics
Planting, harvest, partial removal, irrigation, flooding, and unknown events need distinct documented transitions. Event labels remain latent hypotheses unless independently recorded. Live biomass/residue transfers must account for modeled mass flows; unmodeled residue decomposition/loss must be declared.

## Forecast causality
Every forcing value carries variable, unit, valid time, source kind (observation/reanalysis/forecast), issue/availability time, mask, and provenance. True forecasts may use only forcing available at the forecast origin. Future reanalysis is not forecast forcing. Later observations must not enter the encoder.

## Loss semantics
Keep distinct:
- `process_transition_closure`: discrepancy between consecutive states and declared process transition;
- `water_balance_closure`: storage change minus all explicitly declared fluxes/boundary terms;
- `model_discrepancy_penalty`: regularization of bounded learned residuals.

Do not call residual magnitude a conservation loss. Do not enforce closure on an incomplete balance equation. All terms require dimensional scaling and tested signs.

## Verification
Physics dossiers before physical edits; static/runtime audits after; unit, limiting-case, monotonicity, conservation, stability and finite-difference gradient tests; independent auditor verdict READY TO TRAIN before training or reporting.
