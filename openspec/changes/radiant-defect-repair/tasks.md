# Tasks — RADIANT Defect Repair

## Phase 0 — Preflight
- [ ] 0.1 Read AGENTS.md, ARCHITECTURE.md, and both physics skills.
- [ ] 0.2 Inspect current main source and create line-specific defect register.
- [ ] 0.3 Write/update evidence dossiers and tests before equation edits.

## Phase 1 — State and events
- [ ] 1.1 Resolve `f_water` versus flood-memory semantics and migration.
- [ ] 1.2 Define planting/reset, harvest, partial removal, irrigation, flood, and unknown transitions.
- [ ] 1.3 Implement mass-consistent live biomass/residue transfer where supported.
- [ ] 1.4 Add signed-event, limiting-case, and mass-accounting tests.

## Phase 2 — Process and losses
- [ ] 2.1 Enforce ordered soil-water parameters.
- [ ] 2.2 Audit all weather/config inputs for actual use.
- [ ] 2.3 Add process-transition closure distinct from residual regularization.
- [ ] 2.4 Add complete water-balance closure only after all fluxes/boundaries are specified.
- [ ] 2.5 Add dimensional and numerical stability tests.

## Phase 3 — Causality and observations
- [ ] 3.1 Add forecast-origin and forcing-vintage contracts.
- [ ] 3.2 Add post-origin perturbation invariance tests.
- [ ] 3.3 Add a real S1 encoder or explicitly keep S1 disabled.
- [ ] 3.4 Keep optical physical loss blocked until geometry/SRF/oracle gates pass.

## Phase 4 — Audit
- [ ] 4.1 Run tests and static physics audit.
- [ ] 4.2 Obtain independent physics-auditor review.
- [ ] 4.3 Update ARCHITECTURE.md defect register and change log.
- [ ] 4.4 Record fixes with commit SHA; preserve historical metrics as historical.
