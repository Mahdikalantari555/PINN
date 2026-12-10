# 12 — Glossary and Decision Register

## Glossary

| Term | Meaning in this platform |
|---|---|
| Dataset profile | Declarative description of a dataset family and adapter settings |
| Dataset manifest | Immutable inventory/version/hash record for a concrete dataset snapshot |
| Observation | Sensor measurement with time, spatial support, QA, units, and lineage |
| Forcing | External driver such as weather, with temporal and spatial support |
| Feature | Derived input with formula and provenance |
| Target | Quantity a task is trained/evaluated to predict |
| Reference | Independent measurement or proxy used for evaluation |
| Physics kernel | Deterministic process equation or state transition |
| Observation operator | Mapping from latent state to sensor-space measurement |
| Physics-informed feature | Derived process variable used as model input |
| Physics-informed objective | Physical residual/constraint used in optimization |
| Hybrid model | Learner coupled to a process model |
| Data assimilation | Sequential update of latent states using observations |
| Identifiability | Whether parameters/states can be uniquely inferred from available information |
| Digital twin | Evidence-aware state reconstruction and simulation of a defined system |
| Evidence tier | Explicit level of support behind a scientific claim |
| Run manifest | Complete record needed to interpret and reproduce one execution |

## Accepted design decisions

| ID | Decision | Rationale |
|---|---|---|
| D01 | Build a Research Platform, not only a PINN runner | Supports experiments, discovery, and digital twin use cases |
| D02 | Model-agnostic shared framework | Physics and tasks should not be bound to one architecture |
| D03 | Modular monolith | Maintainable on a local CPU workstation |
| D04 | Python scientific core | Reuse current code and ecosystem |
| D05 | CLI-first vertical slice | Validates science before GUI investment |
| D06 | Current 32-farm KSC archive is initial scope | Controlled first milestone |
| D07 | Dataset profiles/adapters isolate source changes | New datasets should not require rewriting core |
| D08 | Immutable manifests and run provenance | Reproducibility and auditability |
| D09 | Synthetic and real-data evidence are separate | Avoid simulator-to-reality overclaim |
| D10 | Physical contribution is first research priority | Determine when/why physics helps |
| D11 | Universal framework, not universal model | Task-specific models remain possible |
| D12 | Stress detection is deferred as a real-data claim | Requires independent labels or defensible validation |
| D13 | Existing code is wrapped and audited before migration | Preserve prior work and avoid destructive rewrites |
| D14 | GUI uses the same application services as CLI | No duplicated scientific logic |

## Open decisions

These should be resolved during audit/design, not guessed:

- Exact current data root and stable dataset manifest location.
- Current canonical spatial grid and resolution for each sensor.
- Final canonical observation table schema.
- Whether the current frontend should host the complete Research Studio or a dedicated route/application.
- Which experiment tracker is worth integrating after the internal registry works.
- Which external weather forecast products, if any, are available for operational forecasting.
- Which independent references can validate ET, biomass, LAI, soil water, or stress.
- Which crop/process parameters can be shared across farms versus farm-specific.
- Which symbolic regression library is compatible with the project's license and compute constraints.

## Change policy

A decision is not silently changed by a code default. Changes to scope, target semantics, data profile, evaluation protocol, or evidence interpretation require an explicit record and, where behavior changes, a versioned OpenSpec change.
