# 10 — Repository Integration and Migration Strategy

## 1. Current repository reality

The existing repository already contains multiple research and experimental subsystems. The Research Studio must integrate with them rather than create a parallel repository or discard previous work.

Known integration candidates in the current repository include:

- `scratch/physics_engine/`
- `scratch/pissm_growth_core.py`
- `scratch/water_balance.py`
- `scratch/pinn_eta.py`
- `scratch/pinn_gapfill.py`
- `scratch/pissm_full.py`
- `scratch/experimental_wcfm/radiant/`
- `scratch/synthetic_experiment/`
- `scratch/local_tools/`
- existing MPC/HLS/S1 data preparation and provenance scripts
- existing frontend/platform components elsewhere in the repository

This is an inventory of candidates, not a certification that they are correct, complete, or production-ready. Re-audit the current branch before implementation.

## 2. Integration rules

- Preserve existing paths and entry points during the first milestone.
- Wrap existing scripts with adapters rather than immediately moving them.
- Add characterization tests before refactoring behavior.
- Record baseline outputs before changing scientific logic.
- Do not mix code cleanup with scientific-method changes in one opaque patch.
- Keep old and new implementations side by side until parity and acceptance gates pass.
- Avoid duplicate physics equations; choose a canonical implementation only after audit.
- Preserve historical experiment artifacts and provenance.
- Mark deprecated code clearly, but do not delete it without an explicit migration decision.

## 3. Recommended first vertical slice

The first slice should be intentionally narrow:

1. Load a verified dataset manifest through an adapter.
2. Build an observation-level NDVI reconstruction dataset.
3. Create a deterministic masked-date split.
4. Run persistence and interpolation/local-trend baselines.
5. Run one small MLP or GRU baseline.
6. Optionally add one RUE/phenology feature pathway after validating inputs.
7. Save per-observation predictions, metrics, manifests, and logs.
8. Re-run from the saved specification and compare outputs.

This validates the platform boundary without implementing the whole product.

## 4. Legacy adapter strategy

For each legacy component:
- document inputs/outputs and side effects;
- capture current expected behavior;
- add a wrapper implementing the new contract;
- add tests for parity and known limitations;
- route new experiments through the wrapper;
- migrate internals only when needed;
- deprecate the legacy entry point only after users and experiments have moved.

## 5. Data and artifact boundaries

- Never commit raw MPC data, weather archives, credentials, or large local outputs.
- Keep generated outputs under configurable paths ignored by Git.
- Commit small manifests/schemas/examples only when they contain no sensitive paths or identifiers.
- Use hashes and logical IDs to identify data without copying it.
- Make experiment output roots configurable and ensure tests use temporary directories.

## 6. Compatibility policy

- Version task, model, physics, objective, dataset-profile, and experiment schemas.
- Provide migration functions for older experiment specs.
- Preserve backward compatibility for at least one declared schema transition where practical.
- Fail with a clear migration error when an old spec cannot be safely interpreted.
- Do not silently reinterpret old target names, units, bands, or split semantics.

## 7. Proposed initial package layout

```text
scratch/scientific_lab/
  README.md
  01_VISION_AND_SCOPE.md ... 12_GLOSSARY_AND_DECISIONS.md
  configs/
    datasets/
    tasks/
    experiments/
  schemas/
  src/scientific_lab/
    domain/
    application/
    adapters/
    data/
    features/
    physics/
    models/
    tasks/
    objectives/
    optimization/
    experiments/
    evaluation/
    discovery/
    simulation/
    artifacts/
    interfaces/
    cli/
  tests/
  examples/
  benchmarks/
  outputs/  # ignored
```

The first code increment may implement only a subset. Do not create empty packages for every future capability.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Rewriting working science | Characterization tests and wrappers |
| Dataset coupling | Profiles, adapters, canonical schemas |
| Hidden leakage | Immutable split manifests and leakage tests |
| Physics complexity without value | Matched ablations and staged modules |
| CPU overload | Resource budgets and queue limits |
| GUI overbuild | CLI-first vertical slice |
| Invalid target semantics | Target provenance taxonomy |
| Non-identifiable states | Observability/identifiability gate |
| False stress claims | Independent labels and event protocol |
| Schema drift | Versioned schemas and migration tests |
| Reproducibility failure | Source/data/split/config hashes |

## 9. Definition of safe migration

A legacy component is considered migrated only when:
- its inputs and outputs are documented;
- its new adapter passes contract tests;
- its key outputs match the legacy implementation within declared tolerance or differences are scientifically explained;
- downstream experiments can reproduce their artifacts;
- no existing research path is silently broken.
