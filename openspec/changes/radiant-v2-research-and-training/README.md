# RADIANT v2 — Research, Scientific Repair, Benchmark, and Real-Data Training

This change supersedes the v0.1 implementation plan where the two conflict, while preserving the existing experimental package and its historical results. It is not a claim that RADIANT is currently scientifically valid or the best-performing model.

**Start here**
1. `research-review.md` — literature and architecture-selection rationale.
2. `proposal.md` — scope and scientific objective.
3. `design.md` — target model and data flow.
4. `specs/radiant-v2/spec.md` — normative requirements and acceptance scenarios.
5. `tasks.md` — gated work, including actual owner-local training tasks.

**Mandatory agent rules**
- Read `skills/physics-research-first/SKILL.md` before changing any physical equation, process, observation operator, prior, or physics-informed objective.
- Read `skills/physics-integrity-audit/SKILL.md` and obtain an independent `READY TO TRAIN` review before training or reporting metrics.
- `AGENTS.md`, current data contract, and owner G0–G3 records override this change. A task being listed here is not permission to bypass those gates.

**Training intent:** this change explicitly requires a real-data training and evaluation run on the owner's local machine after all prerequisites pass. The run is not complete until logs, checkpoints, manifests, prediction-level outputs, baselines, and a report are produced and reviewed. The assistant's GitHub access does not provide access to the owner's local filesystem.
