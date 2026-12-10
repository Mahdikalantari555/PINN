# PINN Research Studio
## Physics-Informed Remote Sensing · Scientific Discovery · Agricultural Digital Twin

**Document status:** Research-platform blueprint and implementation specification.  
**Scope baseline:** Current KSC 32-farm, approximately five-year MPC archive.  
**Implementation status:** This folder describes the target architecture. It does not imply that the proposed platform has already been implemented.

> **Core principle:** One shared scientific core, multiple research problems, and an open-ended way to formulate, execute, compare, and refine hypotheses.

PINN Research Studio is a **research platform**, not merely a PINN trainer, model zoo, experiment dashboard, or GUI. Its purpose is to make scientific experimentation reproducible and to identify when physical knowledge improves remote-sensing inference, when it does not, and why.

## Start here

1. [Vision, scope, and scientific principles](01_VISION_AND_SCOPE.md)
2. [System architecture](02_SYSTEM_ARCHITECTURE.md)
3. [Data platform and dataset adaptability](03_DATA_PLATFORM_AND_ADAPTABILITY.md)
4. [Physics and knowledge engine](04_PHYSICS_AND_KNOWLEDGE_ENGINE.md)
5. [Model, task, and objective interfaces](05_MODEL_TASK_AND_OBJECTIVE_INTERFACES.md)
6. [Experiment engine and automation](06_EXPERIMENT_ENGINE.md)
7. [Evaluation and scientific validity](07_EVALUATION_AND_SCIENTIFIC_VALIDITY.md)
8. [Discovery, simulation, and digital twin](08_DISCOVERY_SIMULATION_DIGITAL_TWIN.md)
9. [GUI and research interaction](09_RESEARCH_STUDIO_GUI.md)
10. [Repository integration and migration](10_REPOSITORY_INTEGRATION.md)
11. [Roadmap, milestones, and acceptance gates](11_ROADMAP_AND_MILESTONES.md)
12. [Glossary and decision register](12_GLOSSARY_AND_DECISIONS.md)

The corresponding OpenSpec change is:
[`openspec/changes/scientific-research-studio/`](../../openspec/changes/scientific-research-studio/).

Mandatory physics implementation rule: [`skills/physics-research-first/SKILL.md`](../../skills/physics-research-first/SKILL.md).

RADIANT v2 research, repair, benchmark, and owner-local real-training plan:
[`openspec/changes/radiant-v2-research-and-training/`](../../openspec/changes/radiant-v2-research-and-training/).

## Product definition

Three user-facing workspaces share the same underlying engines:

- **Experiment Lab:** define tasks, datasets, models, physical knowledge, objectives, optimization, and controlled ablations.
- **Scientific Discovery:** estimate parameters, test equations, quantify sensitivity and identifiability, search for relationships, and maintain evidence-backed hypotheses.
- **Agricultural Digital Twin:** reconstruct state, simulate process trajectories and scenarios, forecast outcomes, and produce spatial products with uncertainty.

These are not separate applications. They are coordinated views over shared data, physics, modeling, experiment, evaluation, and artifact services.

## Architecture at a glance

```text
Research Studio UI / API / CLI
             |
Research Workspace & Hypothesis Registry
             |
Experiment Orchestrator ---- Experiment Registry / Artifact Store
             |
Task + Model + Objective + Physics composition
             |
Data Platform | Feature Engine | Physics & Knowledge Engine
             |
Dataset adapters / manifests / observation & forcing stores
             |
HLS L30/S30 | Sentinel-1 | Weather | Boundaries | Reference products
```

The implementation is a **modular monolith**: clear internal boundaries, one deployable application, no premature microservices or distributed infrastructure.

## Non-negotiable design rules

- Dataset-specific assumptions live in adapters and profiles, never in the scientific core.
- No hard-coded farm count, sensor list, date range, band order, CRS, or file layout in model code.
- Every run is tied to immutable dataset, target, split, configuration, source, and environment manifests.
- Tasks, architectures, physics integration strategies, losses, optimizers, and metrics are independently composable.
- A model can run without physics; physics can be tested without a neural model.
- Baselines are first-class models, not informal scripts.
- Evaluation operates on prediction-level records and preserves grouping dimensions.
- Synthetic and real-data evidence remain separate.
- A failed or negative experiment is recorded, not silently discarded.
- GUI state never becomes the source of scientific truth; specifications and manifests do.
- CPU-first is a product constraint, not an excuse to weaken scientific controls.
- Existing experiments are preserved and wrapped before any migration or deletion.

## Current working scope

The initial operational profile is the current 32-farm KSC subset and the verified five-year archive. Sensor families may include HLS Landsat (L30), HLS Sentinel-2 (S30), Sentinel-1, and weather. This is a **default profile**, not a permanent platform limitation. Adding a new sensor, crop, region, or dataset should require a new adapter/profile and validation, not a rewrite of the engines.

Do not assume all listed sensors have complete, aligned, valid coverage. Availability and quality are properties of each dataset manifest and run.

## Implementation boundary

This blueprint defines contracts and target behavior. The first implementation milestone should audit existing code, define interfaces, create a thin vertical slice, and prove reproducibility. It must not create every proposed module or GUI page at once.
