# Proposal: Scientific Research Studio

## Why

The repository contains valuable but partially independent experimental scripts, physics implementations, data adapters, synthetic experiments, and model prototypes. Without shared contracts, experiment definitions, dataset provenance, and evaluation protocols, comparisons are difficult to reproduce and scientific claims can become coupled to a particular script, architecture, or dataset layout.

The project needs a reusable Research Platform for Physics-Informed Remote Sensing that can support multiple research tasks and future datasets without rewriting its scientific core.

## What changes

- Establish a modular-monolith architecture with clear domain, application, adapter, and interface boundaries.
- Define versioned contracts for datasets, observations, targets, tasks, models, physics modules, objectives, evaluation protocols, and experiment runs.
- Introduce dataset profiles and adapters so new sensors, farms, regions, and archives can be added without hard-coded assumptions.
- Establish a Physics and Knowledge Engine independent of model architectures.
- Establish a model-agnostic experiment runner, registry, artifact store, and reproducibility manifest.
- Define scientific validity requirements for splits, leakage prevention, target provenance, uncertainty, and matched comparisons.
- Provide a phased path toward scientific discovery, simulation, digital twin, GUI, and an intelligent research assistant.
- Preserve and integrate existing repository experiments through wrappers and characterization tests.

## Initial scope

The first operational profile is the current 32-farm KSC MPC archive (approximately five years), subject to verification through the data audit. Candidate sources include HLS L30/S30, Sentinel-1, weather, farm boundaries, and available reference products.

The first vertical slice is a CPU-first NDVI reconstruction benchmark with immutable dataset/split manifests, persistence and interpolation baselines, one small learned baseline, prediction-level outputs, and reproducible artifacts.

## Out of scope for the first increment

- Full GUI and desktop application.
- Distributed execution and microservices.
- Exhaustive architecture/model zoo.
- Broad RADIANT training.
- Full digital twin and all process modules.
- Automated symbolic discovery at scale.
- Real-world stress-detection claims without independent validation.
- Expansion to 490 farms.
- Destructive migration or deletion of legacy scripts.

## Expected outcome

The repository gains a stable scientific foundation that can answer: what was tested, on which data, with which target and split, using which model and physical knowledge, at what cost, and with what uncertainty? New tasks and datasets can then extend the platform through adapters and registries rather than rewrites.

## Success criteria

- Existing work remains available and is integrated incrementally.
- Dataset-specific assumptions are isolated in profiles/adapters.
- Experiment specifications are validated and reproducible.
- Baselines and candidate models share evaluation protocols.
- Physical contributions can be isolated through controlled ablations.
- All scientific outputs carry provenance and limitations.
