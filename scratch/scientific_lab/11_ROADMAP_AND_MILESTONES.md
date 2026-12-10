# 11 — Roadmap and Milestones

## Strategy

Build a trustworthy scientific core before a broad GUI or automated discovery agent. Each phase has a tangible deliverable and an exit gate. Work should proceed in small OpenSpec changes, not one enormous implementation PR.

## Phase 0 — Repository and scientific audit

**Goal:** establish what exists, what works, and what is scientifically defensible.

Work:
- inspect current HEAD and actual repository structure;
- inventory existing scripts, engines, data adapters, experiments, and UI;
- classify components as reuse, wrap, refactor, replace, or defer;
- verify current MPC data profile and 32-farm scope;
- audit L30/S30/S1 temporal and spatial semantics;
- audit target lineage and weather coverage;
- audit existing physics equations, units, constraints, and differentiability;
- audit RADIANT and its evaluator;
- reproduce key baseline results where data access permits;
- identify untracked/local-only artifacts and reproducibility gaps.

**Exit gate:** a source-backed integration map, verified dataset profile, known-defect list, and reproducible baseline plan exist. No implementation-wide rewrite begins before this gate.

## Phase 1 — Research Infrastructure MVP

**Goal:** run and compare a small number of valid experiments without editing scripts for each run.

Deliver:
- dataset profile and adapter contract;
- canonical observation/target records;
- immutable dataset and split manifests;
- task/model/physics/objective contracts;
- experiment YAML schema and validation;
- CLI runner;
- SQLite experiment registry;
- artifact and prediction-level output format;
- deterministic CPU benchmark;
- baseline suite for NDVI reconstruction.

**Exit gate:** two clean runs from the same manifest reproduce metrics and predictions within declared tolerance; provenance is complete; split and leakage tests pass.

## Phase 2 — Physics-Informed Modeling Benchmark

**Goal:** measure the actual contribution of physical information.

Compare:
- persistence and interpolation baselines;
- seasonal/calendar baseline;
- linear/robust baseline;
- MLP and GRU data-only;
- physics-informed features;
- physics-informed objectives;
- hybrid process model;
- selected sensor ablations.

Begin with Radiation, Thermal, and Growth kernels; add Phenology and Water only after input/parameter validation.

**Exit gate:** matched multi-seed experiments with per-farm/per-time results and uncertainty; clear positive, null, and negative outcomes.

## Phase 3 — Scientific Discovery

**Goal:** infer and test relationships, not merely optimize predictions.

Deliver:
- parameter estimation;
- sensitivity analysis;
- identifiability/observability diagnostics;
- synthetic recovery benchmarks;
- symbolic regression as an optional module;
- hypothesis/evidence registry.

**Exit gate:** candidate relationships have dimensional checks, held-out validation, complexity controls, and uncertainty/limitations.

## Phase 4 — Digital Twin

**Goal:** reconstruct and simulate crop state with provenance and uncertainty.

Deliver:
- process simulator;
- observation operators;
- state estimation and optional data assimilation;
- forecast origin/horizon contracts;
- scenario engine;
- spatial/time-series outputs.

**Exit gate:** process and observation components independently validated; state estimates are evaluated only against defensible references; forecast protocol is causal.

## Phase 5 — Research Studio GUI

**Goal:** expose stable platform capabilities through an efficient interactive workspace.

Deliver:
- dataset explorer;
- experiment designer;
- queue monitor;
- comparison workbench;
- physics inspector;
- discovery and digital twin workspaces.

**Exit gate:** GUI-generated experiment specs are equivalent to CLI specs and can be run headlessly.

## Phase 6 — Intelligent Research Assistant

**Goal:** assist—not replace—the scientific decision process.

Capabilities:
- summarize experiment evidence;
- identify contradictions and missing controls;
- propose falsifiable hypotheses;
- generate candidate experiment specs;
- estimate compute cost;
- recommend next experiments based on uncertainty and expected information gain;
- generate evidence-linked reports.

Safety and integrity:
- agent proposals require user approval before execution;
- agent cannot rewrite historical results;
- claims must cite run IDs and artifacts;
- no automatic promotion of a hypothesis to accepted knowledge;
- preserve human review and a complete action log.

## MVP acceptance checklist

- [ ] Existing code inventory and integration map completed.
- [ ] Current dataset profile is verified and versioned.
- [ ] No hard-coded 32-farm or sensor assumptions in core contracts.
- [ ] Data adapter contract tests pass.
- [ ] Experiment specification validates before queueing.
- [ ] Baselines run under locked splits.
- [ ] Prediction-level outputs are stored.
- [ ] Metrics and uncertainty are computed from the correct independent unit.
- [ ] Source, data, target, split, and config hashes are recorded.
- [ ] Clean CPU reproduction succeeds.
- [ ] Legacy scripts remain operational.
- [ ] GUI scope is deferred until the CLI vertical slice passes.

## First implementation PR

**Suggested title:** Scientific Lab M0 — Contracts and Reproducible NDVI Benchmark

In scope:
- repository/data audit report;
- dataset profile and manifest schema;
- task/model/physics/objective contracts;
- experiment specification schema and CLI validation;
- prediction record schema;
- split manifest and leakage tests;
- baseline NDVI reconstruction runner;
- SQLite metadata and artifact manifest;
- CPU smoke/integration tests.

Out of scope:
- complete GUI;
- all architecture families;
- symbolic regression;
- full digital twin;
- broad RADIANT training;
- stress detection;
- 490-farm expansion;
- automatic hyperparameter search at scale.

## Decision gates

At the end of each phase, answer:
1. What capability is now verified?
2. What evidence supports it?
3. What limitations remain?
4. Which hypothesis was supported, rejected, or unresolved?
5. What is the smallest justified next increment?
