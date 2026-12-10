# 08 — Discovery, Simulation, and Agricultural Digital Twin

## 1. Purpose

This layer turns the platform from a predictor benchmark into a scientific environment for inference, process simulation, and hypothesis testing. It must reuse the same data, physics, model, and experiment contracts.

## 2. Scientific Discovery Engine

### Parameter estimation

Support:
- bounded optimization;
- multi-start fitting;
- profile likelihood;
- bootstrap uncertainty;
- Bayesian inference as an optional later capability;
- parameter sharing/hierarchical parameterization across farms where justified.

Store parameter provenance: fixed, literature-derived, calibrated, inferred, or learned.

### Identifiability

Analyze:
- structural identifiability where equations permit;
- practical identifiability under actual observation schedules;
- parameter correlation and equifinality;
- sensitivity to noise and missingness;
- observability of latent states;
- sensitivity to initial conditions.

Do not interpret a fitted parameter as a physical measurement if multiple parameter combinations explain the observations equally well.

### Sensitivity analysis

Support:
- local derivatives;
- finite-difference perturbations;
- global screening (e.g., Morris);
- variance-based methods where budgets permit;
- sensitivity by farm, phase, and forcing regime.

### Symbolic regression / equation discovery

Potential methods may include sparse regression, genetic programming, and constrained symbolic search. The discovery workflow must:
1. define candidate variables and dimensional units;
2. define admissible operators and complexity budget;
3. split discovery and validation data;
4. prevent leakage across farms/time;
5. rank by predictive fit, complexity, dimensional consistency, and stability;
6. test on held-out regimes;
7. compare against known equations and simpler baselines;
8. label output as a candidate equation, not a law.

### Hypothesis registry

Each hypothesis records:
- hypothesis ID and author.
- statement and mechanism.
- supporting/contradicting evidence.
- predicted observable consequences.
- falsification criteria.
- required data and assumptions.
- experiment links.
- status: proposed, active, supported, contradicted, inconclusive, retired.
- revision history.

## 3. Simulation Engine

A simulator defines:
- state vector and units;
- initial conditions;
- process parameters;
- forcing variables and temporal support;
- integration scheme and step size;
- event transitions;
- boundary conditions;
- stochastic terms and random seed;
- output state/flux records;
- validity domain and known limitations.

Separate process simulation from sensor observation simulation. A process may generate biomass or LAI; an observation operator may generate reflectance/index/SAR-like observations. Keep both stages inspectable.

## 4. Scenario engine

Scenarios should be declarative and reproducible:
- baseline forcing;
- controlled temperature/precipitation/radiation perturbation;
- missing-observation scenarios;
- sensor schedule changes;
- parameter uncertainty scenarios;
- management/harvest events only when supported by a documented process model.

Record the perturbation magnitude, duration, affected variables, and assumptions. Do not present synthetic scenarios as observed field outcomes.

## 5. Digital Twin

The digital twin should support multiple scales:
- pixel;
- field/farm;
- temporal cycle;
- aggregate region where data support it.

Capabilities:
- ingest irregular satellite observations;
- estimate latent state with uncertainty;
- propagate state using forcing and process kernels;
- assimilate new observations when supported;
- forecast at declared horizons;
- compare scenarios;
- export maps and time series.

A twin must expose state provenance and uncertainty. Distinguish:
- directly observed;
- derived from observations;
- model-estimated;
- process-simulated;
- unavailable/unidentifiable.

## 6. Phenology-aware growth and anomaly research

Phenological context is necessary to avoid interpreting natural crop-cycle behavior as stress.

Potential phase descriptors:
- emergence/green-up;
- rapid rise;
- canopy development;
- peak/plateau;
- senescence/decline;
- harvest/reset;
- fallow/rest.

Phase detection itself has uncertainty and must be evaluated. Harvest-like decline and natural senescence must not be automatically labeled as stress. A trough/rest state is not an anomaly by itself.

An anomaly score should compare observed/estimated behavior against an expected trajectory conditioned on phase, weather, and relevant farm history. Spatial neighborhood comparisons can be supplementary, not a substitute for temporal/phenological context.

Stress detection remains a later application requiring independent labels or a transparent proxy/synthetic validation design. An anomaly score is not automatically a diagnosis of stress or its cause.

## 7. Output products

- pixel-level maps with uncertainty/validity masks;
- field/farm summaries;
- trajectories and forecasts;
- scenario comparisons;
- parameter maps only when estimates are identifiable;
- event/anomaly layers with explicit semantics;
- machine-readable prediction and state tables.

Every map must include date/time, CRS, grid, units, target/state definition, model/run ID, uncertainty, and no-data policy.
