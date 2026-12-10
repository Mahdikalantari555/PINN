# RADIANT v2 Requirements

## Requirement: Physics evidence before implementation

Every physical process, observation operator, physical prior, and physics-informed loss MUST have a completed evidence dossier before implementation. The dossier MUST include traceable sources, equation, variable definitions, units, assumptions, validity domain, calibration status, uncertainty, identifiability, numerical method, and falsification tests. Missing evidence MUST block physical implementation or keep it disabled and explicitly unvalidated.

### Scenario: New equation proposed
- GIVEN an agent proposes a new growth, water, energy, radiative-transfer, or radar equation
- WHEN implementation is requested
- THEN the agent first researches primary/authoritative sources, records the evidence dossier, performs dimensional analysis, and defines tests
- AND no production/default physics code is changed until the dossier is reviewed.

## Requirement: Machine-enforced physics dossier compliance

The repository MUST maintain an explicit registry of physics-sensitive implementation paths. A pull request that changes a registered physical equation, process, observation operator, prior, or physics-informed objective MUST include an updated/reviewable evidence dossier and architecture record, or an explicit reviewed scientific waiver. A missing dossier MUST fail the automated compliance check before merge.

### Scenario: Physics code changed without dossier
- GIVEN a pull request changes a registered physics-sensitive file
- WHEN the compliance check runs
- THEN it MUST fail unless the matching dossier and required architecture update are present and validated.

## Requirement: Versioned, adaptable data profile

RADIANT MUST load observations and forcing through versioned dataset profiles/adapters. Model and physics code MUST NOT hard-code farm count, file paths, sensor list, date range, band order, CRS, or source-specific scaling. Every token and forcing series MUST retain timestamp, units, QA, provenance, masks, and source hashes.

### Scenario: Archive layout changes
- GIVEN the archive changes its directory or Zarr layout but preserves the declared variables
- WHEN a new adapter/profile is supplied and contract tests pass
- THEN the model and process engine MUST remain unchanged.

## Requirement: Asynchronous state-space semantics

The system MUST distinguish daily process propagation, acquisition-time observation likelihoods, and posterior state updates. It MUST NOT invent daily satellite observations from sparse acquisition dates.

### Scenario: Irregular acquisitions
- GIVEN L30 and S30 observations arrive on different dates
- WHEN the state is propagated and observations are assimilated
- THEN each sensor likelihood is evaluated only at its true acquisition time and with its own QA/geometry contract.

## Requirement: Identifiable state and parameter space

RADIANT MUST use the smallest latent state/parameter set supported by the declared observation and forcing channels. It MUST diagnose identifiability and report identifiable parameter combinations separately from individual parameters. Unidentifiable parameters MUST be fixed, tied, removed, or reported as unresolved; they MUST NOT be interpreted physiologically.

### Scenario: PROSAIL parameter inversion
- GIVEN broad-band HLS observations and a high-dimensional PROSAIL parameter vector
- WHEN the model is configured for inversion
- THEN it MUST refuse free estimation of all parameters unless an independent identifiability gate passes.

## Requirement: Correct modality fusion

Every enabled modality MUST contribute its actual observed values through a modality-specific encoder or observation likelihood. A sensor ID embedding alone MUST NOT count as sensor fusion.

### Scenario: Sentinel-1 input path
- GIVEN an S1 token with valid VV/VH, incidence angle, orbit, QA, and provenance
- WHEN S1 is enabled
- THEN VV/VH values MUST affect the encoder/posterior and the observation likelihood, with sensitivity and ablation tests proving the path is live.
- AND if Stage-2 provenance/geometry is absent, S1 MUST remain disabled and the run MUST report why.

## Requirement: Physical integrity of state transitions

All state transitions MUST preserve declared units, bounds, signs, conservation relationships, and limiting cases. Continuous daily fluxes and discrete event jumps MUST be separate. Ordered parameters MUST be constrained by construction.

### Scenario: Water-balance transition
- GIVEN a no-event water-balance fixture
- WHEN one daily transition is computed
- THEN precipitation, ET, drainage, runoff, storage change, and any boundary flux MUST close to the declared tolerance; missing irrigation or soil properties MUST not be silently assumed.

### Scenario: Canopy removal
- GIVEN a positive canopy-removal event
- WHEN the event jump is applied
- THEN live canopy state MUST decrease and residue state MUST increase according to a sourced, unit-consistent transfer fraction.

## Requirement: Causal inference and forecast separation

Smoothing, causal nowcasting, and true forecasting MUST be distinct APIs and evaluation tasks. Causal outputs through cutoff t MUST be invariant to later observations. True forecasts MUST not use future satellite observations or future reanalysis presented as known forcing.

### Scenario: Future observation perturbation
- GIVEN two input sequences identical through cutoff t but different after t
- WHEN causal nowcast is run
- THEN outputs through t MUST agree within the preregistered numerical tolerance.

## Requirement: Reproducible model comparison

All candidate architectures and physics-coupling arms MUST use identical target rows, split manifests, masks, seed policy, and comparable compute budgets. Strong baselines MUST be first-class. Reports MUST preserve prediction-level outputs and paired uncertainty.

### Scenario: Physics contribution
- GIVEN a data-only model and a matched physics-informed model
- WHEN evaluated on the same held-out observations
- THEN the report MUST provide paired metric differences, confidence intervals, ablation details, and cost; a gradient test alone MUST NOT count as evidence of improvement.

## Requirement: Owner-local real-data training

The change MUST include an executable owner-local training/evaluation workflow for the verified real HLS archive. It MUST support chunked reads, CPU resource limits, checkpoint/resume, early stopping, multiple seeds, prediction-level outputs, and immutable run manifests. It MUST train only after the required R0–R4 gates, data/split preflight, explicit RADIANT-specific owner authorization, and independent `READY TO TRAIN` audit are recorded.

### Scenario: Local archive available
- GIVEN the owner-local HLS Zarr and all required manifests pass hash, schema, QA, unit, coverage, and split checks
- AND R0–R4 are PASS
- AND owner authorization and independent audit are recorded
- WHEN the owner runs the documented `train-real` workflow
- THEN a real-data training run MUST produce checkpoints, logs, manifests, predictions, baseline comparisons, and a report under the ignored run root.

### Scenario: Missing authorization or invalid data
- GIVEN any required gate, source hash, forcing, split, or authorization is absent
- WHEN `train-real` is requested
- THEN the command MUST fail closed with `BLOCKED` and MUST NOT write a real-data metric or checkpoint.

## Requirement: Honest evidence claims

Self-supervised real-data reconstruction MUST be reported as reconstruction of held-out satellite observations only. It MUST NOT be presented as validation of latent biomass, LAI, soil water, crop stress, yield, or management events without independent field references.

### Scenario: Real-data result without field labels
- GIVEN a completed held-out HLS reconstruction run and no Stage-3 field labels
- WHEN results are reported
- THEN claims MUST remain at L2 relative satellite-observation evidence and explicitly state the unavailable field validation.
