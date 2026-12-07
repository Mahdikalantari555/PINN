# pissm-full-state-space Specification
## Purpose
Executable reference implementation of PISSM dynamics for research diagnostics.
## Requirements
### Requirement: Bounded states
B SHALL remain in [0.01, 0.99]; s SHALL remain in [0, 1]; φ SHALL be non-negative.
### Requirement: Sparse likelihood
Fitting SHALL use observations at acquisition dates only; missing days SHALL contribute no supervision term.
### Requirement: Causal evaluation
Any residual/anomaly used for decisions SHALL be computed from observations with index ≤ k only.
### Requirement: Forcing transparency
`s_prior` SHALL be an explicit input; if absent the Stage-0 default is zeros and outputs SHALL be labelled Stage-0.
## Scenario: Future perturbation
- WHEN observations after index k are arbitrarily changed
- THEN causal_residual_at(k) SHALL change by ≤ 1e−6
