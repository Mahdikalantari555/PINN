# cycle-reset-segmentation Specification
## Purpose
Produce candidate crop-cycle boundaries for PISSM fitting and D5 confusion analysis.
## Requirements
### Requirement: Candidates only, never truth
All outputs SHALL be labelled `[design-only] [unvalidated]`; no output may be cited as ground-truth harvest date without Stage-3 confirmation.
### Requirement: Deterministic, seeded smoothing
The detector SHALL use fixed-window centered smoothing with edge padding; no stochastic steps without seed.
### Requirement: Minimum span & range guards
If total span < 180 d or SAVI range < 0.10, the tool SHALL emit one `single_cycle`/`low` record rather than fabricate resets.
### Requirement: Ambiguity reporting
The report SHALL include counts by method and confidence and list fields with zero candidates.
## Scenario: No resets found, multi-year span
- WHEN no candidate passes thresholds over ≥ 720 d with range ≥ 0.10
- THEN output `fallback_annual` windows for each covered calendar year, confidence `low`
