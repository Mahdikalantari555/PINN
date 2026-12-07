# pissm-fao56-forcing Specification
## Purpose
Make the PISSM stress forcing and uncertainty calibration executable, testable, and honest after the first full D2–D8 run.
## Requirements
### Requirement: Forcing is explicit and labelled
FAO-56 outputs SHALL carry `irrigation_known=False` unless irrigation is supplied, and any artefact printed/written SHALL state `irrigation=absent, rainfed upper bound`. The tensor builder's `s_prior=NaN` SHALL NOT be filled in place; forcing is computed downstream.
### Requirement: Gates are not editable by this change
Frozen thresholds of D2–D8/AC-20 SHALL remain byte-identical to Research/15_ §1. Any output that depends on a choice made after seeing gate outcomes SHALL be labelled non-gated.
### Requirement: Causal evaluation unchanged
`causal_residual_at` fits SHALL remain prefix-only; AC-16 ε ≤ 1e−6 test SHALL stay green.
### Requirement: Two-class harvest/stress separation, reported both ways
D5/G4 SHALL report `FAR` (post-mask stress) AND `FAR_unmasked`, plus `n_harvest_masked_alerts`; suppression SHALL apply only to confirmed resets within `harvest_mask_days` of cycle start.
### Requirement: Synthetic verification before real data
Every behavioural claim of this change SHALL be covered by synthetic tests in `scratch/test_pissm_improvements.py`; real-data execution is owner-run and outside this change.
## Scenario: Rain-free 90-day synthetic is integrated with FAO-56
- WHEN ET0 = 6.0 mm/d constant, precip = 0, no irrigation
- THEN Dr grows monotonically, `s_prior[50] > 0`, and a 60 mm rain on day 50 strictly lowers Dr and s_prior
## Scenario: Irrigation supplied
- WHEN irrigation > 0 is supplied
- THEN `irrigation_known = True` and mean s_prior is lower than the no-irrigation case
