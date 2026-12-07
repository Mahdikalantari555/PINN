# d2-d8-diagnostics Specification
## Purpose
Execute the frozen Research/15_ protocol and emit the signed G2 feasibility report.
## Requirements
### Requirement: Frozen thresholds only
All gates SHALL use values frozen in Research/15_ §1 (FAR≤5%, |ρ|≤0.90, D3 bias≤15% & coverage∈[88%,98%], D4≤25%, D6 r≥0.85, AC-20 ΔAUPRC≥+0.03 or Δdelay≤−5 d, c(t)≥15, Δt>45 d unassessable, ε=1e−6). No threshold may be edited in this change.
### Requirement: Training-fold discipline
D2/D3 SHALL be computed on training folds only; holdout SHALL NOT influence fitting, thresholding, or reporting.
### Requirement: Non-circular injections
Injection arms SHALL include a phenology-shift negative arm; if it alerts above FAR budget the harness SHALL mark the run FAILED.
### Requirement: Signed report, no self-verdict
`Research/21_` SHALL contain evidence tables and an explicit "G2: owner decision pending" line; the harness SHALL NOT declare the model accepted.
## Scenario: D3 coverage below 88% on synthetic folds
- WHEN coverage ∈/∉ [88%,98%] fails on synthetic re-simulation
- THEN the report marks D3 FAIL, excludes real-data D3 from the headline, and triggers fallback documentation (`A2`/`DOY-OU`)
