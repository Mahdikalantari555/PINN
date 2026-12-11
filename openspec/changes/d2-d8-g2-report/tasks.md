# Tasks (`d2-d8-g2-report`)
- [x] 4.1 Implement split manager (LOFO 32 + LOYO 6 × ≥30 d buffer) + holdout freeze manifest. — `scratch/d2_d8_harness.py::split_manager`; training pool excludes a documented holdout field/year.
- [x] 4.2 Implement D2 profile-likelihood CI check on training folds. — identifiable set (log κ·α, γ_sen, φ_sen) only; raw κ–α degeneracy reported as expected D1(F1), not a gate.
- [x] 4.3 Implement D3 synthetic re-simulation (≥30 trials default; zarr-cadence sparse acquisition) + bias/coverage. — `d3_parameter_recovery` (seed 0).
- [x] 4.4 Implement D4 saturation census + D6 held-out dual-date table (one residual pair per dual date, 57 dates × 32 fields). — `d4_saturation_census`, `d6_cross_sensor`; D6 residuals documented as in-sample coherence.
- [x] 4.5 Implement injection ladder S1–S6 + phenology negative arm + A2 baseline. — `d7_d8_injection_ladder`; negative-arm FAR calibrated from positive arms, not its own scores.
- [x] 4.6 Implement G4/G5 (harvest-vs-stress window-level FAR; thermal TOA-BT-proxy admission) + alert budget. — `d5_g4_negative_controls`, G5 branch in `d7_d8_injection_ladder`.
- [x] 4.6b AC-16 future-perturbation invariance ≤ 1e−6. — `ac16_invariance`.
- [ ] 4.7 Generate `Research/21_G2_Feasibility_Report.md` from the **full 32-field run** (owner-executed command in `todo.md` Priority 2). Generator `scratch/report_g2.py` verified on smoke; artifact is produced by the full run, not by the agent.
- [ ] 4.8 Owner G2 meeting; record verdict in `Research/20_`-style note (accept/reject/blocked) and ledgers. No G3 action.

- [ ] 4.9 Implement the registered A2 comparator as a multi-year, training-fold-only AGDD/DAE-aligned empirical expected-growth surface with causal residual scoring and an explicit OU residual model. Do not relabel the legacy pre-onset magnitude z-score as A2; do not reuse the existing AC-20 scores as evidence for the registered comparison. Requires a newly registered benchmark before any verdict run.

- [ ] 4.9b Resolve the A2 coordinate discrepancy (`DOY-V` in §8 versus `DAE` in §15), verify the cited method, and implement a pixel-level data adapter with independently verified emergence anchors and auditable AGDD. Prototype `scratch/a2_agdd_baseline.py` is not accepted as protocol-complete.
