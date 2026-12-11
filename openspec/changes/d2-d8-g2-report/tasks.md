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

- [ ] 4.9 Implement and validate the registered pixel-level A1/A2 baseline arms on the real MPC archive; retain training-fold-only fitting, raw residuals, and the separately labelled OU innovation extension. Do not reuse historical AC-20 scores. Requires a newly registered benchmark before any verdict run.
- [x] 4.9b Resolve the coordinate ambiguity: DOY, DAE and AGDD are distinct alignment arms; A2 is split into A2-DAE and A2-AGDD. OU is a PINN-project extension, not a Zhao et al. method claim. Evidence and implementation boundary: `Research/43_A2_AGDD_DAE_Prototype.md`.
- [x] 4.9c Implement read-only pixel-level L30/S30 extraction with per-pixel QA, sensor/date merge, manifests and hashes; integrate into local Stage-0/Stage-1 runner.
- [x] 4.9d Implement a vectorized WISE-style green-up candidate detector and per-pixel A1-DOY/A2-DAE/A2-AGDD runner with held-out year, training-only baseline and no-extrapolation behavior.
- [ ] 4.9e Validate WISE anchor coverage and cadence on actual KSC/MPC archive; assess crop-domain transfer and one-cycle-per-year assumption.
- [ ] 4.9e1 Audit per-field training-only S30-to-L30 red/NIR calibration support, coefficients, RMSE and fallback frequency on the real archive; do not interpret mixed-sensor trends without this audit.
- [ ] 4.9f Verify weather units/base temperature and run the complete archive pipeline; register a new benchmark and obtain owner review before any gate/verdict change.
- [x] 4.9g Draft the separate pixel A1/A2 benchmark protocol; it is a preregistration draft, not an approved G2 gate: `Research/44_Pixel_A1_A2_Benchmark_Protocol.md`.

- [x] 4.9h Implement a separate past-only trailing-polynomial/MACD green-up mode, irrevocable first-confirmed anchor selection, confirmation-gated A2 scoring, and synthetic prefix-invariance tests. This is a PINN-project extension, not published WISE.
- [ ] 4.9i Validate online anchor coverage, cadence sensitivity, and detection behavior on the actual KSC archive before operational early-warning claims.
