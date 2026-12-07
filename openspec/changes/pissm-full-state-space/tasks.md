# Tasks (`pissm-full-state-space`)
- [x] 3.1 Daily integrator + OU stress + senescence gate (`scratch/pissm_full.py`).
- [x] 3.2 Bounded least-squares fit + approximate covariance + product-identifiability reporting.
- [x] 3.3 Stage-0 forcing default (`s_prior=0`) + labelled heuristic proxy estimator.
- [x] 3.4 `causal_residual_at` + synthetic invariance test (ε ≤ 1e−6).
- [x] 3.5 Unit tests green (growth, stress slowdown, product recovery, proxy monotonicity).
- [ ] 3.6 Add per-cycle runner consuming `cycles.csv` (CLI flag already present); validate runtime on 32×cycles.
- [ ] 3.7 Synthetic benchmark sweep (κ×α×noise×cadence) producing `synthetic_d3.json`; hand to Change 4.
- [ ] 3.8 Replace proxy `s_prior` with Stage-1 `s_prior` after `stage1-tensor-after-fetch` lands.
