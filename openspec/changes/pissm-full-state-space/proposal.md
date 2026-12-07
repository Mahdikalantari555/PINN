# Full Daily PISSM Integrator (`pissm-full-state-space`)

**Change ID:** `pissm-full-state-space`  
**Status:** implementation complete (2026-12-07); real-data acceptance belongs to `d2-d8-g2-report`.  
**Claim ceiling:** **L2**.

## Staged data contract
Stage 0 zarr/QC outputs now; Stage 1 forcing slot accepts `s_prior` when tensor exists; Stage 2/3 unused.

## Why
The reduced logistic fit is not a model of canopy dynamics across ratoon cycles, and the scratch shortcut cannot support D2/D3. This change implements the actual daily equations and a CPU-feasible fit with honest uncertainty handling.

## What Changes
- `scratch/pissm_full.py`: daily integration of `(B, φ, s)`; `stress_ou_step` (saturating OU), `integrate_B`, bounded `(κ, α, γ_sen, φ_sen)` fit via `scipy.least_squares` with `pinv` covariance fallback, product-identifiability reporting, per-cycle CLI driven by `cycles.csv`, Stage-0 `s_prior=0` default, heuristic proxy estimator `estimate_s_prior_from_obs` explicitly labelled non-GT.
- `causal_residual_at(...)` uses only observations `≤ k`; verified ε=1e−6 future-perturbation invariance in tests.
- Unit tests: monotonic noiseless growth, stress slows growth, product recovery on sparse cadence, future perturbation invariance, proxy sign check.

## Non-Goals
- No real-data feasibility verdict; no D2–D8 run here; no production packaging; no Stage-3 claims; no `metric/LAI/ST_B10`.
- No BOCPD arm in this change; it is compared only inside `d2-d8-g2-report` if at all.

## Authorization gates
G0 APPROVED · G1 GRANTED · G2 NOT EVALUATED (later change) · G3 FORBIDDEN.
