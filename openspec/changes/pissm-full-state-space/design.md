# Design (`pissm-full-state-space`)
## Decisions
1. **Daily grid, acquisition-only likelihood:** integrate daily; supervise only at `acq` days (`L_d=1` elsewhere) — matches Research/15_ §3.3.
2. **OU stress:** `s_{t+1} = s_prior + (s_t − s_prior)·e^{−Δt/τ_s}`; variance `σ_s∞²(1 − e^{−2Δt/τ_s})`; τ_s=10 d default with clamping to [0,1].
3. **Bounded vigor:** α_{f,c} ∈ [0.65, 1.35] via logit map; κ log-parameterized ∈ [0.008, 0.045]; γ_sen∈[0,0.012]; φ_sen∈[200,360] d.
4. **Stage 0 forcing honesty:** `s_prior=0` is the only numerically honest default; the NDMI/dT residual proxy exists solely to let smoke runs execute and is labelled `proxy, not ground truth`.
5. **Uncertainty:** approximate covariance via Jacobian pinv on the residual vector; κ and α reported with product emphasis when collinear; no claim of calibrated coverage until D3 runs on synthetic folds in Change 4.
6. **AC-16:** prefix fits are mandatory for causal residuals; future observations cannot enter.
## Risks
- Laplace/pinv covariance underestimates heavy tails → keep D3 coverage check in Change 4 as the arbiter.
- Prefix refits are O(k) fits per date → acceptable for 57-pair QC and ≲35 acquisitions/cycle; vectorize only if profiling demands.
