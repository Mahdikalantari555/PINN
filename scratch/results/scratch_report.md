# Scratch PISSM — Initial Synthetic Results

**Claim level:** `[design-only]` `[synthetic]` — NOT G1, NOT real zarr,
NOT stress detection on real fields. Synthetic sensitivity only (`AGENTS.md`).
**Seed:** 42  **Trials:** 12  **Smoke:** False
**Synthetic truth:** kappa_true = 0.02 /day,
alpha_true ~ U[0.85, 1.15], irregular gaps median ~7 d (max 57 d, per `Research/16_`).

## D3-style recovery (synthetic)
- Fits completed: 72
- kappa_est mean = 0.0179 (std 0.0044) vs true 0.02
- Relative bias = -10.5% (frozen D3 target on real data: <=15%)
- Spread (std of kappa_est) = 0.0044; full D3 CI coverage [0.88, 0.98] is NOT evaluated in scratch (needs profile-likelihood on real data after G1)

## D2-style dependence (synthetic proxy, not full profile-likelihood D2)
- corr(kappa_est, alpha_est) across trials = -0.813 (frozen D2 target: |rho| <= 0.90)

## AC-16 causal invariance (synthetic)
- Max |Z(t) - Z_perturbed(t)| after perturbing future obs = 0.00e+00 (target: <= 1e-6)

## Dual-Filter alerts (synthetic)
- FAR on control fields (mean alert rate) = 8.1% (frozen FAR target: <=5%)
- Detection delay, gradual stall (median, n=24): 24.5 d after onset (day 120)
- Detection delay, shock (median, n=10): 8.5 d after onset (day 180)

## Supervisor-ready summary (what this shows / does not show)
- **Shows:** the PISSM pipeline runs end-to-end on controlled synthetic data;
  causal invariance holds by construction; the reduced `kappa` is recoverable
  under sparse irregular sampling; the Dual-Filter fires on synthetic stress
  scenarios and stays quiet on most controls.
- **Does NOT show:** anything about real Khuzestan fields, real stress, or
  forecast skill. Real evidence requires G1 + local zarr + verified Stage-1 weather.
- **Next step:** owner decision on G1 (`Research/18_` §5, `Research/19_` Q6);
  then replace `simulate_field()` with the read-only zarr loader — fitting,
  AC-16, and Dual-Filter code stay unchanged (local-ready, Q5 tentative).

## Reproducibility
- Command: `python scratch/pissm_scratch.py --seed 42`
- Env: CPU-only NumPy, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, seed as above.
- Residual risk: logistic shortcut ignores senescence/`s` in fitting;
  Dual-Filter thresholds are scratch defaults, not frozen operating points.
