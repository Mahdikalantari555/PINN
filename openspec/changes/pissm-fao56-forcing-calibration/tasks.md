# Tasks (`pissm-fao56-forcing-calibration`)
- [x] 7.1 Implement FAO-56 root-zone balance (`water_balance.py`) + tests (rain-free depletion, rain reset, irrigation effect, USDA-SCS Peff, sugarcane Kc, input validation).
- [x] 7.2 Per-cycle fit rebase in D2/D5 + FAO-56 on-the-fly forcing from tensor daily drivers (`--forcing`, default `fao56`).
- [x] 7.3 Student-t IRLS + soft α prior + covariance handling; `sigma_b=None` supported (non-gated); fixed 0.033 for gates; t₀.₉₇₅,dof critical for D3; multi-point envelope + legacy side-by-side (non-gated).
- [x] 7.4 D5 two-class harvest mask (default 45 d) + SWIR16-rise strict controls (≥ +0.08) + `FAR_unmasked`/`n_harvest_masked_alerts` reported.
- [x] 7.5 D7/D8 gated score kept pre-registered (unweighted); stress-weighted variant retained as non-gated diagnostic only (rejected for gate: neg-arm FAR 0.92).
- [x] 7.6 Suite green (45 passed, RuntimeWarning-as-error compatible).
- [x] 7.7 **Full 32-field harness re-run 2026-12-08** (`geo` env, 47 pytest passed, 41.31 s, `Research/21_G2_Feasibility_Report.md` regenerated from `82f3367`; evidence `scratch/results/local_run/d2_d8/d2_d8_evidence.json`, masked FAR 0.595 / unmasked 0.601, D3 CIs 30/30 finite, D2 finite CI 370/370). Pre-fix report superseded.
- [ ] 7.8 Owner signs G2 note (accept gates as ratified / reject / fallback) referencing the NEW evidence. No G3 action.
- [ ] 7.9 Optional: if per-cycle fits reveal systematic kc/Zr bias, record in `Research/19_` open questions — do NOT edit FAO-56 defaults silently.
