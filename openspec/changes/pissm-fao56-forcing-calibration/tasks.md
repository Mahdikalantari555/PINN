# Tasks (`pissm-fao56-forcing-calibration`)
- [x] 7.1 Implement FAO-56 root-zone balance (`water_balance.py`) + tests (rain-free depletion, rain reset, irrigation effect, USDA-SCS Peff, sugarcane Kc, input validation).
- [x] 7.2 Per-cycle fit rebase in D2/D5 + FAO-56 on-the-fly forcing from tensor daily drivers (`--forcing`, default `fao56`).
- [x] 7.3 Student-t IRLS + soft α prior + covariance handling; `sigma_b=None` supported (non-gated); fixed 0.033 for gates; t₀.₉₇₅,dof critical for D3; multi-point envelope + legacy side-by-side (non-gated).
- [x] 7.4 D5 two-class harvest mask (default 45 d) + SWIR16-rise strict controls (≥ +0.08) + `FAR_unmasked`/`n_harvest_masked_alerts` reported.
- [x] 7.5 D7/D8 gated score kept pre-registered (unweighted); stress-weighted variant retained as non-gated diagnostic only (rejected for gate: neg-arm FAR 0.92).
- [x] 7.6 Suite green (45 passed, RuntimeWarning-as-error compatible).
- [ ] 7.7 **Owner re-runs the full 32-field harness** (command in `todo.md` Priority 2; outputs regenerate `Research/21_`) and reviews both FARs + confidence intervals. The existing `Research/21_` (pre-fix code) is stale — do not cite.
- [ ] 7.8 Owner signs G2 note (accept gates as ratified / reject / fallback) referencing the NEW evidence. No G3 action.
- [ ] 7.9 Optional: if per-cycle fits reveal systematic kc/Zr bias, record in `Research/19_` open questions — do NOT edit FAO-56 defaults silently.
