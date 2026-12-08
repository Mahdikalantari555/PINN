# Design (`pissm-fao56-forcing-calibration`)

## Boundary conditions honoured
- Staged contract: Stage 1 forcing exists ONLY from verified era5 daily passes; anything else aborts upstream (builder unchanged, not bypassed).
- Continuous-time dynamics unchanged (`integrate_B`, OU stress, senescence gate); `Q·Δt` propagation still enters via process variance of the OU term; observations remain acquisition-only (`L_d = 1`).
- `causal_nowcast_early` vs `true_forecast_risk` separation untouched (no forecast claims made here).
- Identifiability unchanged: fits report `κ×α` product with CI; raw κ–α degeneracy is D1(F1), not a D2 failure.
- `causal_residual_at` invariant ε ≤ 1e−6 enforced by existing test (kept).

## Key decisions
1. **Irrigation is unknown** → FAO-56 rainfed = **upper bound** on stress. It is used (a) as on-the-fly forcing in tensor-based fits, (b) labelled `upper_bound: true, irrigation: absent` in every fit's metadata, and (c) never silently presented as measured stress. If the estate is irrigated, forcing is structurally wrong and the honest lever is Stage-3 records — stated in every downstream report.
2. **Per-cycle rebase** fixes a real defect: pre-fix, multi-cycle fields were fitted as ONE logistic from day 0, not per cycle. Now acq is rebased per candidate cycle (growth re-initializes from b0=0.05 at cycle start).
3. **Robust likelihood**: Student-t ν=5 downweights gross residuals (cloud/glint outliers); the soft α prior (0.15) prevents α bound-hugging on sparse cycles; `σ_b=0.033` fixed (independent HLS QC, Research/16_) — self-estimated σ̂ is supported (`sigma_b=None`) but rejected for gates (coverage erratic 0.47–0.75 across seeds).
4. **D3 coverage is NOT tunable and was not tuned.** t₀.₉₇₅,dof is the standard small-sample critical value (textbook, not gate-selected). On the frozen single-point cell the estimator over-covers (coverage ≈ 1.0) → the upper bound of `[0.88, 0.98]` fails. This is a property of a well-specified synthetic (fit ≈ exact), reported as-is; no anti-conservative adjustment is applied to force the band. Under-coverage appears only with per-trial σ̂ (0.70–0.75), also reported.
5. **D5 two-class separation (not a threshold change)**: confirmed reset (reset_detect + high/medium + SWIR16 rise ≥ +0.08) ⇒ alerts in [cycle start, +45 d] are harvest-classed and excluded from stress FAR; `FAR_unmasked` and `n_harvest_masked_alerts` are both printed in the report. FAR ≤ 0.05 frozen threshold unchanged.
6. **Stress-weighted anomaly rejected for the gate**: in the rain-free synthetic ladder the `s_fao56` weight is a monotone time ramp; it inflates the phenology-shift negative arm (FAR ≈ 0.92 vs 0.05 budget) without adding discrimination. Kept as a non-gated diagnostic (`AUPRC_pissm_stress_weighted_diagnostic`); may be re-evaluated on real fields where `s_fao56` tracks actual rainfall.
7. **A2 comparator is untouched** — beating or losing to A2 is the AC-20 question; no PISSM weighting is allowed to make that comparison unfair.

## Risks
- FAO-56 Kc/Zw defaults are indicative; field-specific calibration impossible without irrigation/Kc data → the forcing must never be quoted as agronomic truth.
- Over-coverage (D3) masks any real bias on harder cells → multi-point envelope included in evidence (bias 0.3–1.3%, coverage 0.5–1.0).
- Harvest-mask window (45 d) is a design choice; sensitivity = report unmasked FAR always.
