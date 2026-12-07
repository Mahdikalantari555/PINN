# PISSM FAO-56 Forcing + Calibration (`pissm-fao56-forcing-calibration`)

**Change ID:** `pissm-fao56-forcing-calibration`  
**Status:** implemented 2026-12-07 (synthetic-verified in `scratch/`); supersedes part of `pissm-full-state-space` heuristics. **Real-data re-run of `d2-d8-g2-report` is owner-executed** (Research/21 regeneration required — the existing report is stale).  
**Claim ceiling:** **L2**. No production promotion; `G3` forbidden; `G2` not evaluated by this change.

## Staged data contract
- Stage 0 verified zarr (unchanged).
- Stage 1: 864 daily `et0`/`precip` series (32 fields, era5 pass) drive a FAO-56 root-zone balance; `s_prior` in tensor remains `NaN` (builder unchanged); harness computes forcing on the fly.
- Stage 2/3: unused. No `METRIC`, no `LAI`, no `ST_B10`.

## Evidence that motivated this change (full 32-field run, 2026-12-07)
`Research/21_G2_Feasibility_Report.md` (owner machine): `D3=FAIL`, `D5_G4=FAIL`, `D7_D8=FAIL`; `D2/D4/D6/AC16=PASS(owner to ratify)`. Code inspection showed the pre-fix harness fitted every cycle with `s_prior = zeros` and a pinv covariance at fixed σ_b.

## What Changes
1. `scratch/water_balance.py` (new): FAO-56 root-zone balance (`Dr`, `Ks`, `s_prior = 1 − Ks`); USDA-SCS Peff; indicative sugarcane Kc on normalized cycle progress; explicit irrigation slot (`irrigation_known=False` default — **rainfed upper bound, irrigation unknown for this estate**).
2. `scratch/pissm_full.py`: `likelihood="student-t"` IRLS (ν=5) + optional soft `α ~ N(1.0, 0.15)` ridge; estimated-variance covariance; `sigma_b=None` MAD self-estimate supported; `stress_weighted_anomaly()` helper (reported, non-gated); `causal_residual_at` semantics unchanged (AC-16 holds).
3. `scratch/cycle_reset.py`: `swir_rise_ratio()` helper (multi-signal reset confirmation for D5 strict controls).
4. `scratch/d2_d8_harness.py`: per-cycle fit rebasing (acq relative to each cycle start); `--forcing {fao56|zeros}` (default `fao56`); `--stress-gain`; `--harvest-mask-days`; D3 with t₀.₉₇₅,dof CIs + multi-point non-gated envelope + legacy side-by-side; D5 two-class harvest mask with `FAR_unmasked` transparency and SWIR-strict controls; D7 student-t prefix fits (gated score unchanged, pre-registered form); AC16 unchanged; thresholds untouched.
5. `scratch/report_g2.py`: renders an "Improvements active in this run" block (evidence, not verdict).
6. `scratch/test_pissm_improvements.py`: 12 synthetic tests (all pass; full suite 45 passed).

## Non-Goals
- No threshold edits; no gate verdicts issued by code; no production packaging; no EVI2/S30 promotion; no irrigation *estimates* invented (absent is a label, not a filled value).
- Stress-weighting is deliberately NOT part of the gated D7 score (see design.md §4).

## Authorization gates
G0 APPROVED · G1 GRANTED (Option A) for read-only diagnostic execution · G2 = owner decision on re-run evidence · G3 FORBIDDEN.
