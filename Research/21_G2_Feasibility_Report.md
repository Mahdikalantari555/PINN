# 21 — Stage-1 / PISSM Diagnostic Feasibility Report (D1–D8)

**Generated:** 2026-12-08T06:37:00.343877Z · **mode:** full · **git_sha:** `82f336792e2ef59f5f5e294a46318fa55eb04130`
**Claim ceiling:** [Stage-1 diagnostics — L2 ceiling; G2 owner decision pending; G3 forbidden]

> **G2: owner decision pending.** This report presents evidence against the frozen thresholds; it does **not** declare the model accepted or rejected. Any `PASS(owner to ratify)` below is a machine comparison, not a verdict. **G3 production implementation remains forbidden.**

## 0. Provenance & run manifest

- Command: `scratch/d2_d8_harness.py --tensor scratch/results/local_run/stage1_tensor/tensor.npz --csv scratch/results/local_run/timeseries/field_timeseries.csv --out scratch/results/local_run/d2_d8 --report Research/21_G2_Feasibility_Report.md --d3-trials 30 --inject-trials 8`
- Env: `{'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}` · Python `3.11.18` · wall `41.31 s`
- Tensor: `scratch/results/local_run/stage1_tensor/tensor.npz` sha256 `42e752a4c24b82d7174810fa4cabe155f28d824f4f7afd9d5e613093fc0ae60f`
- Observations: `scratch/results/local_run/timeseries/field_timeseries.csv` sha256 `1af653a7f0f725fc41f2a4b333158821f107b3da0b763b6a96659856481d9215`
- Thresholds: **frozen**, source `Research/15_Evaluation_Protocol_And_Preregistration.md §1 (frozen 2026-12-06)` — none edited in this run.
- Integrator backend: `numba-jit` (JIT parity-checked against the pure-Python reference; no dynamics re-implemented).
- Seeds: D3=0, injection=1; split manager LOFO (32) + LOYO (6, ≥30 d buffer).
- Fields evaluated: 32 of 32 (mode `full`).
- **Improvements active in this run** (all evidence-labelled; thresholds unchanged):
  - `forcing`: fao56 (rainfed upper bound; irrigation unknown for this estate)
  - `fit`: student-t IRLS (nu=5.0) + soft alpha~N(1.0,0.15) prior; sigma_b=0.033 fixed (Research/16_ QC); t_{0.975,dof} critical for D3 CIs
  - `d2_per_cycle_rebase`: True
  - `stress_weighted_anomaly_gain`: 2.0
  - `d5_harvest_mask_days`: 45
  - `d5_strict_controls`: confirmed = reset_detect high/medium AND SWIR16 rise >= +0.08 when SWIR present; FAR_unmasked reported alongside
  - `d3_multi_point_envelope`: reported, non-gated; D3 gate remains the frozen single-point cell
  - `irrigation`: absent — FAO-56 stresses are upper bounds; Stage-3/irrigation records needed for definitive forcing

## 1. Gate summary (frozen thresholds vs measured)

| Diagnostic | Measured | Frozen threshold | Machine label |
|---|---|---|---|
| D2 parameter dependence | max\|ρ\|=0.930; finite CI 370/370 | \|ρ\|≤0.9, finite CI | FAIL |
| D3 recovery / coverage | bias=0.003; coverage=1.000 (n=30) | bias≤0.15; cov∈[0.88,0.98] | FAIL |
| D4 saturation | 0.000 active days saturated | ≤0.25 | gate=PASS(owner to ratify) |
| D6 cross-sensor | r=0.993 (1824 pairs) | r≥0.85 | gate=PASS(owner to ratify) |
| D5/G4 FAR & budget | FAR=0.595; alerts/season=2.66 | FAR≤0.05; ≤2.0/season | FAIL |
| D7/D8 AC-20 | ΔAUPRC=-0.138; Δdelay(PISSM−A2)=12.92 d | ΔAUPRC≥0.03 or Δdelay≤-5.0 d | FAIL |
| Phenology negative arm | FAR=0.890 | FAR≤0.05 | FAIL |
| G5 thermal admission | ΔAUPRC=0.000; rel gain=0.001; delay=-0.153 d (BT proxy) | ΔAUPRC≥0.0, MDM≥0.05 or Δ≤-2.0 d; D6 r≥0.85 | FAIL |
| AC-16 invariance | max|Δ|=0.0e+00 | ≤1e-06 | gate=PASS(owner to ratify) |

## 2. D1 analytical status (carried from Research/15 §3)

- **D1 is an analytical proof**, not a run result: κ and α are non-identifiable up to B rescaling (F1); only the product κ·α is identifiable. D2 therefore evaluates the identifiable set (log product, γ_sen, φ_sen). Raw κ–α correlation (0.7438) is the expected F1 degeneracy, not a D2 failure.
- **D2 FAIL attribution:** identifiable pairs {'log_product|gamma_sen': -0.3181, 'log_product|phi_sen': 0.3431, 'gamma_sen|phi_sen': -0.9297}; raw-set pairs {'kappa|alpha': 0.7438, 'kappa|gamma_sen': -0.285, 'kappa|phi_sen': 0.3119, 'alpha|gamma_sen': -0.3423, 'alpha|phi_sen': 0.3434, 'gamma_sen|phi_sen': -0.9297}. The gate exceedance is dominated by `gamma_sen|phi_sen` (|ρ|=0.930), not by the κ–α reparameterization degeneracy.
- `k_VPD` / `f_W` are **absent** in the causal fetch (no humidity/VPD variable was downloaded), so no causal water-stress forcing was fitted. Stage-1 `f_W` remains unvalidated.
- `s_prior` is NaN in the raw tensor (no ready-made product); D2 fits were forced on-the-fly by FAO-56 rainfed root-zone balance (per-fit modes: fao56) — an UPPER BOUND with `irrigation=absent`, not ground truth. D3, D5/G4 (CSV has no daily weather), and the D7/D8 **gated** score still use `s_prior=0` (Stage-0 core); the FAO-56 synthetic shape feeds only the non-gated stress-weighted diagnostic. No proxy is silently substituted.

## 3. D3 synthetic recovery detail

- 30 forward simulations, zarr-cadence sparse acquisition (gaps 5/7 d median, 35/57 d tail (Research/15 §1)); median relative bias **0.003**, 95% CI coverage **1.000** (30/30 finite CIs).
- These are synthetic-parameter recovery statistics, **not** stress-detection performance and **not** field ground truth (L2 ceiling).

## 4. D4 / D6 / D5–G4 detail

- D4 saturation definition: `b_from_savi(SAVI) >= 0.90 (SAVI >= 0.64), active-season days only`; 0 fields exceed 25% saturation.
- D6: 1824 one-per-date residual pairs across 1824 field-dual dates; none: one (L30,S30) residual pair per dual date per field. Caveat: 32 fields are one contiguous estate unit (D1 limit); residuals are in-sample per-sensor fits, so r measures coherence of fitted state mismatch, not forecast skill.
- D5/G4: 153 confirmed-reset negative controls; 91 windows with a late alert (FAR = fraction of confirmed-reset windows with >=1 late STRESS alert after the harvest mask). pre-maturity non-residue drops remain flagged, not Stress.

## 5. D7/D8 injection ladder & G5 thermal branch

| level | kind | n | AUPRC (PISSM) | AUPRC (A2) | ΔAUPRC | Δdelay PISSM−A2 (d) | FAR |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 | gradual | 8 | 0.775 | 1.000 | -0.225 | 19.125 | 0.056 |
| 0.5 | shock | 8 | 0.774 | 1.000 | -0.226 | 17.875 | 0.056 |
| 0.5 | onedate | 8 | 0.012 | 0.007 | 0.005 | 8.000 | 0.056 |
| 0.5 | phenology_shift_negative | 8 | absent | absent | absent | absent | 0.056 |
| 1.0 | gradual | 8 | 0.810 | 1.000 | -0.190 | 17.625 | 0.056 |
| 1.0 | shock | 8 | 0.718 | 1.000 | -0.282 | 9.750 | 0.056 |
| 1.0 | onedate | 8 | 0.016 | 0.007 | 0.009 | 13.500 | 0.056 |
| 1.0 | phenology_shift_negative | 8 | absent | absent | absent | absent | 0.056 |
| 1.5 | gradual | 8 | 0.843 | 1.000 | -0.157 | 12.750 | 0.056 |
| 1.5 | shock | 8 | 0.774 | 1.000 | -0.225 | 11.625 | 0.056 |
| 1.5 | onedate | 8 | 0.006 | 0.007 | -0.000 | 22.125 | 0.056 |
| 1.5 | phenology_shift_negative | 8 | absent | absent | absent | absent | 0.056 |
| 2.0 | gradual | 8 | 0.757 | 1.000 | -0.243 | 6.000 | 0.056 |
| 2.0 | shock | 8 | 0.836 | 1.000 | -0.164 | 7.375 | 0.056 |
| 2.0 | onedate | 8 | 0.011 | 0.007 | 0.004 | 12.250 | 0.056 |
| 2.0 | phenology_shift_negative | 8 | absent | absent | absent | absent | 0.056 |
| 2.5 | gradual | 8 | 0.819 | 1.000 | -0.181 | 8.750 | 0.056 |
| 2.5 | shock | 8 | 0.772 | 1.000 | -0.227 | 9.875 | 0.056 |
| 2.5 | onedate | 8 | 0.007 | 0.007 | 0.001 | 18.125 | 0.056 |
| 2.5 | phenology_shift_negative | 8 | absent | absent | absent | absent | 0.056 |
| 3.0 | gradual | 8 | 0.786 | 1.000 | -0.213 | 11.125 | 0.056 |
| 3.0 | shock | 8 | 0.823 | 1.000 | -0.176 | 14.875 | 0.056 |
| 3.0 | onedate | 8 | 0.011 | 0.007 | 0.004 | 11.750 | 0.056 |
| 3.0 | phenology_shift_negative | 8 | absent | absent | absent | absent | 0.056 |

- A2 reference: B z-score vs pre-onset baseline (stage-aligned comparator). Thermal branch caveat: L30 lwir11 TOA BT proxy, NOT LST/CWSI; admission also requires D6 r>=0.85.
- Negative-arm FAR uses a threshold calibrated only on the water/heat arms (ref=0.696); it is not computed from the negative arm's own scores.
- Injections are generated by equations distinct from the PISSM growth solver (AC-18); the phenology-shift arm carries **no** vigor loss and must not alert.

## 6. Limitations & mandated fallbacks

- **Estate replication:** all 32 fields belong to one contiguous estate; LOFO/LOYO gains are not independent spatial replication (D1 limit). Cohort support floor is n≥15 valid fields; all 32 available, but geographically correlated.
- Gaps with Δt>45 d are `unassessable_gap` (no confident call); observed max gaps reach 57 d in this zarr.
- If D3 coverage falls outside [88%,98%], real-data D3 is excluded from the headline and the mandated fallback is `DOY/AGDD + OU` → `A2` (Research/15 §5.5).
- No independent field stress labels exist (Stage 3 absent); correlation and synthetic recovery are **not** diagnostic accuracy. No water-vs-salinity separation is claimed.
- L30 `lwir11` is TOA brightness temperature, **not** LST or CWSI; the G5 branch is a cohort-relative ΔT proxy only.
- **AC-20 metric saturation:** A2's z-score reaches AUPRC 1.000–1.000 on the gradual/shock injection arms (amplitude-shift deviations), so `ΔAUPRC ≥ +0.03` cannot be met there by any method scored ≤1.0; the 1-date arm has A2 AUPRC 0.007–0.007 and ΔAUPRC -0.000–0.009. The `Δdelay ≤ −5 d` criterion is the informative one and also FAILs. A non-saturating injection/baseline design must be pre-registered before any AC-20 claim.

## 7. Owner decision block

**G2: owner decision pending.** Ratify or reject each machine label above in a separate signed note (Research/20-style). If any gate is FAIL, apply its frozen fallback; do not lower thresholds. **G3 not authorized.**

*Report generated 2026-12-08T06:37:41.274230Z from `scratch/d2_d8_harness.py`; no result in this document was hand-entered.*
