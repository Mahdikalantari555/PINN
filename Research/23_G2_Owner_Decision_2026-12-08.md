# G2 Owner Decision Record — 2026-12-08

**Status:** `G2` **NOT PASSED** — `PISSM-Full` is **not admitted** on this estate at this time.  
**Fallback applies:** `DOY/AGDD + OU → A2` (mandated by `Research/15_` §1/§5.5 for D3/fallback conditions).  
**Claim ceiling:** **L2** unchanged. `G3` production implementation remains **FORBIDDEN** — this record grants nothing.  
**Authority:** owner direction in the agent session on 2026-12-08 ("آره ثبت کن"), recorded here per the same convention as `Research/20_`. If the owner later disagrees, supersede explicitly; never edit silently.

**Basis:** `Research/21_G2_Feasibility_Report.md` (generated 2026-12-08T06:37Z from `scratch/d2_d8_harness.py` at git `82f3367`, merged to `main` as `51598b8`; 32/32 fields, frozen thresholds, 55-min wall 41.31 s).

## 1. Machine labels and owner disposition

| Diagnostic | Measured (frozen threshold) | Machine label | **Owner disposition** |
|---|---|---|---|
| D2 identifiable-set \|ρ\| | 0.930 ≤ 0.90; finite CI 370/370; CIs finite | **FAIL** | **REJECTED.** Attributed to `gamma_sen|phi_sen = −0.930` coupling (senescence rate vs. time), not to the expected κ–α D1(F1) reparameterization (raw κ–α = 0.744). Sparse cadence (~18 acq/cycle) cannot separate these; would need hierarchical priors or a senescence reparameterization to re-test. |
| D3 synthetic recovery | bias = **0.003** ✓; coverage = **1.000** (30/30 finite CIs) | **FAIL** | **REJECTED as posed.** Bias is excellent; coverage violates the 0.98 upper bound (over-coverage on a well-specified synthetic — the fit is near-exact, intervals always contain truth). The frozen `[0.88, 0.98]` band is not satisfiable on this cell without anti-conservative adjustment, which is refused. Fallback mandated. |
| D4 saturation | 0.000 ≤ 0.25 | PASS(owner-ratify) | **RATIFIED as machine comparison only** — not evidence of feasibility. |
| D6 cross-sensor | r = 0.993 (1824 pairs) ≥ 0.85 | PASS(owner-ratify) | **RATIFIED as machine comparison only** — in-sample per-sensor residual coherence, not forecast skill; 32 contiguous fields are one estate (D1 limit). |
| D5/G4 confirmed-reset FAR | FAR = 0.595 masked (0.601 unmasked) ≤ 0.05; 2.66 alerts/season > 2.0; 91/153 controls alerted | **FAIL** | **REJECTED.** The detector raises stress alerts on most windows it has itself confirmed as resets/harvests — it does not separate ratoon vigor decline/harvest from water stress. 45 d mask does not rescue specificity. |
| D7/D8 AC-20 vs A2 | ΔAUPRC = −0.138 ≥ +0.03; Δdelay = +12.92 d ≤ −5.0 d | **FAIL** | **REJECTED.** `A2` (stage-aligned B z-score) saturates at AUPRC = 1.000 on gradual/shock arms, so the ΔAUPRC arm is non-ranking in this synthetic ladder; the informative criterion (Δdelay ≤ −5 d) also fails — PISSM alerts ~13 days **later** than A2. Benchmark saturation is a design flaw (see §3), but Δdelay's fail is decisive regardless. |
| Phenology-shift negative arm | FAR = 0.890 ≤ 0.05 | **FAIL** | **REJECTED.** The residual-magnitude detector is not phase-invariant; it alerts on pure vigor-preserving time warps. Any operational claim would breach the frozen FAR budget. |
| G5 thermal (TOA-BT proxy) | ΔAUPRC = 0.000; rel gain = 0.001; delay gain = −0.153 d | **FAIL** | **REJECTED / not admitted.** BT proxy adds nothing beyond the optical score. |
| AC-16 invariance | max\|Δ\| = 0.0e+00 ≤ 1e−6 | PASS(owner-ratify) | **RATIFIED** (necessary machinery correctness only). |

## 2. Verdict

**PISSM-Full is not validated for stress early-warning on this estate (Khuzestan sugarcane, 32 contiguous L30/S30-observed fields, HLS + Open-Meteo, Stage 0 + Stage 1).** It must not be promoted, deployed, or presented to stakeholders as validated. The mandated fallback — **DOY/AGDD + OU dynamics with A2 residual alerting** — is the only admissible research path for this data stage. Any PISSM revival requires a new pre-registered evaluation (see §4), not threshold edits.

Per frozen protocol (`Research/15_` §5.5): if `D3` coverage falls outside `[88%, 98%]`, real-data D3 is excluded from the headline and the fallback is `DOY/AGDD + OU → A2`. This record applies that fallback to the failing gates (D2, D3, D5, D7/D8, G5 are all failing; D4/D6/AC16 ratified as machine comparisons only).

## 3. Documented deficiencies found in the evaluation apparatus itself

1. **AC-20 benchmark saturation** (`Research/21_` §6): on amplitude-shift injections the A2 comparator reaches AUPRC = 1.000; no method can beat it. The ΔAUPRC criterion is non-ranking there; only the Δdelay arm discriminated, and it failed. Any future AC-20 claim requires a **re-pre-registered non-saturating benchmark** (e.g., matched-variance subtle ramps, spatial-coherence injections, multi-mode baselines) approved by the owner before results are unblinded.
2. **D3 band unsatisfiability** under a well-specified synthetic: coverage ≈ 1.0 at nominal 95% is expected when the model class contains the truth. A meaningful D3 needs a DGP with deliberate misspecification (varying parameters, stress structure the model cannot see) — not a relaxed band.
3. **D5 control definition mismatch**: "confirmed-reset windows with ≥1 late alert" tests the detector *relative to harvests*, but no negative controls exist for *stress-free natural ratoon decline*, and no independent stress labels exist at all. 91/153 windows alerted — specificity failure is established either way.
4. **Estate replication**: 32 contiguous fields, one farm block — LOFO/LOYO do not deliver geographic independence (D1 limit). All LOFO/LOYO statements remain estate-scale correlations.
5. **Irrigation unknown**: FAO-56 forcing is a rainfed upper bound; irrigation in this estate is near-certain. Any water-balance credibility requires irrigation records or Stage-3 yield/physiological data.
6. **`s_prior` never validated against anything**: it is constructed, not validated; Stage-3 records or at least harvest-fraction field notes would anchor it.

## 4. What would re-open G2 (owner-gated)

1. **Stage 3 acquisition** (highest value): irrigation schedules, harvest dates, ECe, yield/biomass. Unlocks calibration, real negative controls, L3 claims. Owner must request from the estate/mill.
2. **Benchmark re-registration** (G0 amendment, owner signature): non-saturating AC-20 design; DMS simulation with misspecification for D3; ≥200 synthetic trials.
3. **Model repairs** (each separately evaluated, never retro-fitted to the gate): reparameterize senescence to an identifiable form (e.g., half-max AGDD + slope) or hierarchical partial pooling across cycles/fields; multi-channel observation model (optical + thermal + NDMI→`s`) inside the state-space; bootstrap-t CIs on the D3 cell; a harvest-first classifier that gates the stress detector (two-stage decide); ensemble of K posterior draws for alert smoothing (kills false positives without touching FAR thresholds).
4. **Pre-registration discipline**: no improvement may be evaluated on the current evidence for verdict purposes — changes are validated on new synthetic folds, then a new full run, then a new G2 record.

## 5. Actions (owner-signed, 2026-12-08)

- [x] PISSM-Full NOT admitted; fallback `A2 / DOY-OU` recorded as the only sanctioned downstream path for this data stage.
- [x] No threshold edits; no gate lowered; no code promoted; `G3` remains **FORBIDDEN**.
- [x] `Research/21_` (2026-12-08) adopted as the authoritative diagnostic evidence; the 2026-12-07 morning report superseded.
- [x] L2 ceiling + contiguous-estate caveat.
- [ ] (Pending owner) request Stage-3 records from the estate (irrigation, harvest, ECe, yield).
- [ ] (Pending owner) decide whether to pursue benchmark re-registration (§4.2) or archive the PISSM research line at L2 with A2 as the deliverable.

## Record

- 2026-12-08 — owner said "آره ثبت کن" in the project session after the full-run evidence summary; recorded here by the agent. This note is the G2 verdict; it supersedes any earlier "pending" framing. `G3` not authorized by this record.


## 6. Post-decision audit note — comparator implementation discrepancy (2026-12-11)

A later code-to-protocol audit found that the D7/D8 harness's variable named `a2` is computed as
`abs(obs - mean(pre-onset obs)) / std(pre-onset obs)`. This is a magnitude-only pre-onset z-score.
It is **not** the registered A2 defined in `Research/06_Design_Spec_v2_Identifiable_Physics_Guided_Baseline.md`
§8/§15: a multi-year AGDD/DAE-aligned empirical expected-growth baseline with pixel-level residuals.
The harness also does not implement the OU residual model in that comparator.

This discrepancy does **not** reverse or erase the 2026-12-08 owner verdict: PISSM-Full remains
NOT PASSED and G3 remains FORBIDDEN. It does mean the historical AC-20 comparison cannot be
presented as a valid comparison against protocol A2. The previously observed slower PISSM alert
relative to the simple magnitude comparator remains descriptive evidence, but the registered
A2 superiority claim is untested. Any re-evaluation requires implementation of the actual A2,
training-fold-only fitting, causal scoring, a new benchmark registration, and a fresh run; no
thresholds are changed by this note.
