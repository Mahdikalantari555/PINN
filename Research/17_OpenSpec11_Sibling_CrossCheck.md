# OpenSpec 1.1 — Sibling Capability Cross-Check

**Date:** 2026-12-07
**Type:** `[design-only]` documentary cross-check — no code executed, no results produced.
**Scope:** Compare `../thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md`
(sibling capability, frozen L2 study, git `8e99f51c`) against
`openspec/changes/pinn-identifiability-first-gates/references/external-capability-delta.md`
(this change's reference). This closes todo item `§A` "OpenSpec 1.1 sibling cross-check".
**Boundary:** Read-only. Neither the sibling spec, its detector, checkpoints, splits, cycle table,
nor any archived result was edited or rerun.

---

## 1. Method

Both documents were read in full and requirement-by-requirement. For each sibling requirement the
table records whether the PINN `PISSM`/M0 pathway **keeps** it, **strengthens** it, or **must not
inherit** it. Line references below are 1-based from the two source files at the date above.

---

## 2. Agreements (keep / strengthen)

| # | Sibling requirement (spec.md) | PINN position (delta.md) | Verdict |
|---|---|---|---|
| A1 | Fail-closed archive admission; read-only consumption; no production/checkpoint edits (L9–L11) | Preserved requirements (L98–L104): "existing archive admission, holdout isolation, and provenance requirements SHALL remain in force"; "production detector and frozen checkpoint integrity" | **Keep, identical intent** |
| A2 | Missing/hash-mismatched file aborts, no synthetic fallback, no silent `--smoke` (L13–L15) | Same fail-closed stance; staged contract (`AGENTS.md`) requires `absent`, never fabricated, for missing extensions | **Keep** |
| A3 | Zero thermal/evaporative circularity — no `LST`/`ETa`/`CWSI` as input, target, or threshold calibration (L17–L19) | `AGENTS.md`: model-derived products must never be both input and validation reference; "no `METRIC`-as-input"; `Stage 0` thermal is TOA BT, not LST | **Keep, strengthened** (extends to model-derived proxies of the same forcing family) |
| A4 | Causal vs retrospective separation; causal at `t` independent of `>t`; retrospective `operational: false` (L29–L31) | MODIFIED causal protocols (L71–L77): `causal_nowcast_early` excludes `y_{t+1:T}`; `true_forecast_risk` requires published `w_fcst_{t+1:t+h}`; retrospective non-operational | **Keep, strengthened** (adds forecast-weather anti-leakage) |
| A5 | Future-perturbation invariance `max |diff| < 1e-6` (L33–L35) | Frozen `AC-16` (`Research/15_`) `ε = 1e−6` future-perturbation test | **Keep, identical tolerance** |
| A6 | Publication-ready report fields: `data_source`, `git_sha`, `seeds`, `n_fields`, `n_observations`, `date_range`, `validation_ladder_rung: "L2"`, `stress_ground_truth: "absent"` (L54–L56) | `AGENTS.md` reproducibility minimum + claim-level labeling; L2 ceiling until `Stage 3` | **Keep** |
| A7 | Whole-field spatial holdouts + post-cutoff exclusion before any fitting/normalization/training/calibration (L9–L11) | Preserved: "Fail-closed holdout isolation (`LOFO` + `LOYO` + paired `L30/S30` holdout)" (L100) | **Keep, strengthened** (adds paired-sensor and ±30 d LOYO buffer per `Research/15_`) |

---

## 3. Conflicts / assumptions that must NOT transfer

The delta file explicitly lists four deprecated assumptions (L16–L25). Each is mapped below to the
concrete sibling requirement that carries it and to the PINN replacement.

| # | Sibling requirement carrying the assumption | Deprecated assumption | PINN replacement (delta.md) |
|---|---|---|---|
| C1 | Branch A RUE model: "`GDD_cum` from `t_start`" (L23) | Exact crop-cycle boundaries mandatory; `t_start` origin | MODIFIED admission (L29–L47): use actual zarr acquisition dates; propagate latent state without SOS/POS/EOS; 159-row cycle table is noisy auxiliary duration evidence only; never fabricate boundaries; preserve `Q·Δt` |
| C2 | Branch A: "Seven RUE parameters are fitted directly" (delta L20; sibling L23 implies fitted curve) | Seven directly fitted RUE parameters | MODIFIED dynamics (L49–L62): identifiable reduced `κ = ε_RUE × fPAR_max`; report censored / partially identifiable parameters on saturation |
| C3 | Branch A: "predicted `NDVI_phys`" (L23, L27); E3 `E3_physical_rue` (L42) | Branch A output defined as physical NDVI | MODIFIED dynamics (L49–L62): latent state `(B_{p,t}, φ_{p,t}, s_{p,t})` + bounded causal vigor `α_{f,c}`; NDVI becomes an observed channel, not the state |
| C4 | Branch A: "daily-integrated" RUE, "integrated forward" (L23, L25–L27) | Daily dynamics tied to `t_start` | MODIFIED dynamics + sparse likelihood (L49–L69): continuous-time transition separated from sparse observation likelihood (`L_d = 1` on missing days), gap-aware `Q·Δt` (bounded OU); no artificial daily satellite observations |
| C5 | E1 climatology: DOY median/MAD and GDD-binned median/MAD (L40) | DOY/GDD-binned as the *strongest* empirical reference | Staged comparator (L79–L89): `A2` stage-aligned baseline (`Zhao 2025`) is primary; `DOY/OU` retained only as a fallback when a mechanistic term fails `D2`/`D3` |
| C6 | Five-arm E1–E5 matrix (L37–L48) | Fixed five-arm design | Staged comparator (L79–L89): `PISSM`, `PISSM + BOCPD`, `A2`, internal `Stage 1 EnKF`; `true_forecast_risk` arm needed for genuine forecast claims (`Research/12_`, `15_`) |
| C7 | Stage-gated phenology: penalty-free negative slopes after `GDD_cum > 1450 °C·d` (L46–L48) | Fixed GDD senescence threshold as the harvest rule | `AGENTS.md` / `Research/14_`: physical `SWIR`/`NDTI` harvest-reset impulse + `φ_min` + pending 2-date / `≥ 35%` swath rule; no rigid `≥ 2` consecutive-pass rule; no `≥ 2` consecutive pass over cloud gaps |
| C8 | `GDD_cum > GDD_sen` monotonicity gate (L27, L47) | `t_start`-anchored thermal clock | `AGDD` from cardinal `9/32/45 °C` forced by declared `Stage 1` weather, without exact cycle boundaries (`MEMORY.md` §2, `Research/14_`) |

---

## 4. Reconciliation notes

- **Finding 29 / E1–E7 results stay valid as L2 history.** The delta preserves "Existing historical
  `E1–E7` / Finding 29 results and provenance (`8e99f51c`)" (L102). The sibling study is a completed
  L2 study on the 490-field archive, which is **not** PINN data; its numbers are context only.
- **`Research/14_` trap note resolved.** `Research/14_PISSM_Mathematical_Formulation.md` L174
  flagged that the delta repeated "there is no meteorological archive in the data" and "forecast
  has no exogenous input". The current delta (L31–L37, L75–L77) already reads "declared weather/S1
  extensions only when explicitly verified with provenance (`Stage 1`/`Stage 2` per
  `PINN/AGENTS.md`)" and requires published `w_fcst_{t+1:t+h}` for `true_forecast_risk`. No stale
  wording remains in the delta file; the correction recorded in `Research/14_` is satisfied.
- **No cross-repo edit.** Per the delta header (L3–L14), amending the sibling capability requires a
  separate OpenSpec change in `thesis_implementation`. This document does not authorize or perform
  one. No file under `../thesis_implementation/` was modified.

---

## 5. Evidence & claim boundary

- **Sources read:** `../thesis_implementation/openspec/specs/physics-hybrid-growth-anomaly-study/spec.md`
  (56 lines), `openspec/changes/pinn-identifiability-first-gates/references/external-capability-delta.md`
  (109 lines), `Research/14_PISSM_Mathematical_Formulation.md` (trap note L174).
- **Claim level:** `[design-only]` documentary comparison. It asserts only what the two documents
  say; it introduces no experimental result, no metric, and no new data.
- **Residual risk:** this cross-check is a human-readable reading, not an automated conformance
  test. If the sibling spec or the delta file changes, rows above must be re-verified against the
  new line numbers.

---

**Artifact:** `/home/mahdi/RS/Thesis/PINN/Research/17_OpenSpec11_Sibling_CrossCheck.md`
**All statements trace to the two cited source files — no fabrication.**
