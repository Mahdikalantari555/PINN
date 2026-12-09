# 26 — Low-Label Physics-Informed Learning: Idea Triage and Staged Plan

**Status:** proposal for owner review. Not a pre-registration, not a gate, no claim upgrade.
**Date:** 2026-12-09
**Scope:** the ten research ideas supplied by the owner ("PINN with scarce labels in remote sensing").
**Claim ceiling:** L2. `G2` verdict (`Research/23_`) and fallback `DOY/AGDD + OU → A2` stand unchanged; `G3` remains forbidden.
**Rule:** any real-data evaluation of the growth core requires an owner-signed pre-registration amendment (OpenSpec `physics-informed-growth-model` Phase 8).

---

## 1. What actually exists (the baseline this plan must fit)

Verified from the repository on 2026-12-09:

| Asset | State | Evidence |
|---|---|---|
| HLS L30/S30 zarr, 32 fields, 2020-01-05 → 2025-12-30 | verified Stage 0 | 315 L30 / 317 S30 scenes, 575 unique dates, 57 dual-sensor dates (`Research/16_`) |
| Weather tensor (ERA5 / ERA5-Land / IFS + Previous Runs) | verified Stage 1 | `Research/22_`, `scratch/results/local_run/stage1_tensor/` |
| Sentinel-1 GRD VV/VH | declared Stage 2, fetched for the ET experiment | `scratch/s1_provenance.json` |
| NDVI gap-fill experiment E1–E2 (+ LOYO script) | real data, L2 | `scratch/results/gapfill/metrics.json`: 2025 holdout MAE 0.020262, R² 0.9792 (n = 3519) — **superseded LOYO claim**: true LOYO excludes held-out year and yields 0 valid rows (AGDD resets yearly; cross-year gaps > 60 d). Thermal-time LOYO comparison not supported. |
| ET emulator | real data, L2 emulation of a model product | holdout MAE 1.26 / R² 0.833 vs ridge 1.39 / 0.805 and Kc prior 2.03 / 0.506 |
| Mechanistic growth core M0 | equations only, synthetic, `[design-only]` | `scratch/pissm_growth_core.py`, 17 tests |
| PISSM-Full state-space model | rejected at G2 | `Research/21_`, `Research/23_` |
| Field labels: harvest, irrigation, ECe, biomass, yield | **absent** (Stage 3) | `AGENTS.md` data contract |

Test suite on the owner machine: 73 passed (run 2026-12-09).

**Consequence:** the only real supervision available is (a) held-out observed spectral indices, and (b) model-derived products such as METRIC ETaDaily. There are no ground-truth stress or yield labels.

---

## 2. Critical correction to the proposed priority

The supplied ranking puts **Physics-Informed Semi-Supervised Learning** first, then RUE+Phenology, ET, Few-Shot, Active Learning.

That ranking does not fit the data situation:

- **Ideas 1, 2, 7, 8 all require labelled examples.** Semi-supervised learning needs at least a small labelled set; few-shot needs a few labels per task; transfer needs labelled targets in the new domain; active learning needs an expert who can label the pixels it selects. This project has **zero** field labels. No amount of physics creates a label.
- The only "labels" on disk are **model-derived**: METRIC ETaDaily (the ET target), and CWSI-style proxies. Training on those is emulation of another model, not supervised learning about the crop. Using them and then reporting accuracy against the same product is circular. This is already the honest reading of the ET emulator, and it stays at L2.
- Therefore the proposed "priority 1" is **not executable now**. It becomes executable only after Stage 3 (field records: irrigation, harvest, ECe, biomass/yield), or as a **synthetic label-scarcity simulation** that says nothing about real fields.

What *is* executable without labels is the part the owner's own "main proposal" already points at: **reconstruction and estimation with physical constraints**, because those are evaluated against withheld real observations.

So the plan reorders the ideas by what can be defended, not by popularity.

---

## 3. Idea-by-idea triage

Legend: **feasible now** = can run on existing verified data; **evaluation** = how the result can be checked without labels.

| # | Idea | Needs | Feasible now | Evaluation | Verdict |
|---|---|---|---|---|---|
| 1 | Physics-informed semi-supervised | small labelled set + unlabelled | No (0 labels) | none honest | Blocked → synthetic or post-Stage-3 |
| 2 | Physics-informed few-shot | a few labels per field/task | No | none honest | Blocked |
| 3 | Physics-based self-supervision | physical growth relations only | **Yes** | masked observed index | **Core of the plan** |
| 4 | RUE-informed network | PAR/FPAR proxy, RUE bounds | **Yes**, with caveat | masked observed index; RUE not identifiable from NDVI alone | **Core**, restricted to a bounded prior |
| 5 | Phenology-aware PINN | AGDD / thermal time (Stage 1) | **Yes** | phase-stratified residuals | **Core**, but `f_W` stays `absent` |
| 6 | Multi-sensor physics-informed | L30+S30 already; S1 declared | Yes, but weak | cross-sensor agreement (r = 0.993 already) | **Deprioritise**: S1 gave no gain (−0.021 MAE) in the ET test; needs a waterlogging-specific hypothesis first |
| 7 | Transfer with physical constraints | labelled target farm/crop | No | none honest | Blocked |
| 8 | Active learning + PINN | expert labeller | No | none honest | Blocked |
| 9 | Physics-informed ET estimation | ET target + energy-balance terms | **Yes** | comparison to METRIC (a model product, not truth) | **Second priority**, keep as emulation, never call it validation |
| 10 | Physics-informed NDVI reconstruction | existing E1 data | **Yes** | held-out observed NDVI | **First priority** |

Two further constraints that the triage must respect:

- **`f_W` cannot be claimed.** Stage 1 has `s_prior = NaN`; there is no soil-water balance. Any water-limitation factor is a placeholder until a water balance is built and pre-registered. Writing `f_W` into a figure as implemented would be a claim violation.
- **RUE is not separately identifiable** from a single spectral index at farm scale. It can enter as a bounded prior/penalty, not as an estimated parameter with a confidence interval.

---

## 4. Revised priority order

### P0 — Data correctness before any model claim (blocking)

Two defects found in the current preparation path:

1. **Indices are computed from median bands, not as median of per-pixel indices.** `scratch/local_tools/field_timeseries.py:44-51` takes the median of red/NIR/SWIR first, then computes SAVI/EVI2/NDMI from those medians. This is not the field median of the index and biases the target, especially at partial canopy cover.
2. **The "LOYO" script is not leave-year-out.** `scratch/gapfill_leyo.py:28-64` states "Every year 2020-2025 is held out in turn; neighbours come from the remaining observations", but the neighbour search never excludes the held-out year. Every point is reconstructed from neighbours on both sides regardless of year. The `by_year` table groups results by year; it does not hold a year out. The paired AGDD-vs-calendar result is therefore a **within-sample interpolation comparison**, not a LOYO generalisation test. `MEMORY.md:5` and `done.md` currently label it "LOYO" — that label must be corrected before it is cited.

Neither defect invalidates the direction of the existing E1 result, but both mean the current numbers are not yet the numbers the thesis should quote. Fix, re-run, and keep old outputs clearly separated.

### P0 — Physics-informed reconstruction (ideas 3 + 4 + 5 + 10)

The defensible core: reconstruct a withheld spectral index using neighbouring real observations plus physical structure.

- Physics enters as constraints, not as a black box: bounded growth rate per thermal time, monotone biomass accumulation outside harvest resets, phenology-phase-aware tolerance, RUE as a bounded prior.
- Evaluation: held-out observed NDVI at short / medium / long gaps (1–15, 16–30, 31–60 d), true LOYO, and a **separate block-masking experiment** that hides consecutive dates. Single-point and block reconstruction must never be presented as the same thing.
- This directly produces the committee-defensible claim: *a physics-constrained reconstructor beats calendar interpolation at long gaps, evaluated on withheld real observations.*

### P1 — ET estimation (idea 9)

Extend the existing emulator, but keep three labels explicit: target = METRIC ETaDaily (model product), result = emulation, ceiling = L2. To be worth more than now it needs an independent check — for example, agreement with an energy-balance closure or with withheld meteorological conditions — not another comparison to METRIC.

### P2 — Multi-sensor (idea 6)

Only after a specific hypothesis (waterlogging / structure across cloud gaps) and a pre-registration. The existing S1 ablation is negative; repeating the same experiment with more S1 features is not a research contribution.

### P3 — Label-efficiency family (ideas 1, 2, 7, 8)

Executable **only** as:
- a synthetic simulation of label scarcity (honest, `[design-only]`, no real-field claim), or
- real work after Stage 3 acquisition.

Active learning additionally needs a labelling interface and an expert; that is a platform project, not a modelling one.

---

## 5. Phased execution

| Phase | Work | Deliverable | Gate / claim |
|---|---|---|---|
| A (blocking) | Fix pixel-level index computation; store `prev_date`, `next_date`, `sensor_sources`, `sensor_count`, per-index valid fractions; implement true LOYO; re-run E1 | corrected `field_timeseries.csv`, `metrics.json`, corrected ledger wording | no new claim; old numbers marked superseded |
| B | Add the constraint stack (phenology phase, bounded growth rate, RUE prior, harvest reset) to the reconstructor | `pinn_growth_recon.py` + ablation | L1/L2; pre-registration amendment before quoting real-data model results |
| C | Block-masking experiment | separate artifact and figures | L2 |
| D | ET emulator extension with one independent check | updated metrics + explicit emulation label | L2 |
| E (conditional) | Synthetic label-scarcity study for semi-supervised / few-shot / active learning | `[design-only]` report | no real-field claim |
| F (post-Stage-3) | Real semi-supervised / transfer / active learning | only after labels exist | L3+ |

---

## 6. Evaluation protocol (non-negotiable)

- True leave-year-out and leave-field-out; report the split composition.
- Baseline set fixed in advance: calendar interpolation, linear-in-AGDD, ridge on the same features, the frozen A2 fallback.
- Paired bootstrap confidence intervals; report `better_frac`, not only the mean.
- Report results by gap bin and by phenology phase; no pooled number alone.
- Single withheld point ≠ reconstructed continuous gap; block masking is a separate experiment.
- No selection of fields or gaps by model performance. Representative fields are chosen by coverage and gap distribution before looking at errors.
- Every figure distinguishes observed / reconstructed / predicted / conceptual with different line styles.
- Targets that are model products (METRIC ETa, CWSI proxies) are always named as such in the caption, never as observations or truth.

---

## 7. Risks and stop conditions

| Risk | Why it matters | Mitigation / stop |
|---|---|---|
| Circularity | Training on METRIC then scoring against METRIC | Always label as emulation; add a non-METRIC check or drop the claim |
| Missing water balance | `f_W` and any drought statement are unsupported | Keep `f_W` `absent`; do not plot it as implemented |
| One contiguous estate | 32 fields are not independent | Say so in every generalisation claim; no farm-transfer claim |
| "PINN" naming | Physics is a fitted `Kc(SAVI)` prior + residual MLP | Call it physics-constrained / physics-regularised unless a real PDE/process residual is enforced |
| Label scarcity framing | Semi-supervised work with no labels is empty | Blocked until Stage 3; synthetic study labelled design-only |
| Noise in small gains | ET vs ridge gap is small (1.26 vs 1.39 MAE) | Paired CIs; no significance claim without them |

**Stop conditions:** any proposal that requires labels not on disk, any result quoted before the index/LOYO fixes, any figure that mixes observed and predicted series, any claim above L2 without signed pre-registration.

---

## 8. Mapping to the current OpenSpec change

| This plan | `physics-informed-growth-model` |
|---|---|
| Phase A (data correctness) | Phase 1–2 (data audit, feature extraction) |
| Phase B (constraint stack) | Phase 5–6 (mechanistic growth, physics-informed learning) |
| Phase C (block masking) | Phase 8 (validation, pre-registered) |
| Phase D (ET) | Phase 6 + 8 (separate target, emulation label) |
| Phase E/F (label scarcity) | Phase 9 (applications), gated by Stage 3 |

---

## 9. Immediate next actions

1. Fix `field_timeseries.py` to per-pixel indices and add valid fractions; document the target change.
2. Fix `gapfill_leyo.py` to a true year holdout; correct the "LOYO" wording in `MEMORY.md` and `done.md`.
3. Re-run E1 and archive the old metrics as superseded.
4. Draft the pre-registration amendment for the constraint-stack reconstructor (Phase B) before any real-data model result is quoted.
5. Only then start the constraint stack.

---

## 10. What this plan deliberately does not do

- It does not claim a PINN in the PDE sense.
- It does not use METRIC as truth.
- It does not start semi-supervised, few-shot, transfer, or active learning before labels exist.
- It does not change any gate, threshold, or the `G2` verdict.
