# 07 — Independent Technical Review of Specification v2

**Date:** 2026-12-05
**Status:** REVIEW ONLY. No implementation, no detector change, no cycle-row change, no training
run, no decision. No v3 is issued by this document.
**Subject:** `06_Design_Spec_v2_Identifiable_Physics_Guided_Baseline.md`
**Reviewer stance:** adversarial. The three questions are answered separately; a finding is

> **Data-contract correction (2026-12-06).** This review was written when daily weather and the 490-field archive were still allowed. The owner has since fixed the data to the zarr alone (reflectances, `lwir11`, Fmask). Section 3.1 is replaced below. F2, the termination analysis and every statement that assumes a daily weather series describe a model that cannot be fitted on the zarr; the identifiability arguments themselves are unaffected.
reported even when it weakens the proposed architecture.

## خلاصه اجرایی

سه پرسش مطرح\u200cشده را به\u200cترتیب بررسی می\u200cکنم. معادلات RUE و مشاهده از نظر ساختاری شناسایی\u200cناپذیرند: تنها حاصل\u200cضرب\u200cهایی مانند $\varepsilon_{RUE}fPAR_{\max}$ قابل تخمین\u200cاند و $\varepsilon_{RUE}$ به\u200cتنهایی معنای فیزیکی ندارد؛ واکنش VPD و پیری با برداشت هم\u200cپوشانده\u200cاند. فرمول\u200cبندی احتمالاتی اساساً درست است، ولی در نسخه دوم مشاهدات روزانه در بازگشت رو به جلو نوشته شده\u200cاند، در حالی\u200cکه مشاهدات تنها در تاریخ\u200cهای تصویربرداری وجود دارند؛ این تناقض باید اصلاح شود. مدل M0 از نظر آماری با آرکایو موجود قابل تخمین است، ولی از نظر فیزیولوژیکی شناسایی\u200cناپذیر و فاقد اعتبارسنجی خارجی است. بنابراین عنوان «فیزیک\u200cآگاه» قابل دفاع است، ولی «مدل فیزیکی اندازه\u200cگیری\u200cشده» نیست.

---

## 0. Method of this review

Checked: the equations in v2 §§4–7 and §10; the existing implementation
`thesis_implementation/src/ssl_anomaly/physics_hybrid/physics.py:240-334`; the data facts in
`01_` §6 and `04_Experiment_Basis.md` §§2, 4, 7 as they stood on 2026-12-05, and the inventory of
the archives that existed then (outside the data contract since 2026-12-06). No new
experiment was run. Statements about identifiability are analytical; statements about the
committed fit are read from the cited code and finding 29.

---

## 1. Question 1 — Are the RUE and observation equations mathematically identifiable?

**Verdict: no, not in the form written in v2. Only a reduced product of parameters is
identifiable, and two parameters are confounded with unobserved management.**

### 1.1 Scale invariance

Let $B'_d=aB_d$ with $a>0$. Away from the clip boundaries,

$$ B'_{d+1}=B'_d+(a\varepsilon_{RUE})\,fPAR(B'_d/a)\,\mathrm{PAR}_d f_T f_W(1-B'_d/a)
          -\gamma_{sen} g_{sen} B'_d $$

and any observation function can absorb the change as $g'_c(B')=g_c(B'/a)$. Thus
$(\varepsilon_{RUE},fPAR(\cdot),g_c(\cdot))$ are identifiable only up to a rescaling of $B$.
v2 §5 fixes the scale by anchoring $g_{NDVI}$ endpoints to training NDVI percentiles. That
removes the free scale in principle, but the anchor is itself fitted from the same data, so
$\varepsilon_{RUE}$ and the $g_c$ parameters remain coupled. The identifiable quantity is the
product $\kappa=\varepsilon_{RUE}\,fPAR_{\max}$ (or, at small $B$,
$\varepsilon_{RUE}fPAR_{\max}k_{fPAR}$), not $\varepsilon_{RUE}$ alone.

**F1 (required).** Reparameterise the dynamics in terms of $\kappa$, fix the $fPAR$ shape from a
cited source or absorb it into $\kappa$, and report $\kappa$ with an interval. Do not report
$\varepsilon_{RUE}$ as a measured RUE.

### 1.2 Saturation and the clip

When $B_d$ reaches the upper clip, any sufficiently large $\kappa$ gives the same trajectory, so
only a **lower bound** on $\kappa$ is identifiable from saturated periods. NDVI also saturates at
high cover, compounding this. The fraction of clipped days must be reported; if it is large,
$\kappa$ is censored. No threshold for "large" is fixed here; it must be pre-registered.

### 1.3 $k_{VPD}$ is not identifiable from this archive

No weather series is part of the data (corrected 2026-12-06), so $k_{VPD}$ cannot be estimated at all. The original argument, for the district series that existed on 2026-12-05, was that weather is one point shared by every field.
$k_{VPD}$ therefore has no cross-field variation to identify it, and VPD is strongly correlated
with season and radiation, which already enter $f_T$ and PAR. The committed least-squares fit put
$k_{VPD}$ at its lower bound $0.01$ and $gdd_{sen}$ at its upper bound (`04_` B7;
`physics.py:292-293`). That is a practical non-identifiability signature, not a physiological
estimate.

**F2 (required).** Either fix $k_{VPD}$ from literature and run a sensitivity arm, or remove it
from M0. Keep it learnable only if a profile likelihood on training data gives a finite interval.

### 1.4 Senescence is confounded with harvest

Both late senescence and harvest reduce greenness. Harvest dates are absent. In a model without
an explicit management event, $\gamma_{sen}$ absorbs the harvest signal; with a management
event fitted from the same optical drop, the two are mutually confounded. SWIR rise and
neighbourhood coherence help but are not independent labels.

**F3 (required).** Report $\gamma_{sen}$ as a *phenomenological termination rate*, not a measured
physiological senescence rate, and run an arm with and without an explicit harvest-termination
state. If the two fits disagree materially, mark $\gamma_{sen}$ unidentifiable.

### 1.5 Observation function

With 2–3 free parameters per channel and no external LAI/biomass, $g_c$ is identified only
relative to the chosen $B$ scale. No LAI product is part of the data (corrected 2026-12-06); the METRIC LAI that existed
outside this repo was a model output and could only have provided a validation residual. Multi-channel fitting helps
because NDVI, SAVI and NDMI have different soil/saturation behaviour, but it does not create an
external scale.

**F4 (required).** Constrain $g_c$ to a fixed parametric family with training-anchored endpoints,
estimate $\sigma_c$ on training data only, and report each channel's contribution to the Fisher
information. A channel with negligible information is dropped, not retained as decoration.

### 1.6 Sampling frequency

The zarr's clear-scene cadence is a median of 5 days for S30 and 7 days for L30, with longest gaps of 35 and 57 days (measured 2026-12-06). Fast
transients (the single-date dip in field 191) are aliased in Landsat and can only be studied in
the HLS subset. Process noise between acquisitions is therefore a real parameter of the
observation model, not a nuisance to be ignored.

**F5 (required).** Carry a process-noise variance $Q\Delta_d$ through gaps and report its
interval. A model without it implicitly claims the trajectory is known between acquisitions.

---

## 2. Question 2 — Is the causal phenology / HSMM formulation probabilistically correct?

**Verdict: the core construction is correct; one written inconsistency and three conceptual
gaps must be fixed before it can be called a valid causal formulation.**

### 2.1 What is correct

- Conditioning $\gamma^{prior}_{i,t}$ on $y_{i,\tau_1:\tau_{t-1}}$, $w_{\le \tau_t}$ and excluding
  $y_{i,\tau_t}$ is the right structural fix for the reviewer's circularity objection. Weather is
  exogenous; including same-day weather is legitimate for nowcasting (where a weather series
  exists; none is in the data since 2026-12-06).
- The segment weight $A_{k'k}\,d_k(\ell)\,\prod_{d=a}^{b}p(y_{d}\mid k)$ has exactly the three
  required factors. Making $\alpha$ a probability over *completed* segments means the previous
  segment's duration is included, fixing defect A of v1.
- The posterior segment formula
  $[\sum_{k'}\alpha(a,k')A_{k'k}]\,d_k(\ell)\,p(y_{a+1:b}\mid k)\,\beta(b,k)$ is consistent with
  the forward recursion. $A_{kk}=0$ for consecutive maximal segments is the standard convention;
  re-entering a state after a different state remains possible, which is needed for ratoon regrowth.

### 2.2 Defect C1 — daily emission products contradict sparse observations

v2 §7 writes $\prod_{d=b-\ell+1}^{b}p(y_{i,d}\mid k)$ over **days**, but observations exist only
at $\tau_t$ (§4). As written, the forward pass invents an emission for every day.

**Fix.** Define $L_d(k)=p(y_{i,\tau_t}\mid k)$ if $d=\tau_t$, else $1$, and replace every product
over days by $\prod_{d=a}^{b}L_d(k)$. The index $b$ stays a day index; only acquisition days
contribute likelihood. This is a mathematical correction, not a cosmetic one: without it the
duration posterior is biased toward the observation cadence.

### 2.3 Defect C2 — clock mismatch between hazards and durations

M0 hazards are per $\Delta GDD$ (`exp(-λ_k ΔGDD)`), while M1 durations $d_k(\ell)$ are in days.
They cannot be mixed in the same forward pass. Use one clock: either express everything in days
and convert the GDD hazard via observed daily GDD, or express segment length in GDD throughout.

**Fix.** Choose the day clock for the HSMM (so real-day persistence in §8 is meaningful) and
treat GDD as a covariate of the hazard, not its unit.

### 2.4 Defect C3 — nowcasting is not forecasting

$w_{\le \tau_t}$ uses reanalysis values through the acquisition day. That is valid for
retrospective scoring. An *early-warning* claim requires weather known only up to the decision
time; otherwise future reanalysis leaks into a "causal" claim (repository §8: temporal leakage).

**Fix.** Label v2's causal prior `nowcast`; create a `forecast` variant using weather up to
$\tau_{t-1}$ or an issued forecast. Only `forecast` may support early-warning language.

### 2.5 Defect C4 — a state that never sees the observation cannot track real green-up

With emissions removed from the state prior, the state advances on GDD alone. A field with a
genuinely delayed green-up will be scored against the wrong phase, producing a large residual that
is *phenological delay*, not stress. This is not a bug, but it must be declared.

**Fix.** Add a separate `phenological_shift` residual family beside the four in v2 §8, and keep
the AGDD-aligned comparator A2. A high residual under the prior must not be auto-labelled stress.

### 2.6 Defect C5 — the state must not reset the growth trajectory

If $B$ is reset by a state transition inferred from a residual, circularity returns through the
back door.

**Fix.** State transitions may change the *hazard* and the interpretation of the residual, but
they never set or reset $B$. Resets require an explicit management event with independent
evidence (SWIR, gap coherence), never the residual itself.

---

## 3. Question 3 — Is M0 estimable from the existing sugarcane archive?

**Verdict: statistically estimable, physiologically unidentifiable, and externally
unvalidated. It is a process-shaped statistical model, not a measured physical model.**

### 3.1 What the archive actually supports

| Need | Available in the zarr (corrected 2026-12-06) | Enough? |
|---|---|---|
| Optical time series | 32 fields; `L30` 315 and `S30` 317 scenes, 57 dual dates (575 unique dates), 2020-01-05 → 2025-12-30 | Yes for fitting and L30/S30 cross-sensor checks; there is no other archive |
| Daily weather forcing | None | No: no GDD, VPD, ET0, radiation or rain |
| Field attributes (variety, ratoon class) | None; only farm-boundary geometry | No stratification by variety or ratoon class |
| Replication | 32 contiguous fields in two parallel rows of one estate unit | Weak: no spatially independent holdout exists |
| Cycle starts | 159-row candidate table in `../cycles/`, two of its boundaries contradicted by the spatial check | **No** as inputs; only as noisy duration evidence |
| Thermal | `L30` `lwir11`, TOA brightness temperature, not LST | Only as a scene-relative diagnostic |
| Harvest / irrigation dates | Absent | No |
| Biomass / LAI ground truth | Absent | No |
| ECe / yield / blind labels | Absent | No |

### 3.2 The existing fit does not transfer to M0

`physics.py:241-260` builds training segments from `sp.start_date` of a cycle table of the 490-field archive (outside the data contract since 2026-12-06) and
`physics.py:284-289` fits `pred - obs_y` where `obs_y` is **NDVI**. Both decisions are now
rejected: cycle starts are disputed, and NDVI is no longer the growth state. Therefore no
already-fitted parameter value can be carried into M0 as an estimate. The committed fit proves
only that the optimisation is computationally feasible, not that M0's parameters are estimable.

### 3.3 What can be estimated, and with what caveats

- **Global reduced parameters** ($\kappa$, termination rate, observation shapes, process noise):
  estimable by hierarchical maximum likelihood across fields with per-series nuisance $B_0$,
  cross-fitted by field and year. Intervals must come from profile likelihood or field-cluster
  bootstrap, not from a single optimiser run.
- **Initial state $B_0$**: estimable only with a prior anchored at observed bare-soil percentiles.
  Using the minimum NDVI of a field-year as an anchor is biased low by noise; this bias must be
  propagated, not ignored.
- **Field-local VPD response**: not estimable (there is no weather in the data; and even with the district series of 2026-12-05, one point).
- **Physiological interpretation of $\gamma_{sen}$**: not estimable without harvest dates.
- **Absolute biomass**: not estimable; report relative $B$ only.
- **External validation**: none possible today. Internal checks only: residual whiteness,
  cross-sensor agreement on the 32 fields, spatial coherence, and controlled injection sensitivity.

### 3.4 Falsifiable acceptance criteria before any implementation

These are diagnostics, not thresholds chosen by hand. Every numeric cut-off must be fixed by the
owner before a run.

| ID | Diagnostic | Pass condition |
|---|---|---|
| D1 | Structural rank of the reduced parameter vector | Finite-rank after fixing scale; report the identifiable combinations |
| D2 | Profile likelihood on training data for each retained parameter | Finite CI; pairwise $|corr|<0.9$ (proposed), else fix or drop |
| D3 | Simulation recovery with known $\theta$ and sparse acquisition sampling | Bias within the reported CI; otherwise M0 is not estimable as specified |
| D4 | Saturation diagnostic | Clipped fraction reported; $\kappa$ reported as lower bound when censored |
| D5 | Harvest-confounding arm | $\gamma_{sen}$ stable with vs without termination state, or marked unidentifiable |
| D6 | Cross-sensor agreement (32-field HLS) | Residual patterns consistent between L30 and S30 on dual dates |
| D7 | Timing arm N4 | Daily propagation changes event detection relative to per-acquisition stepping |
| D8 | Preservation arms N1/N2/N3/N5 | Simpler or leaky variants do not beat M0 on event detection and severity |

If D2 or D3 fails, M0 is a paper model: rewrite it as a purely statistical aligned anomaly model
and drop the physiological claims. That outcome is acceptable; a false physical claim is not.

---

## 4. Cross-cutting findings

1. v2 §3 says M0 has "no neural emission" while §8 keeps an optional SSL expected-trajectory
   branch. This is consistent only if SSL is explicitly M2 and not part of M0; state it.
2. v2 §12 reports "empirical alert rate" but the operating threshold is chosen from the same
   archive. The threshold and the rate are then not independent; report the selection slice and
   the evaluation slice separately, or the rate is descriptive only.
3. The four confidence axes are well separated, but v2 gives no rule for combining them into an
   alert. Until blind labels exist, the honest output is four axes plus a threshold chosen by
   governance, not a probability.
4. The 159-cycle table remains useful as noisy duration evidence, but any use of its `start_date`
   for fitting $B_0$ would reinstate the rejected ground-truth assumption.

---

## 5. Verdict

| Question | Answer |
|---|---|
| 1. RUE + observation identifiable? | **Not as written.** Only reduced products; VPD and senescence confounded. Fixes F1–F5 required. |
| 2. Causal phenology / HSMM correct? | **Core correct, one written inconsistency (daily vs sparse emissions) and four conceptual gaps.** Fixes C1–C5 required. |
| 3. M0 estimable from this archive? | **Yes statistically, no physiologically.** Diagnostics D1–D8 must pass before calling it a physical model. |

**Recommendation:** do not implement v2. Issue a v3 that incorporates F1–F5 and C1–C5, and make
D1–D3 pre-registration gates. If D2/D3 later fail, fall back to the empirical A2 baseline rather
than strengthening the physics story.

---

## 6. Open decisions for the owner

1. Which scale anchor fixes $B$ (training NDVI percentile vs literature fPAR)?
2. Keep $k_{VPD}$ as literature-fixed sensitivity, or remove it from M0?
3. Day clock or GDD clock for the HSMM (recommendation: day clock)?
4. Accept `nowcast` label for the causal prior and reserve `forecast` for early warning?
5. Pre-register numeric values for the proposed D2 correlation floor and D4 saturation fraction.
6. Commission v3, or stop after this review?

---

## 7. Sources

- v2 specification: `PINN/06_Design_Spec_v2_Identifiable_Physics_Guided_Baseline.md`.
- v1 specification and reviewer critique: `PINN/05_...md`, conversation record 2026-12-05.
- Implemented fit: `thesis_implementation/src/ssl_anomaly/physics_hybrid/physics.py:240-334`
  (cycle-start conditioning, NDVI-as-state, Huber two-pass trimming, bound hits).
- Data facts: `01_` §6 (zarr-only table, corrected 2026-12-06);
  `../cycles/spatial_check_191_192.md`.
- Zhao et al. (2025), *IJAEOG* 139:104526 — phenological alignment and pixel-first residual.
- FAO-56 constants and Yan & Hunt temperature response — as implemented in `physics.py`.
- HSMM segment recursions written from first principles; **[UNVERIFIED]** as prior-art citation.

---

*Review only. No code, no run, no detector/cycle/pipeline/result change, no commit.*
