# 06 — Design Specification v2: Identifiable Physics-Guided Growth Anomaly Baseline

**Date:** 2026-12-05
**Status:** DESIGN ONLY — OPEN, not a decision, not implemented, not run. Claim ceiling L2.
**Supersedes:** `05_Design_Spec_Soft_Phenology_Residual_Anomaly.md` for implementation purposes.
That document stays on disk as the review record; this one is the version to evaluate.
**Trigger:** reviewer critique of v1 (same date). The architecture direction is retained; the
formulation is corrected before any code.

> **Data-contract correction (2026-12-06).** This specification was written when a daily weather series and the 490-field archive were still allowed. The owner has since fixed the data to the zarr alone, which holds reflectances, `lwir11` and Fmask. Consequences: the daily RUE dynamics of §4 (GDD, PAR, $f_T$, $f_W$), the weather-conditioned prior of §6 and the clock discussion of §7 and the AGDD-aligned comparator A2 (§8, §15) cannot be fitted or run on the zarr and stay as the record of the v2 design. §0, §3.1, §4, §5 item 3, §6.2 and the identifiability table of §13 are corrected in place.

## خلاصه اجرایی

این نسخه چهار ایراد بنیادی نسخه قبل را اصلاح می\u200cکند. نخست، مدل HSMM با فرمول قطعه\u200cای بازنویسی شده است: احتمال هر قطعه شامل انتقال، دوام و احتمال مشاهدات همان قطعه است. دوم، فنولوژی به دو برآورد تقسیم شده است: «پیشین» تنها از تاریخچه پیش از مشاهده فعلی و هواشناسی استفاده می\u200cکند و مرجع تشخیص ناهنجاری است؛ «پسین» فقط برای بازبینی آفلاین به کار می\u200cرود. سوم، متغیر رشد نهفته جدا از NDVI تعریف شده است؛ معادله RUE روی زیست\u200cتوده\u200cنمای نهفته اعمال می\u200cشود و NDVI و SAVI مشاهدات آن هستند، نه خود رشد. چهارم، قید مکانی از تابع زیان حذف شده و تنها در آمار تشخیص و اطمینان باقی می\u200cماند.

نکته اصلی این است که مدل کوچک قابل\u200cشناسایی، خط مبنای اصلی است. HSMM و SSL اجزای اختیاری هستند و تنها زمانی پذیرفته می\u200cشوند که در آزمون حذف با توان محاسباتی یکسان بهبود معنادار نشان دهند. کالیبراسیون دو خروجی جداگانه دارد: عملکرد تشخیص بر رویدادهای مصنوعی و نرخ هشدار تجربی روی آرکایو واقعی. دومی FPR نامیده نمی\u200cشود، چون نمی\u200cدانیم همه مشاهدات مرجع سالم هستند.

---

## 0. Reviewer response map

| Reviewer point | Where fixed | Change |
|---|---|---|
| **A** — HSMM recurrence mishandles previous-state duration | §7 | Replaced by segment-based forward–backward: segment weight = transition × duration × emission; filter state is a *completed* segment, so the previous duration is included by construction. |
| **B** — branch separation does not stop stage absorbing a same-day drop | §6 | Prior/posterior split; causal emission uses observations up to $t-1$ only; $\gamma^{prior}_{i,t}$ is independent of $y_{i,t}$ and $r_{i,t}$ by construction. Posterior is offline-only. |
| **C** — $V$ was a spectral index, not a growth variable | §5 | Latent $B_{i,d}$ (normalised biomass/cover) with RUE dynamics and channel observation functions $y_c=g_c(B,\psi_c)+\varepsilon$. Identifiability limits are explicit. |
| **D** — spatial loss can delete a real local anomaly | §9, §10 | $\mathcal{L}_{spatial}$ removed. Spatial evidence enters detection statistics and confidence only. An in-loss variant survives as a *negative-control* ablation, not a default arm. |
| **E** — daily equation vs irregular acquisitions | §4 | Daily state update with actual weather; observation likelihood only at acquisition dates; gaps change the propagated state and its uncertainty, never create fake observations. |
| **F** — synthetic calibration is not real-world calibration | §12 | Two separate reported outputs: synthetic detection performance and empirical alert rate on the real archive. Neither is called FPR without independent labels. |
| **Minimal model first** | §3 | M0 = identifiable physics-guided baseline; M1 (HSMM) and M2 (SSL) are optional, compared against M0 at matched capacity. |

No change to detectors, cycle rows, training pipelines, results, openspec changes or commits.

---

## 1. Scope and non-modification pledge

Same as v1 §0: `../cycles/cycles_hls_32.parquet` (159 rows) stays unchanged as L2
candidate/reference data; no detector is modified; the HLS zarr stays
read-only; cycle tables are weak duration evidence, never labels. No ET or CWSI product is
part of the data (corrected 2026-12-06).

An item marked **proposed** still needs owner sign-off and a pre-registered value. A named
method is not a decision.

---

## 2. Revised axioms

A1–A7 of v1 are retained (drops are observations, no hard segmentation prerequisite, residual
preserved, spatial context is scale evidence not a label, no arbitrary constants, circularity
is a design constraint, honest rung). Three are added:

**A8 — Small identifiable baseline first.** The minimal physics-guided model is the primary
baseline. Complexity is added only if an ablation shows a meaningful gain.

**A9 — Expected growth is conditioned on pre-observation phenology.** The state used to build
the expectation at date $t$ is a function of data strictly before $t$. Any posterior that sees
$y_t$ is offline analysis, not detection evidence.

**A10 — Spatial context is a readout, not a constraint.** No loss term rewards neighbours for
having similar residuals.

---

## 3. Model ladder: what is the baseline and what is optional

### 3.1 M0 — primary baseline, identifiable and small

| Component | M0 definition | Parameters |
|---|---|---|
| Growth state | latent normalised biomass/cover $B_{i,d}$, daily | initial $B_{i,0}$ per field/pixel, treated as a local nuisance parameter estimated from its own early training observations |
| Growth dynamics | RUE recurrence with GDD, cardinal temperature, VPD and senescence (§4); not fittable on the zarr, which has no weather (corrected 2026-12-06) | $\varepsilon_{RUE},\ k_{VPD},\ \gamma_{sen},\ gdd_{sen},\ s_{sen}$ global; $T_{base},T_{opt},T_{max}$ fixed from literature with sensitivity arms |
| Observations | $y_{i,t,c}=g_c(B_{i,t},\psi_c)+\varepsilon_{i,t,c}$ for NDVI, SAVI, NDMI, reflectance channels (§5) | 2–3 per channel, shared globally |
| Phenology | soft state-space prior driven by GDD and weather, with duration hazards fitted from training (§6.1) | $K=4$–$6$ transition hazards, no neural emission |
| Residual | $r_{i,t,c}=y_{i,t,c}-\hat y_{i,t,c}$, Huber loss on model prediction, raw residual kept for scoring | robust scale $\sigma_c$ from training MAD |
| Spatial | post-hoc local/coherent statistics (§9) | neighbourhood kernel derived from geometry |
| Loss | $\mathcal{L}_{obs}+\lambda_g\mathcal{L}_{growth}+\lambda_b\mathcal{L}_{bound}$ | dimensionless $\lambda$ from a pre-registered grid |

M0 is deliberately close to the existing `physics_hybrid` family but fixes the three defects:
latent growth variable, causal phenology, sparse acquisition timing. A public baseline set A0, A1, A2-DAE and A2-AGDD
(magnitude, DOY, DAE and AGDD alignment) is reported beside it.

### 3.2 M1 — optional HSMM state durations

Adds a semi-Markov duration model with the corrected segment formulation of §7, replacing M0's
simple hazards. Accepted only if it beats M0 on event detection and calibration at matched
compute.

### 3.3 M2 — optional SSL expected trajectory

Adds a masked temporal encoder as an additional expected-trajectory branch. Subject to the same
circularity controls and to the X0/X1 gates already recorded in `04_Experiment_Basis.md`.
Accepted only if it beats M0 and M1 on the severity ladder, not on reconstruction RMSE.

**Rule:** M0 is never skipped. An ablation that omits M0 cannot support a claim about added
value from M1 or M2.

---

## 4. Time: daily dynamics, sparse observations

Let $d=1..D$ index calendar days and $t=1..T$ index **actual acquisition dates** $\tau_t$.
Weather $w_d$ (temperature, VPD, ET0, radiation) **is not part of the data** (corrected
2026-12-06), so the daily update below has no forcing on the zarr;
optical observations exist only at $\tau_t$, with irregular gaps.

**Daily update [PHYSIO]:**

$$ GDD_d=\mathrm{clip}(T_{mean,d}-T_{base},0,T_{cap}-T_{base}) $$
$$ f_T(T)=\left(\frac{T-T_{base}}{T_{opt}-T_{base}}\right)
         \left(\frac{T_{max}-T}{T_{max}-T_{opt}}\right)^{\frac{T_{max}-T_{opt}}{T_{opt}-T_{base}}} $$
$$ f_W(\mathrm{VPD})=\frac{1}{1+k_{VPD}\max(0,\mathrm{VPD}_d-\mathrm{VPD}_{ref})} $$
$$ \mathrm{APAR}_d=\mathrm{fPAR}(B_d)\,\mathrm{PAR}_d,\qquad
   g_{sen,d}=\sigma\!\left(\frac{GDD^{cum}_d-gdd_{sen}}{s_{sen}}\right) $$
$$ B_{d+1}=\mathrm{clip}\!\left(B_d+\varepsilon_{RUE}\,\mathrm{APAR}_d\,f_T\,f_W\,(1-B_d)
          -\gamma_{sen}\,g_{sen,d}\,B_d,\ 0,\ 1\right) $$

Between acquisitions,

$$ B_{\tau_{t+1}}=F^{\,\Delta_d}\big(B_{\tau_t},\,w_{\tau_t:\tau_{t+1}},\,\theta\big),
\qquad \Delta_d=\tau_{t+1}-\tau_t $$

so a 5-day and a 20-day gap propagate different amounts of thermal time and different
uncertainty. Process noise can be accumulated as $Q\,\Delta_d$ and carried into confidence.
No satellite value is interpolated into a missing day; a gap produces no observation term.

**Causality:** $B_d$ depends only on weather up to $d$ and on a start state at or before $d$.
Future dates and externally defined cycle ends are never read.

---

## 5. Observation model: NDVI is not biomass

The reviewer's point C is accepted. $B$ is a latent, dimensionless growth/cover state, not NDVI.

$$ y_{i,t,c}=g_c\big(B_{i,\tau_t},\ \psi_c\big)+\varepsilon_{i,t,c},\qquad
   \varepsilon_{i,t,c}\sim\text{robust noise} $$

Candidate observation functions [PHYSIO/STAT], fitted on training data only:

- NDVI: saturating, soil-adjusted: $\mathrm{NDVI}=a_N+(b_N-a_N)B^{\alpha_N}$ with $a_N$ bounded
  by the training bare-soil percentile and $b_N$ by the training upper percentile.
- SAVI: same latent $B$ with a soil-background term; retained as a co-primary index because it
  corrects the bare-soil background after harvest.
- NDMI / SWIR: a separate $g_c$ capturing water/canopy structure, fitted, not assumed linear.
- Reflectance channels: optional direct $g_c$ variants for an ablation; not required in M0.

**Identifiability limits stated honestly:**

1. $B$ and $\varepsilon_{RUE}$ are identifiable only up to a scale; fix the scale by anchoring
   $b_N$ to observed training NDVI percentiles, and report $B$ as a **relative** growth state.
   Absolute biomass in t/ha is **unidentifiable** without harvest/yield records.
2. NDVI saturation at high $B$ means peak biomass is weakly identified from NDVI alone; SAVI
   and NDMI help but do not remove the limit. The fitted $\alpha_N$ and its interval are reported.
3. No LAI product is part of the data (corrected 2026-12-06); nothing in the zarr can serve as
   an external scale or validation residual for $B$.
4. Cardinal temperatures are literature constants with site sensitivity arms; $k_{VPD}$ was at
   its lower bound in the committed fit (`04_` B7), so it is reported as weakly identifiable.
5. A channel whose $g_c$ fit has a wide interval is down-weighted, not silently trusted.

---

## 6. Prior vs posterior phenology — closing the residual leak

### 6.1 Two estimates, two uses

$$ \gamma^{prior}_{i,t}=P\big(s_{i,\tau_t}=k\mid y_{i,\tau_1:\tau_{t-1}},\ w_{1:\tau_t}\big) $$
$$ \gamma^{post}_{i,t}=P\big(s_{i,\tau_t}=k\mid y_{i,\tau_1:\tau_T},\ w_{1:D}\big) $$

- **Detection uses $\gamma^{prior}$ only.** It is conditioned on observations strictly before
  $\tau_t$ and on weather through $\tau_t$. Since $y_{i,\tau_t}$ is not in the conditioning set,
  a drop at $\tau_t$ cannot increase the probability of Senescence and shrink its own residual.
  That is the exact failure the reviewer described, and it is excluded structurally, not by a
  weight penalty.
- **$\gamma^{post}$ is offline analysis only**: segment review, harvest retrospectives, XAI. It
  must be labelled `offline` on every output. It never enters the anomaly score or the loss.

### 6.2 M0 causal state-space prior

A small state-space transition driven by thermal time and weather:

$$ P(s_{t}=k\mid s_{t-1}=k')=
   \begin{cases}
   \exp\{-\lambda_{k'}\,\Delta GDD_t\}, & k=k'\\
   (1-\exp\{-\lambda_{k'}\,\Delta GDD_t\})\,A_{k'k}, & k\neq k'
   \end{cases} $$

$\lambda_k$ is a duration hazard estimated from training data (literature stage lengths, GDD
anchors 300/850/1850 °C·d, and noisy cycle tables with error bars). No emission from $y_t$.
Weather would supply forcing, not the anomaly; none is in the data (corrected 2026-12-06), so
this prior has no exogenous input on the zarr.

### 6.3 Emission lag rule

Any learned emission branch must satisfy: $\ell_{i,t}=\phi_\theta(\{y_{\tau_{t'}}:t'<t\},\Delta y^{<t},w_{\le \tau_t})$.
A same-day NDVI in $\phi_\theta$ is a defect, even if the residual head has no access to it.

---

## 7. HSMM: corrected segment-based forward–backward (M1 only)

A segment is $(k,\ell,a,b)$ with state $k$, duration $\ell=b-a+1$, start day $a$, end day $b$.
Its probability factorises into exactly the three components the reviewer required:

$$ P(k,\ell,a,b\mid k_{prev}) = A_{k_{prev},k}\;\cdot\;d_k(\ell)\;\cdot\;
   \prod_{d=a}^{b} p(y_{i,d}\mid k) $$

with $A_{kk}=0$ for consecutive maximal segments of the same state (re-entry allowed only via a
different state). The forward recursion holds the probability of a **completed** segment ending
at $b$, so the previous segment's duration is already inside $\alpha$:

$$ \alpha(b,k)=
   \begin{cases}
   \pi_k, & b=0\\
   \sum_{k'}\sum_{\ell=1}^{\ell_{\max}}
   \alpha(b-\ell,k')\,A_{k'k}\,d_k(\ell)\,\prod_{d=b-\ell+1}^{b}p(y_{i,d}\mid k), & b\ge 1
   \end{cases} $$

Backward recursion:

$$ \beta(a,k)=
   \begin{cases}
   1, & a=D\\
   \sum_{k'}\sum_{\ell=1}^{\ell_{\max}}
   A_{kk'}\,d_{k'}(\ell)\,\prod_{d=a+1}^{a+\ell}p(y_{i,d}\mid k')\,\beta(a+\ell,k'), & a<D
   \end{cases} $$

Segment posterior:

$$ P(k,\ell,a,b\mid y)\propto
   \Big[\sum_{k'}\alpha(a,k')A_{k'k}\Big]\,d_k(\ell)\,
   \prod_{d=a+1}^{b}p(y_{i,d}\mid k)\,\beta(b,k) $$

**Causal predictive state at acquisition $t$** (the only version usable for detection), with
$s_k(r)=P(d_k\ge r)$ the duration survival function:

$$ \gamma^{prior}_{i,t}(k)\propto
   \sum_{k'}\sum_{b<\tau_t}\alpha(b,k')\,A_{k'k}\,
   s_k(\tau_t-b)\,
   \prod_{\tau_{t'}\,:\,b<\tau_{t'}<\tau_t}p(y_{i,\tau_{t'}}\mid k) $$

where the emission product stops at $\tau_{t-1}$. This is the structural fix: the segment
currently active at $\tau_t$ has accumulated only emissions before $\tau_t$.

Pseudocode:

```
# offline segment forward-backward
alpha[b,k] = pi[k] if b == 0 else 0
for b = 1..D:
  for k in states:
    for k' in states:
      for l = 1..Lmax where b-l >= 0:
        alpha[b,k] += alpha[b-l,k'] * A[k',k] * dur[k,l] * seg_loglik(k, b-l+1, b)
beta[D,k] = 1
for a = D-1..0: ... symmetric recursion ...
segment posterior from alpha, beta and the three factors above

# causal prior for a scoring date tau_t
gamma_prior[t,k] = sum_{k', b < tau_t} alpha[b,k'] * A[k',k] * surv[k, tau_t-b]
                   * emission_product(k, observations strictly before tau_t)
normalise; no y[tau_t] appears anywhere in gamma_prior
```

Cost per series: $O(D\,K^2\,\ell_{\max})$ offline, vectorisable over pixels; $\ell_{\max}$ is
taken from the upper credible bound of fitted durations, never hand-picked.

---

## 8. Expected growth and preserved residual

$$ \hat y_{i,t,c}=g_c(\hat B_{i,\tau_t},\psi_c),\qquad
   r_{i,t,c}=y_{i,t,c}-\hat y_{i,t,c},\qquad
   \tilde r_{i,t,c}=r_{i,t,c}/\sigma_{k,c} $$

$\hat B$ is propagated daily under §4 from a state distribution summarised by $\gamma^{prior}$.
The four residual families of v1 §5.2 are retained: temporary drop, growth suppression,
abnormal recovery, persistent decline. Run length is in real days and is discounted across
observation gaps.

**Preservation rule:** $\rho$ acts on the model's prediction error, never by replacing the
observed $y$. Huber downweights the *influence* of an extreme observation on the fitted $B$;
the residual itself remains in the score. This is why M0 uses Huber, not MSE.

**Optional empirical comparators (pixel-first):** Zhao et al. (2025) report three distinct
alignment coordinates for EVI2 anomalies: calendar day-of-year (DOY), days after emergence
(DAE), and accumulated growing degree days (AGDD). They must not be conflated into one
two-dimensional coordinate. A1 is the multi-year DOY-aligned baseline. A2 is split into
A2-DAE and A2-AGDD so that phenological-time alignment and thermal-time alignment are tested
separately. Each year contributes one baseline trajectory per pixel; residuals are computed
at the pixel level before any spatial aggregation. The original paper describes multi-year
averaged EVI2 baselines; an OU innovation score is a PINN-project extension and must be
reported separately from the paper-faithful raw anomaly. These comparators are references,
not components of M0.

---

## 9. Spatial context as readout, not loss

$$ S_{i,t}=\sum_{j\in\mathcal{N}_i} v_{ij}\tilde r_{j,t},\qquad
   C^{local}_{i,t}=\tilde r_{i,t}-S_{i,t},\qquad
   C^{coh}_{i,t}=\operatorname{median}_{j\in\mathcal{N}_i}\tilde r_{j,t} $$

Neighbourhood $v_{ij}$ is derived from polygon adjacency and observed residual-correlation
decay on training fields. Spatial statistics enter **detection decomposition and confidence**
only. No term in the loss pulls $\tilde r_i$ toward $\tilde r_j$.

Worked cautions from the 32-field check:

- field 191, 2022-11-01: shared one-date dip, all five adjacent farms, recovery in 5–20 days →
  `observation_suspect` tag; not a harvest boundary.
- field 192, 2021-05-05: dip shared with the one active neighbour, both recover, L30/S30 agree →
  temporary within-cycle dip; not a single-sensor artifact.

The in-loss variant $\sum\rho(C^{local})$ survives only as ablation A8-negative, to measure how
much signal a spatial constraint would destroy. It is not a candidate for deployment.

---

## 10. Loss (revised)

$$ \mathcal{L}=\mathcal{L}_{obs}+\lambda_g\mathcal{L}_{growth}
   +\lambda_b\mathcal{L}_{bound}
   +\lambda_d\mathcal{L}_{dur}\ \ [\text{M1 only}] $$

- $\mathcal{L}_{obs}=\sum_{i,t,c} m_{i,t}\,\rho_\delta\!\big((y_{i,t,c}-\hat y_{i,t,c})/\sigma_c\big)$
  — the observation ties latent $B$ to data through $g_c$; it does not alter $y$.
- $\mathcal{L}_{growth}=\sum_{i,d} \rho_\delta\!\big(B_{d+1}-F(B_d,w_d,\theta)\big)$ — always
  active over every daily step, including gaps; hinge-form penalties are known to be inert
  (finding 29 / `04_` B5–B6).
- $\mathcal{L}_{bound}$: soft penalty keeping $B\in[0,1]$ and GDD cumulative non-decreasing.
- $\mathcal{L}_{dur}=-\log d_k(\ell)$ for M1 segments only.
- **No $\mathcal{L}_{spatial}$.** Removed per reviewer point D.

Each term is normalised by its training-first-epoch value; $\lambda$ are dimensionless and chosen
from a pre-registered grid. A term whose gradient share stays below a data-derived floor is
reported inactive, not silently kept. No arm is selected on clean reconstruction RMSE (`04_` B8).

---

## 11. Management and rest periods

Harvest [MGMT] remains a soft event requiring persistent, multi-acquisition evidence; a single
shared recovering dip is insufficient. Fallow/rest [MGMT] is a state with duration prior from
FAO-56 and ratoon records, censored at archive edges and reported with its interval. Short green
episodes inside dormancy are emissions outliers or short-duration false green-up, never new
cycles. When evidence is ambiguous, mass is split between senescence, dormancy and harvest; the
score is still computed under all three. The 159-cycle table is weak duration evidence only.

---

## 12. Calibration: two separate outputs

Reviewer point F is accepted in full. Synthetic events calibrate controlled sensitivity, not
real-world probability.

| Output | Data | Name used | What it is not |
|---|---|---|---|
| Synthetic detection performance | injected deviations on the real archive, families disjoint from training | AUPRC with positive rate, event detection at a fixed alarm budget, delay, $\Delta^*(0.8)$ | Not a probability of real stress |
| Empirical alert rate on real archive | untouched calibration/evaluation years | share of observations above the operating threshold, with n and date range | Not called FPR, false-alarm rate of stress, or accuracy; the reference class may contain stressed fields |

Model confidence $C$ therefore carries four reported axes (magnitude, persistence, spatial
evidence, uncertainty) and is labelled **`uncalibrated`** until independent blind expert labels
exist. Isotonic/Platt calibration against synthetic events is reported only as a synthetic
calibration experiment. The operating threshold comes from an owner-approved alert budget on the
real archive, not from a round number.

---

## 13. Identifiability table (revised)

| Quantity | Class | Limit |
|---|---|---|
| Reflectances, indices, Fmask, `lwir11`, farm-boundary geometry | **Observable** | The HLS zarr and the boundary geometry it names. Weather, METRIC products, variety and ratoon class are not in the data (corrected 2026-12-06). |
| Harvest / irrigation dates, ECe, per-field yield | **Absent** | No L4 evidence; stress type unidentifiable. |
| Latent $B$ | **Derived, relative only** | Scale fixed by training NDVI percentiles; absolute biomass unidentifiable. |
| $\varepsilon_{RUE}$ | **Learnable, scale-confounded** | Confounded with $B$ scale; report interval and sensitivity. |
| $T_{base},T_{opt},T_{max}$ | **Literature assumption** | Fixed at 12/30/42 °C with sensitivity arms; site values unmeasured. |
| $k_{VPD}$ | **Weakly identifiable** | Lower bound in committed fit; do not interpret as measured stress response. |
| $\gamma_{sen},gdd_{sen},s_{sen}$ | **Learnable, confounded with harvest** | Report interval; sensitivity to ±20 % Kc and ±25 % stage lengths. |
| Observation functions $g_c$ | **Learnable** | 2–3 parameters per channel; wide interval → downweight channel. |
| Phenology hazards $\lambda_k$, durations $d_k$ | **Derived + learnable** | FAO-56, GDD anchors, noisy cycle tables, EM; conflicting priors → OPEN. |
| Transition $A$ | **Learnable** | Ordering prior; backward steps allowed (ratoon regrowth). |
| Neighbourhood $v_{ij}$ | **Derived** | Polygon geometry + training residual correlation. |
| Residual scale $\sigma_c$ | **Derived** | Training-only MAD; no evaluation data. |
| Confidence calibration | **Unidentifiable before blind labels** | Four axes reported; `uncalibrated` label mandatory. |
| $\lambda$ weights | **Governance** | Pre-registered grid + gradient-share floor; no label fitting. |

---

## 14. CPU feasibility (M0 first)

M0 has no neural encoder: a daily loop over weather and a per-channel 2–3 parameter observation
model, vectorised over pixels. The fitted global parameter vector is O(20) values; local initial
$B_{i,0}$ is one nuisance parameter per series. Memory for a batch of 64 × 1,024 pixel series over
366 days is a few tens of MB in float32. Use 4–8 threads, not all 20 logical cores; bound RAM;
`--smoke` before any full run. M1 adds the segment table $O(D\,K^2\,\ell_{\max})$; M2 adds a small
shared temporal encoder. Long runs are handed to the owner as exact commands after unit tests
and smoke output review.

---

## 15. Ablation study (revised)

Every arm reports AUPRC with positive rate and lift, event detection at the owner-approved alarm
budget with delay, $\Delta^*(0.8)$, the four confidence axes, field-cluster bootstrap CIs, paired
seeds, wall time and peak RSS.

| Arm | Change | Question |
|---|---|---|
| A0 | DOY magnitude z-score | operational baseline, no phase |
| A1 | multi-year DOY-aligned residual | historical baseline alone |
| A2-DAE | multi-year DAE-aligned residual | emergence-relative phenological alignment |
| A2-AGDD | multi-year AGDD-aligned residual | thermal-time alignment |
| **M0** | identifiable latent-B RUE + causal hazards + Huber residual | **primary baseline** |
| M1 | M0 + segment HSMM durations (§7) | value of explicit duration modelling |
| M2 | M0 + SSL expected trajectory | value of learned representation |
| N1 | M0 with NDVI used directly as $B$ (reviewer C test) | latent variable necessary? |
| N2 | M0 with posterior phenology in the expectation (reviewer B test) | measures circularity damage; negative control |
| N3 | M0 with spatial loss added (reviewer D test) | measures anomaly suppression; negative control |
| N4 | M0 with daily update replaced by per-acquisition step (reviewer E test) | irregular timing necessary? |
| N5 | M0 with MSE instead of Huber | residual preservation value |
| N6 | hazard durations replaced by fixed values | arbitrary-constant sensitivity |

**Decision rules:** minimum effects are proposed and must be fixed by the owner. M1/M2 are
adopted only if they beat M0 at matched capacity on event detection **and** the severity ladder.
N2/N3 are expected to degrade; if they do not, the corresponding design constraint has no
measurable effect in this archive and should be reported as such. If M0 ≈ A2, the physics-guided
structure adds nothing beyond aligned empirical anomalies at L2.

---

## 16. Open questions and falsification

1. Which duration source dominates when FAO-56, GDD anchors and noisy cycle tables disagree?
2. Are the HSMM references verifiable? Still **[UNVERIFIED]** and absent from the 84-paper matrix.
3. What alert budget does the owner accept, and who owns the threshold decision?
4. Should the coherent recovering dip in field 191 always be tagged `observation_suspect`?
5. Scope: thesis core or one chapter beside the CropStress benchmark (`PINN/README.md` D1)?
6. Register promotion F1–F3 requires a run, a dated finding and a decision-record version bump;
   this document does not do it.
7. Falsification: if M0 fails to beat A2, M1/M2 add nothing, and N1 (NDVI-as-B) matches M0, the
   honest L2 result is that a small aligned empirical model is sufficient.
8. Phenology Module Acceptance Gate (`08_...md`, 2026-12-05): the owner proposed that exact cycle
   extraction is not a prerequisite for M0. The AC-01–AC-20 gate is recorded there, unverified;
   R1–R7 must be resolved before it can be applied. This item grants no implementation approval
   and does not change the verdict in `07_...md`.

---

## 17. References (verified in this repository unless marked)

- Reviewer critique of v2 (2026-12-05, conversation record) and v1 (`PINN/05_...md`).
- Spatial evidence: `../cycles/spatial_check_191_192.md`, `spatial_check_zoom_191/192.parquet`.
- Zhao et al. (2025), *IJAEOG* 139:104526, doi:10.1016/j.jag.2025.104526 — three distinct
  EVI2 anomaly alignments (DOY / DAE / AGDD), remote-sensing-derived emergence for DAE/AGDD,
  and multi-year baseline. The OU innovation layer is a project extension, not attributed
  to Zhao et al.
- FAO-56 sugarcane $K_c$ and stage lengths; Yan & Hunt cardinal temperature; RUE recurrence —
  `physics_hybrid/physics.py`, `04_Experiment_Basis.md` §4.1.
- Ruff et al. (2021) anomaly detection review; AnomalyBERT/MIM-AD contamination handling;
  Paul (2025) colour-jitter warning — `SSL_Proposal/lit_review/`.
- Finding 29 and `04_Experiment_Basis.md` B5–B8 (inactive hinge terms, weak VPD, RMSE does not
  rank detectors).
- HSMM formulation: **[UNVERIFIED]** — owner-proposed; the standard segment forward–backward
  equations above are written from first principles, not cited as prior-art evidence.

---

*End of specification v2. No implementation, no detector change, no cycle-row change, no
training-pipeline change, no result change, no commit.*
