# 05 — Design Specification: Soft Phenology + Residual-based Growth Anomaly Detection

> **SUPERSEDED (2026-12-05).** Reviewer critique found four formulation defects (HSMM
> recurrence, same-day phenology leakage, NDVI treated as the growth variable, spatial loss
> suppressing local anomalies). Use `06_Design_Spec_v2_Identifiable_Physics_Guided_Baseline.md`
> for any future implementation. This file is retained as the v1 review record; nothing in it
> has been implemented.

> **Data-contract correction (2026-12-06).** This v1 record was written when daily weather, METRIC products and the 490-field archive were still allowed. The owner has since fixed the data to the zarr alone. Every input below that names weather (`weather_shared.parquet`, `point_01_features.parquet`), GDD or AGDD, VPD, ET0, radiation, METRIC, LST, ET or CWSI products, `Farms.geojson`, `cycles_490_v2/v3.parquet` or "the 490-field Landsat archive" is **not available**. The components that depend on them (the weather input of the emission model in §3.2, the GDD clock of §4.1, the process prior of §4.2, the ET gate of §7.4) cannot be run on the zarr. Tables §0, §2.2 and §11 are corrected in place; the rest of the text is kept as the review record.

**Date:** 2026-12-05
**Status:** DESIGN ONLY — OPEN, not a decision, not implemented, not run.
**Package:** `thesis_research/PINN/` (EXPLORATORY). `CropStress/` remains the active primary
subject; `SSL_Proposal/` remains frozen. This document does **not** edit the CropStress open
questions register.
**Claim ceiling:** L2 for any future readout built from this design (controlled/synthetic
deviations on the real archive). No output may be called *stress*, *water stress*, *salinity
stress*, or *validated harvest* without independent evidence at L4.
**Trigger:** owner critique of 2026-12-05 on fields 191 and 192. The spatial check
(`/home/mahdi/RS/Thesis/../cycles/spatial_check_191_192.md`) showed that the 2022-11-01
dip in field 191 and the 2021-05-05 dip in field 192 are short, spatially shared, recovering
dips, not defensible cycle ends. This specification replaces hard cycle segmentation **as a
prerequisite** with soft phenology and a preserved temporal residual.

---

## 0. Relation to existing artifacts — no-modification pledge

| Artifact | Status after this document |
|---|---|
| `../cycles/cycles_hls_32.parquet` (159 rows) | Kept unchanged. Reference-only, L2 candidate structure. Not ground truth, not a training label, not a validated phenology boundary. |
| `../cycles/detect_savi.py`, `extract_cycles.py` | Unchanged. No detector is modified or rerun by this document. |
| `thesis_implementation/` detectors, training pipelines, results | Unchanged. No openspec change, no code, no run. |
| `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr` | Read-only source. No value is written back. |
| METRIC products (ETaDaily, ETrF, CWSI_ET, …) | Not part of the data (corrected 2026-12-06); never an input. |
| Cycle tables of the 490-field archive (`cycles_490_v2/v3.parquet`) | Not part of the data (corrected 2026-12-06). The only cycle table here is the 159-row HLS table above: **noisy duration evidence**, never labels (§3.4). |

Anything marked **proposed** below needs owner sign-off and a pre-registered value before a run.
Naming a method here does not promote it to a decision.

---

## 1. Problem statement and design axioms

The current pipeline asks "where does a cycle end?" before it asks "is the growth anomalous?".
The owner's objection is that these are different questions: a sharp NDVI/SAVI drop may be the
anomaly itself. When the drop is used to cut a cycle, the anomaly disappears from the history
and the residual that a stress model should examine is destroyed.

**A1 — Drops are observations, not decisions.** A greenness drop enters the residual stream with
its full magnitude and timing. Whether it is harvest, temporary stress, or an observation
artifact is a *later, uncertain* inference.

**A2 — No hard segmentation prerequisite.** Every date carries a distribution over
phenological/management states; no date is assigned an irreversible boundary by a preprocessing
step. Hard boundaries may be read out for display, with uncertainty, after inference.

**A3 — The residual is preserved.** Smoothing and process constraints act on the *expected*
trajectory and on the *model*, never by replacing the observed value with a smoother one.
An unexpected observation stays unexpected in the score.

**A4 — Spatial context is evidence about scale, not a label.** Neighbourhood coherence separates
a farm-local event from a shared event, but it cannot by itself decide harvest vs drought vs
haze. The field-191/192 check is the worked example.

**A5 — No arbitrary constants.** Each duration, window, scale and threshold is either estimated
from data with a stated procedure, taken from a cited external source with its domain stated,
or declared **unidentifiable** and left open. A hand-chosen number is a defect.

**A6 — Circularity is a first-class design constraint.** The state posterior must not be allowed
to absorb the residual it is supposed to condition (§5.4, §12 arm A7).

**A7 — Honest rung.** Magnitude anomaly ≠ stress; phase-conditional anomaly ≠ validated stress;
only independent agronomic evidence moves a claim to L4.

---

## 2. Notation, observation model and data interface

### 2.1 Symbols

| Symbol | Meaning |
|---|---|
| $i$ | pixel index (30 m) or farm id when explicitly subscripted $f$ |
| $t$ | acquisition date / daily grid index |
| $\tau$ | phenological time (days after green-up or accumulated GDD, §4.2) |
| $y_{i,t}\in\mathbb{R}^C$ | observed channels: blue, green, red, NIR, SWIR1, SWIR2, NDVI, SAVI, NDMI; thermal/ET only after gates |
| $m_{i,t}\in\{0,1\}$ | validity mask (Fmask v2 strict; NaN preserved, never filled as observed) |
| $z_{i,t}$ | expected trajectory (prediction), differentiable in parameters |
| $r_{i,t}=y_{i,t}-z_{i,t}$ | temporal residual, **preserved**, never smoothed away |
| $s_{i,t}\in\{1..K\}$ | latent phenological state |
| $h_{i,t}\in\{0,1\}$ | latent management/harvest event indicator |
| $\gamma_{i,t}=P(s_{i,t}=k\mid \cdot)$ | soft state posterior |
| $d_k(\ell)$ | duration distribution of state $k$, $\ell\in\{1..\ell_{\max}\}$ |
| $w_t$ | weather forcing; not in the data (corrected 2026-12-06) |
| $\mathcal{N}_i$ | adaptive spatial neighbourhood of $i$ |
| $\sigma_{k,c}$ | robust residual scale of channel $c$ in state $k$, estimated on training data only |

**Observation model.** $y_{i,t}$ is observed only when $m_{i,t}=1$; missing values are absent,
not zero, not mean-filled. The daily grid is an alignment device; it does not create
observations. Dual L30/S30 overpasses on the same date are averaged per channel **after**
quality masking, not double-counted (57 such dates in the 32-field zarr).

### 2.2 What is observable, derived, learnable, or unidentifiable

| Quantity / parameter | Class | Basis and limit |
|---|---|---|
| Reflectances, NDVI, SAVI, NDMI, Fmask | **Observable** | HLS zarr, verbatim scaled values; `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr` (32 fields); the only data. |
| $T_{\min},T_{\max}$, VPD, ET0, rainfall, radiation, soil moisture | **Absent** | Not in the zarr (corrected 2026-12-06). No forcing variable exists. |
| Polygon geometry | **Observable** | The farm-boundary geometry the zarr attributes name. Variety and ratoon class are not part of the data (corrected 2026-12-06). |
| Harvest dates, irrigation dates, ECe, yield per field | **Absent** | No independent label at L4; not estimable from this dataset. |
| LST / ET / CWSI as model input | **Absent** | Not in the zarr (corrected 2026-12-06). HLS S30 has no thermal band; L30 `lwir11` is TOA brightness temperature, not LST. |
| $T_{base},T_{opt},T_{max}$ (12/30/42 °C) | **Literature assumption** | Present in `physics_hybrid/physics.py`; sugarcane cardinal temperatures, site-specific values not measured here. Sensitivity arm required. |
| $\varepsilon_{RUE}, k_{VPD}, \gamma_{sen}, gdd_{sen}$ | **Learnable, weakly identifiable** | Fitted on training cycles with contamination trimming; current fit puts $k_{VPD}$ at its lower bound and $gdd_{sen}$ at its upper bound (`04_` B7) — the prior behaves as a cycle-age template, not a stress response. |
| State durations $d_k(\ell)$, expected $\mu_k$ | **Derived + partially learnable** | FAO-56 Table 11/12 stage lengths (ratoon 25/70/135/50 d at low latitudes; plant 35/60/190/120 d; tropics 30/50/180/60 and 50/70/220/140), GDD stage anchors 300/850/1850 °C·d (`physics.py:163`), cycle tables as noisy censored observations, high-cadence 32-field HLS. Fallow duration weakly identifiable; boundaries censored. |
| Transition matrix $A$ | **Learnable** | From state posterior via EM; constrained by physiological ordering (§3.5). |
| Emission net $\phi_\theta$ | **Learnable** | Shared small temporal encoder over pixels. |
| $\sigma_{k,c}$ | **Derived** | Robust MAD of training residuals in state $k$, channel $c$; recomputed per split, never on evaluation data. |
| Neighbourhood weights $v_{ij}$ | **Derived** | Polygon adjacency and distance on the 30 m grid; no learned long-range weights. |
| Stress type (water / salinity / mixed) | **Unidentifiable** | Requires ECe or independent agronomic evidence; model output remains *growth anomaly*. |
| Alarm threshold | **Derived / governance** | From a calibrated false-alarm budget on a calibration year, not a fixed number. |

---

## 3. Soft Phenology (without hard cycle segmentation)

### 3.1 State space

$K=6$ states, tag [MGMT] where the state is a management event rather than plant physiology:

| $k$ | State | Interpretation |
|---|---|---|
| 1 | Dormant / Bare soil [MGMT+PHYSIO] | post-harvest residue or fallow; low greenness, high bare-soil background |
| 2 | Green-up [PHYSIO] | rapid increase in greenness after emergence/ratoon sprouting |
| 3 | Development [PHYSIO] | tillering / grand growth; near-linear thermal-time accumulation |
| 4 | Peak [PHYSIO] | maximum canopy, high fPAR |
| 5 | Senescence [PHYSIO] | maturity/ripening; declining greenness while standing |
| 6 | Harvest / Recovery [MGMT] | management removal or post-cut recovery; may be followed by 1 or 2 |

A short green flicker inside state 1 is **not** a new cycle. It is either an anomalous emission
(residual) or a "false green-up" sub-state with a short duration whose posterior mass is small
unless supported by ≥2 acquisitions (Kavats 2020 / Joshi 2024 notes: single-date dips are a
known residual-cloud signature). This is the direct fix for the two disputed boundaries.

### 3.2 Emission model

For each pixel and date, a small shared encoder $\phi_\theta$ maps a local temporal window of
observed channels, their first differences, and weather to state logits:

$$ \ell_{i,t} = \phi_\theta\big(\{y_{i,t-\Delta:t}\circ m_{i,t-\Delta:t}\},\ \Delta y_{i,t},\ w_t,\ \mathrm{DOY}_t\big) \in \mathbb{R}^K $$

Design rules:

- $\Delta y$ uses **observed** differences only; a gap produces no difference, not a zero.
- Weather would enter because it explains *coherent* phenological shifts (Zhao et al. 2025).
  It is not in the data (corrected 2026-12-06), so this input does not exist.
- The emission branch and the residual branch are separate (§5.4). The emission branch sees
  smoothed/aligned historical context; it does **not** see the current residual $r_{i,t}$ used
  for scoring.

### 3.3 Duration model and inference

The state sequence is a hidden semi-Markov model [STAT + owner-proposed candidate; literature
verification still pending — not present in the 84-paper matrix]: a segment of state $k$ lasts
$\ell$ steps with probability $d_k(\ell)$, then transitions to $k'$ with probability $A_{kk'}$.
Durations are truncated at $\ell_{\max}$ chosen from the **upper credible bound** of fitted
duration posteriors, not a hand number.

$$ P(s_{1:T}) = \Big[\pi_{s_1} d_{s_1}(\ell_1)\Big]\prod_{n=1}^{N-1}\Big[A_{s_n s_{n+1}} d_{s_{n+1}}(\ell_{n+1})\Big] $$

**Forward–backward pseudocode (design, not code).**

```
inputs: logits ell[t,k] (T x K), duration log-probs logA_dur[k,l] (K x Lmax),
        transition log-probs logTrans[k,k'] (K x K), validity m[t]
alpha[t,k,l] = log P(observations up to t, state k, current run length l)
init:   alpha[0,k,1] = log pi[k] + logA_dur[k,1] + ell[0,k]*m[0]
loop t = 1..T-1:
  # continue the same state
  alpha[t,k,l+1] = alpha[t-1,k,l] + ell[t,k]*m[t]        for l < Lmax
  # switch state after a completed segment of length l
  alpha[t,k',1]  = logsumexp_l,k( alpha[t-1,k,l] + logTrans[k,k'] + logA_dur[k',1] )
                   + ell[t,k']*m[t]
beta: symmetric backward recursion
gamma[t,k] = softmax over k of exp(alpha+beta) marginalised over l
segment posterior P(segment [a,b] = k) from alpha[a,k,1] + beta[b,k,length] 
```

Complexity per series: $O(T\,K^2\,\ell_{\max})$ in time, $O(T\,K\,\ell_{\max})$ memory. With
$K=6$, $T\le 366$ and $\ell_{\max}$ from fitted credible bounds (typically tens of days), this is
vectorisable over pixels on CPU; see §10 for the batch budget. If $\ell_{\max}$ grows beyond the
posterior bound, the model is *under-determined* and the run must report that, not raise it
silently.

### 3.4 Duration evidence: how durations are estimated, not chosen

Evidence is combined hierarchically; no single source is treated as truth.

1. **Literature prior [PHYSIO/MGMT]** — FAO-56 stage lengths for sugarcane (§2.2), stated as
   *generic*, with low-latitude vs tropical alternatives kept as two variants.
2. **Process prior [PHYSIO]** — GDD stage anchors in `physics.py` (300 / 850 / 1850 °C·d).
   Not computable on the zarr (corrected 2026-12-06): there is no temperature data for thermal time.
3. **Noisy duration observations [DATA]** — the 159-row HLS table and the 32-field zarr
   (the 490-field cycle tables are not part of the data; corrected 2026-12-06). These are treated as *censored, error-prone* observations
   of segment length. Specifically, the 159-row table's disputed boundaries (fields 191/192)
   are down-weighted, never used as labels. A sensitivity arm with and without this table is
   mandatory (§12 A11).
4. **EM update [STAT]** — fit $d_k$ and $A$ by maximizing
   $\sum_i \log P(y_i\mid s_i,\theta) + \log P(s_i\mid A,d)$ with held-out fields; report
   posterior mean **and** interval for $\mu_k$.
5. **Falsification** — if two independent priors disagree by more than their intervals, report
   the conflict and leave that state's duration **OPEN**; do not average them into a number.

### 3.5 Transition logic

- Ordering prior [PHYSIO]: transitions $1\to2\to3\to4\to5\to6$ get higher prior mass; skips
  and backward steps are allowed but with lower prior mass, learned from data rather than
  forbidden. Backward steps can be genuine (ratoon regrowth after a cut), so a hard monotonic
  automaton would repeat the mistake of hard segmentation.
- Harvest [MGMT] requires *persistent* evidence: optical drop, SWIR rise where available, and
  neighbourhood coherence over multiple acquisitions. A one-date coherent dip (field 191,
  2022-11-01) does not supply it.
- Short green episodes in state 1 are modelled as emission outliers with short dwell time;
  they contribute to the residual, not to a new development segment.

### 3.6 State output

The model emits $\gamma_{i,t,k}$, segment posteriors, expected remaining duration, and entropy
$H_{i,t}=-\sum_k\gamma_{i,t,k}\log\gamma_{i,t,k}$. High $H$ is reported as uncertainty, not
resolved by a hard argmax. State uncertainty feeds anomaly confidence (§9).

---

## 4. Expected Growth

Three references are combined. Each has a stated domain of validity; none is sufficient alone.

### 4.1 Reference A — multi-year, phenologically aligned empirical baseline [STAT + literature]

Follow Zhao et al. (2025, *IJAEOG* 139:104526, doi:10.1016/j.jag.2025.104526): compute the
baseline at the **same growth stage**, not the same calendar day. Three time axes are compared:

- DOY: $b_c(\mathrm{DOY})$;
- days after detected green-up $V$: $b_c(\mathrm{DOY}-V)$;
- accumulated GDD after green-up (not computable: no temperature data; corrected 2026-12-06): $b_c(\mathrm{DOY}-V,\ \mathrm{AGDD})$, with
  $\mathrm{GDD}_t=\max(0,\min((T_{\max}+T_{\min})/2 - T_{base}, T_{cap}-T_{base}))$ and
  $\mathrm{AGDD}_i=\sum_{k\le i}\mathrm{GDD}_k$.

$$ b_{i}(\tau,c)=\operatorname*{median}_{y\in\mathcal{Y}_{train}}\ \tilde y_{i,y}(\tau,c) $$

Rules: the median is over **training years only** (no current-year observation enters its own
baseline); a minimum number of contributing years is required from the data, otherwise the cell
is `absent`; **compute the residual per pixel first**, then aggregate spatially (Zhao et al.
eq. 8–9) — aggregating before the residual hides asynchronous within-field harvest.

### 4.2 Reference B — process prior [LAW + PHYSIO], differentiable

The existing RUE canopy recurrence (`physics_hybrid/physics.py`) is used as a *prior trajectory*,
not a law that observations must obey. It is not runnable on the zarr (no weather; corrected
2026-12-06) and is kept as the design record:

$$ \mathrm{GDD}_d=\mathrm{clip}(T_{mean,d}-T_{base},\,0,\,T_{cap}-T_{base}) $$
$$ f_T(T)=\left(\frac{T-T_{base}}{T_{opt}-T_{base}}\right)
         \left(\frac{T_{max}-T}{T_{max}-T_{opt}}\right)^{\frac{T_{max}-T_{opt}}{T_{opt}-T_{base}}} $$
$$ f_W(\mathrm{VPD})=\frac{1}{1+k_{VPD}\max(0,\mathrm{VPD}-\mathrm{VPD}_{ref})},\qquad
   \mathrm{APAR}_d=\mathrm{fPAR}(V_d)\,\mathrm{PAR}_d $$
$$ V_{d+1}=\mathrm{clip}\!\Big(V_d+\varepsilon_{RUE}\mathrm{APAR}_d f_T f_W(1-V_d/V_{max})
          -\gamma_{sen} g_{sen}(\mathrm{GDD}_{cum})(V_d-V_{min}),\,V_{min},\,V_{max}\Big) $$

Tags: $\mathrm{APAR}=\mathrm{fPAR}\cdot\mathrm{PAR}$ and the logistic light-response are
[LAW]-level bookkeeping; $f_T$, $f_W$, $g_{sen}$, the linear $\mathrm{fPAR}(V)$ mapping and the
FAO-56 $K_c$ curve are [PHYSIO] empirical approximations with fitted, uncertain parameters.
The recurrence is strictly causal: only weather up to $t$ and a start date at or before $t$ are
read; future dates and cycle ends never enter.

### 4.3 Reference C — SSL expected trajectory [STAT]

A masked temporal encoder predicts held-out channel blocks from observed context, conditioned on
$\gamma_{i,t}$ (the original design also used weather, which is not in the data since 2026-12-06). The prediction $z^{SSL}_{i,t}$ is a learned expected value; training
uses contamination trimming (Ruff et al. 2021; AnomalyBERT / MIM-AD style degradation) with
synthetic families disjoint from evaluation families. No colour jitter (Paul 2025; SeCo
seasonal-invariance warning).

### 4.4 Blending

$$ z_{i,t}=g_\psi\!\left(\gamma_{i,t},\,b_i(\tau),\,V^{proc}_{i,t},\,z^{SSL}_{i,t}\right),
\qquad \tau = \text{aligned phenological time} $$

The blend weights are learnable but bounded and **validity-gated**: a channel with $m_{i,t}=0$
contributes nothing; a reference with insufficient support is masked out, not replaced by a
default. $\tau$ comes from the *soft* state posterior's expected phase, so an anomalous residual
cannot move a sample into a different phase (§5.4). The whole expression is differentiable in
$\psi$ and in the process parameters, so it can carry the loss of §7.

---

## 5. Temporal Residual — preserve, classify, quantify

### 5.1 Definition

$$ r_{i,t,c}=y_{i,t,c}-z_{i,t,c},\qquad
   \tilde r_{i,t,c}=\frac{r_{i,t,c}}{\sigma_{k,c}},\quad k=\arg\max_k\gamma_{i,t,k} $$

where $\sigma_{k,c}$ is the MAD-based scale of training residuals in state $k$. Only $m_{i,t}=1$
cells are scored. A masked date produces **no** residual entry; it never becomes zero anomaly.

### 5.2 Four residual signatures

All quantities are computed on the **raw residual stream**; smoothing is applied to $z$, never to
$y$ or to $r$.

| Family | Quantity [STAT definition] | Signature |
|---|---|---|
| Temporary drop | $D^-_{i}(a,b)=-\sum_{t=a}^{b} m_{i,t}\,\rho(\tilde r_{i,t})$ with $a$ a local minimum of $r$ and recovery test $\max_{t\in[b,b+W]}\tilde r_{i,t}\ge -\delta_{rec}$ | negative excursion then return; $W,\delta_{rec}$ estimated from the training null distribution of recovery times, not fixed here |
| Growth suppression / stall | $\Delta r_{i,t}=r_{i,t}-r_{i,t-1}$ and cumulative deficit over a dwell window $\sum \min(0,\Delta \tilde r)$ | sustained negative slope residual relative to expected growth in states 2–4 |
| Abnormal recovery | positive excursion of $\Delta \tilde r$ following a drop, compared with the training distribution of post-drop slopes | faster than expected return; can follow irrigation or a sensor change |
| Persistent decline | $\tilde r<0$ for a run longer than the posterior upper credible duration of the current state, or failure to advance phase at expected GDD | low-level residual that does not resolve when the state should have ended |

Run length is measured in **real days**, and the run's confidence is adjusted for missing
observations: a run spanning a long gap is not evidence of persistence.

### 5.3 Preservation rule

The training loss penalises $z$ toward $y$ through a robust $\rho$; it never modifies $y$. The
anomaly score is computed from the *observed* $y$ minus the fitted $z$. Consequently a genuine
one-date or short excursion remains in the score even when the expected trajectory is smooth.
Ablation A9 ("smooth the observation first") is included precisely to quantify how much signal
this rule preserves.

### 5.4 Circularity controls

This is the decisive design constraint from the owner's critique.

1. **Branch separation.** The state/emission branch $\phi_\theta$ and the residual/scoring
   branch $g_\psi$ have disjoint parameter sets. Gradients from $L_{res}$ are stopped before
   entering $\phi_\theta$; gradients from the state-foreground loss are stopped before entering
   the residual encoder.
2. **No residual in state inputs.** $r_{i,t}$ (or any function of it, including anomaly flags)
   is **not** an input to $\phi_\theta$. State inputs are historical aligned VI, derivatives of
   historical VI up to $t-1$, weather and DOY.
3. **Frozen-stage variant.** The primary arm uses a stage posterior fitted on training years and
   frozen at evaluation. A joint variant (A7) allows limited fine-tuning of $\phi_\theta$ with
   stop-gradient; A7 exists only to measure the damage that unconstrained feedback would cause.
4. **Cross-fitting by year.** Baseline $b$, scales $\sigma$ and duration priors are estimated on
   a fit-year set different from the scoring-year set; the split is hashed and recorded.
5. **Synthetic-family disjointness.** Degradation families used for contamination training are
   disjoint from the injection families used for evaluation (§12).
6. **No ET/CWSI as input: none exists in the data** (corrected 2026-12-06). The original
   reason was circularity (§7.4).
7. **Cycle tables are not labels.** Neither the 159-row table nor any other cycle table (those of
   the 490-field archive are not part of the data)
   provide target states; they only supply weak duration observations with error bars (§3.4).

---

## 6. Spatial Context — local vs coherent, adaptively

### 6.1 Neighbourhood

For each pixel $i$, $\mathcal{N}_i$ is the set of pixels in **other** farm polygons within a
radius $R$ derived from the median field spacing of the polygon set (a derived quantity, not a
fixed constant), optionally excluding pixels whose variety differs. Weights:

$$ v_{ij}=\exp\!\big(-d_{ij}/d_0\big)\,\mathbf{1}[j\notin \text{field}(i)],\qquad
   \sum_{j\in\mathcal{N}_i} v_{ij}=1 $$

where $d_0$ is estimated from the observed distance decay of residual correlation on training
fields. Only observed ($m=1$) neighbours contribute; if fewer than a data-derived minimum are
valid, the spatial statistic is `absent`.

### 6.2 Local and coherent statistics

$$ S_{i,t}=\sum_{j\in\mathcal{N}_i} v_{ij}\,\tilde r_{j,t},\qquad
   C^{local}_{i,t}=\tilde r_{i,t}-S_{i,t},\qquad
   C^{coh}_{i,t}=\operatorname*{median}_{j\in\mathcal{N}_i}\tilde r_{j,t} $$

- **Local anomaly:** $|C^{local}|$ large with $S$ near zero → farm-level event (management, local
  stress, or local processing error). The field-192 May-2021 dip is of this kind (its one active
  neighbour dipped too, but the other three were bare and could not).
- **Coherent anomaly:** $S$ and $\tilde r$ both large and sign-matched → regional driver
  (calendar, weather, or shared observation characteristic). The field-191 2022-11-01 dip is
  of this kind, and it recovered within days, which downgrades it as a harvest candidate.
- **One-date coherent dip with fast recovery** is tagged `observation_suspect` in confidence (§9),
  *never* auto-labelled stress or harvest. HLS Fmask did not flag that scene; the candidate
  causes (haze/BRDF, weather, processing) are unresolved hypotheses.

### 6.3 Spatial scale of inference

Residual and state are inferred **per pixel** at 30 m. Field-level summaries are computed *after*
the residual, as robust quantiles over field pixels; no field median is fed to the detector as an
input. This preserves asynchronous within-field harvest as within-field heterogeneity rather
than as a spurious anomaly.

---

## 7. Physical Constraints and the Differentiable Loss

### 7.1 Taxonomy — four different kinds of statement

| Tag | Kind | Examples here | How it may enter the loss |
|---|---|---|---|
| **[LAW]** | Conservation/bookkeeping identity | $R_n=R_{ns}-R_{nl}$; $LE+H+G=R_n$ (METRIC); $\mathrm{APAR}=\mathrm{fPAR}\cdot\mathrm{PAR}$ | As an equality check on **proxy products**, never as an independent model constraint while those products are derived from the same inputs. METRIC closes the balance by construction, and none of these products is in the data; calling agreement "physical consistency" overstates it. |
| **[PHYSIO]** | Empirical physiological approximation | $f_T(T)$ cardinal curve, $f_W(\mathrm{VPD})$, $g_{sen}(\mathrm{GDD}_{cum})$, FAO-56 $K_c$ curve, $\mathrm{fPAR}(V)$ | As a **soft, always-active residual** on the dynamics; parameters fitted with intervals; sensitivity arms required. |
| **[STAT]** | Statistical regularisation | Huber $\rho$, duration prior $-\log d_k(\ell)$, robust trimming, scale estimation | Weighted loss terms; weights normalised so no term is numerically inactive. |
| **[MGMT]** | Management rule | harvest/recovery transition, ratoon reset, fallow duration, exclusion of short green episodes | Prior mass on transitions and durations, never a hard boundary; estimated from records where available, otherwise OPEN. |

A statement is not promoted between tags: a fitted VPD response stays [PHYSIO] even if it fits
well; a management calendar stays [MGMT] even if it is regular.

### 7.2 Loss terms

$$ \mathcal{L}=\mathcal{L}_{res}
   +\lambda_g\mathcal{L}_{growth}
   +\lambda_d\mathcal{L}_{dur}
   +\lambda_s\mathcal{L}_{spatial}
   +\lambda_b\mathcal{L}_{bound} $$

- **Residual/data [STAT]:** $\mathcal{L}_{res}=\sum_{i,t,c}m_{i,t}\,\rho_\delta(r_{i,t,c}/\sigma_{k,c})$
  with $\rho_\delta$ Huber. This keeps unexpected observations in the score.
- **Growth dynamics [PHYSIO]:** with $V_{i,t}$ the differentiable process state,
  $\mathcal{L}_{growth}=\sum_{i,t}m_{i,t}\rho_\delta\!\left(\Delta V_{i,t}-\Delta t[\varepsilon_{RUE}\mathrm{APAR}_{i,t} f_T f_W(1-V_{i,t}/V_{max})-\gamma_{sen}g_{sen}(V_{i,t}-V_{min})]\right)$.
  It is **always active**, not a hinge on violations: the committed study found hinge-form terms
  at 0.10–0.19 % of total loss and behaviourally inert (finding 29 / `04_` B5–B6).
- **Duration [STAT+MGMT]:** $\mathcal{L}_{dur}=-\sum_{i}\log d_{s_i}(\ell_i)$ over sampled/posterior
  segments, with $d$ estimated per §3.4.
- **Spatial [STAT]:** $\mathcal{L}_{spatial}=\sum_{i,t}\rho_\delta(C^{local}_{i,t})$ — a robust
  *deviation* penalty, not an equality constraint; coherent events are kept by the separate
  $C^{coh}$ statistic.
- **Bounds [PHYSIO]:** $V_{min}\le V\le V_{max}$ via soft clamp penalty; $\mathrm{GDD}_{cum}$
  non-decreasing by construction.

### 7.3 Weights without labels

$\lambda$ are not fitted to any label that does not exist. Each term is normalised by its value
on the training set at the first epoch so that $\lambda$ is dimensionless; a pre-registered grid
is run, and a term whose gradient share remains below a data-derived floor is declared
**inactive** and reported as such rather than silently retained. No arm is selected on clean
reconstruction RMSE: the committed study showed the lowest RMSE arm has near-chance detection
(`04_` B8).

### 7.4 Energy/ET gate

*Not applicable since 2026-12-06: none of $R_n$, LE, ET0 or CWSI is part of the data; there is
nothing to gate. Original text kept as record.* $R_n$, LE and $K_c\cdot ET_0$ enter only as
**validation residuals**, not as inputs, until gate X0 (`04_Experiment_Basis.md` §4.1) passes: quality flags on ≥70 % of scenes, $R^2$ of the
ET residual on phase/month/NDVI/NDMI ≤ 0.50, lag-1 Spearman ρ ≥ 0.40, and agreement with
independent evidence. Until then `LST`, `ETa`, `CWSI` stay excluded by design
(`thermal_and_eta_inputs: excluded_by_design_anti_circularity`). HLS `lwir11` remains TOA
brightness temperature and is never labelled LST.

---

## 8. Management and Rest Periods

1. **Harvest [MGMT]** is a soft event $h_{i,t}$ with posterior mass, not a flag written by a
   preprocessing detector. Evidence: persistent optical drop, SWIR rise where available, both
   sensors agreeing where dual overpasses exist, and neighbourhood support over multiple
   acquisitions. A single-date shared dip that recovers is explicitly *insufficient*.
2. **Fallow / rest [MGMT]** is state 1 with a duration prior from FAO-56 and, where available,
   ratoon records. Its posterior interval is reported; censoring at the archive start/end is
   recorded, not silently treated as a complete segment.
3. **Short green episodes [MGMT/STAT]** are interpreted as false green-up or anomalous emission
   inside state 1. They cannot create a new development state unless their dwell time exceeds
   the fitted lower credible bound of green-up and at least two valid acquisitions support them.
4. **Uncertainty handling.** When harvest evidence is ambiguous, mass is split between states 1,
   5 and 6; the residual is still scored under all three, and the confidence axis "state
   entropy" (§9) increases. No forced assignment.
5. **Legacy tables.** The 159-row cycle table is retained as reference and as one weak duration
   source; its known disputed boundaries are down-weighted and tested in A11. It never supplies
   a hard start/end to the model.

---

## 9. Anomaly Confidence — four separated axes

Confidence is **not** a single hand-weighted score. Four quantities are published separately for
every flagged event, and only the calibration step combines them.

| Axis | Symbol | Definition | Estimation |
|---|---|---|---|
| Magnitude | $M$ | max/std of $\tilde r$ over the event window | Robust scale $\sigma_{k,c}$ from training-only MAD; no global fixed NDVI cutoff |
| Persistence | $P$ | run length in real days, penalised for gaps | Compared with the posterior duration of the current state, not a fixed N-day rule |
| Spatial evidence | $E$ | pair $(C^{local},\,C^{coh},\,\text{observation-suspect flag})$ | Neighbourhood kernel from training residual correlation |
| Uncertainty | $U$ | state entropy, duration interval width, valid-observation fraction | Propagated from §3 and §6; high $U$ lowers confidence, never raises it |

**Calibrated confidence:**

$$ \Pr(\text{growth anomaly}\mid M,P,E,U)=\mathrm{Cal}\big(f(M,P,E,U)\big) $$

with $f$ a low-capacity monotone model and $\mathrm{Cal}$ isotonic/Platt calibration fitted on a
calibration year and synthetic events whose families were not used in training. The operating
threshold comes from an explicit **false-alarm budget** chosen by the owner, not from a
round number. Before calibration exists, the system reports the four axes and labels confidence
`uncalibrated` — it does not invent a probability.

**Type vs detection.** Nothing in this output distinguishes water from salinity stress. Typing
requires ECe, independent CWSI/ET evidence (none of which is in the data), or blind expert labels;
until then the
output is *growth anomaly at L2* with its validation rung printed on every report.

---

## 10. Pixel-level inference and CPU feasibility

**Inference unit.** A 2-D tile of field pixels (e.g. a 32×32 window inside one polygon) is
flattened to a batch of pixel series; the same 1-D temporal encoder and HSMM recursion are applied
to every pixel. No per-pixel parameters, no grassbox-specific calibration per field at inference.
Field summaries are taken *after* scoring.

**Model size.** Emission encoder: 2–3 depthwise causal conv / small GRU or Mamba blocks,
shared, O($10^4$–$10^5$) parameters; process parameters shared globally; HSMM parameters $K(K-1)+K\ell_{\max}$.
$\ell_{\max}$ is derived from fitted credible bounds, not fixed here.

**Cost estimate (design estimate, not measured).** Batch 64 tiles × 1,024 pixels, $T=366$,
$K=6$, $\ell_{\max}=90$: forward–backward table ≈ $64\times366\times6\times90 \approx 1.3\times10^7$
float32 values ≈ 50 MB per batch element set; well within the ~18 GiB available on the i7-12700H.
Use 4–8 threads (not all 20 logical cores), bounded RAM, and `--smoke` before any full run.
A full-archive pass is a long job: per the repository rules it is handed to the owner as an exact
command after unit tests and a smoke run, never launched by the agent.

**Causality.** A causal variant uses only $t'\le t$; a retrospective variant may use the full
series but must be labelled `offline`. Any early-warning claim uses the causal variant only.

---

## 11. Data requirements and provenance manifest

**Inputs required for a future run (corrected 2026-12-06):** the HLS zarr L30/S30 with Fmask
(`lwir11` in L30 only); farm-boundary geometry; training/calibration/evaluation splits with
hashed membership; weak duration observations from the 159-row cycle table; synthetic injection
specification. Nothing else: no weather, no METRIC products, no other archive.

**Every run manifest must carry** `data_source`, git SHA, split hashes, seeds, device and thread
count, wall time, peak memory, number of fields/pixels/dates and observations per cell, positive
rate with every AUPRC, calibration method and false-alarm budget, censoring rules, the four
confidence axes, all loss-term gradient shares, and `validation_ladder_rung: "L2"` with
`stress_ground_truth: "absent"`. A cell that cannot be computed is `absent` with a reason;
placeholder/NaN-filled metrics are defects.

---

## 12. Ablation study (design; no arm has been run)

| Arm | Change | Question isolated |
|---|---|---|
| A0 | DOY z-score of NDVI magnitude | operational magnitude-only baseline; no phase |
| A1 | multi-year DOY-aligned residual | value of a historical baseline alone |
| A2 | multi-year DAE/AGDD-aligned residual (Zhao-style) | value of phenological alignment alone |
| A3 | soft HSMM only, no process/SSL expected trajectory | can state posteriors alone explain the signal |
| A4 | process prior only, hard GDD stage | value of [PHYSIO] prior without soft states |
| A5 | SSL expected trajectory only | value of representation alone |
| A6 | full soft phenology + blended expected + preserved residual | the proposed design |
| A7 | full, **without** branch separation / stop-gradient | circularity damage (§5.4) |
| A8 | full, spatial term and $C^{coh}$ removed | value of spatial context |
| A9 | full, but observation smoothed before residual | quantifies signal lost by smoothing (A3 requirement) |
| A10 | hinge-form vs always-active growth loss | reproduces the known inactive-term failure |
| A11 | duration priors with vs without the 159-cycle / v3 tables | does the disputed boundary evidence help or hurt |

*Data-contract note (2026-12-06): the AGDD axis of A2 and the GDD stage of A4 need temperature data that is not in the zarr; those two variants are not runnable as written.*

**Readouts (all with n, positive rate and field-cluster bootstrap CIs; seeds paired across arms):**

- Primary: event detection rate before event end at the owner-approved false-alarm budget on the
  calibration year, and detection delay in days.
- Secondary: AUPRC with positive rate and lift; Precision@K at a fixed alert budget.
- Floor: floor-anchored dose–response $\Delta^*(0.8)$ — magnitude reaching 80 % detection — from
  a severity ladder, with censoring reported.
- Calibration: ECE of $C$ and the four axes separately; local vs coherent event split.
- Cost: wall time, peak RSS, parameters, gradient share of every loss term.

**Decision rules:** minimum effects and thresholds are **proposed, not fixed**; the owner must
set them before any run. An arm is not selected on clean RMSE, on AUPRC without its positive
rate, or on a synthetic family used in its own training.

**Falsification.** If A6 ≈ A2, soft states and process/SSL structure add nothing beyond
phenologically aligned empirical anomalies. If A7 ≥ A6, the residual is being absorbed by the
state posterior and the design has failed its own circularity test. If A9 ≈ A6, the "preserve
the residual" requirement has no measurable effect in this archive. If the growth and duration
terms stay inactive after weight normalisation (A10), the differentiable physics contribution is
null, as in finding 29.

---

## 13. Open questions — none decided

1. Is this line the thesis core, or one chapter beside the CropStress multi-method benchmark?
   (`PINN/README.md` D1.)
2. Should the three candidate questions F1–F3 be added to
   `CropStress/01_Open_Questions_Register.md`? Per its rule, that needs a run + dated finding +
   decision-record version bump; this document does not do it.
3. Which state-duration sources dominate when they disagree — FAO-56, GDD anchors, or the noisy
   cycle tables? No answer without a sensitivity run.
4. Which external HSMM-for-phenology references are verifiable? The mechanism is owner-proposed
   and absent from the 84-paper matrix; it must not be cited as established prior art yet.
5. What is the acceptable false-alarm budget, and who owns the threshold decision?
6. Does a coherent multi-field dip with fast recovery (field 191) ever carry stress information,
   or should it always be routed to `observation_suspect`? Needs independent evidence.
7. Are the disputed 159-cycle boundaries to remain in the reference table with warnings, or be
   marked superseded in a future dated finding? No change made here.

---

## 14. References (verified in this repository unless marked)

- Owner critique of fields 191 and 192, 2026-12-05 (conversation record); spatial evidence:
  `../cycles/spatial_check_191_192.md`, `spatial_check_zoom_191/192.parquet`.
- Zhao, H., Gao, F., Anderson, M., Cirone, R., & Chang, G. J. (2025). Improving crop condition
  monitoring using phenologically aligned vegetation index anomalies — A case study in central
  Iowa. *International Journal of Applied Earth Observation and Geoinformation*, 139, 104526.
  doi:10.1016/j.jag.2025.104526. Full text at `PINN/Papers/` (filename contains a newline).
- Ruff, R. et al. (2021). A unifying review of deep and shallow anomaly detection. *Proc. IEEE*.
  Via `thesis_research/SSL_Proposal/literature_review_ssl.md`.
- Paul et al. (2025) colour-jitter warning; SeCo seasonal-invariance warning — via
  `00_SSL_questionnaire.md` Q8 answer and `lit_review/`.
- Shikhar & Sobti (2024), label-free MIM aerial AD with anomaly-suppression loss,
  arXiv:2404.08931; AnomalyBERT-style degradation — via `lit_review/04_agriculture_vegetation_stress.md`
  and `06_research_gaps_and_thesis_directions.md`.
- FAO-56 sugarcane $K_c$ values and stage lengths; Yan & Hunt cardinal temperature response;
  RUE canopy recurrence — as implemented in `thesis_implementation/src/ssl_anomaly/physics_hybrid/physics.py`
  and tabulated in `thesis_research/PINN/04_Experiment_Basis.md` §4.1.
- Kavats (2020) and Joshi (2024) notes on single-date transient dips as residual-cloud signatures:
  `thesis_research/SSL_Proposal/papers/notes/`.
- Hidden semi-Markov models: **[UNVERIFIED]** — owner-proposed candidate; no verified citation
  in the 84-paper matrix. Do not cite until checked.
- All other methods named here (HSMM forward–backward, Huber robust loss, isotonic calibration,
  MAD scaling) are standard statistical machinery; their *use in this thesis* is a design
  proposal, not an established result.

---

*End of specification. No implementation, no detector change, no cycle-row change, no training
pipeline change, no result change, no commit.*
