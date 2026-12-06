# 15 — Owner-Frozen Pre-Registration, Analytical `D1` Proof & Staged Evaluation Protocol (`[design-only]`)

**Date:** 2026-12-06  
**Status:** `FROZEN BEFORE EXECUTION` (`[design-only]`, **G0 Approved by Owner on 2026-12-06**; **G1 diagnostic code authorization NOT YET GRANTED**; maximum claim ceiling **L2** until `Stage 3` independent field validation).  
**Companion Formulation:** `Research/14_PISSM_Mathematical_Formulation.md`  
**Active OpenSpec Change:** `openspec/changes/pinn-identifiability-first-gates/`

---

## 1. Owner-Locked Numerical Pre-Registration (`Frozen 2026-12-06`)

All values below were explicitly selected and frozen by the repository owner on `2026-12-06` prior to any diagnostic run (`openspec` §4 & `todo.md` §A):

| Item / Gate | Frozen Pre-Registered Value / Rule | Scope & Notes |
|---|---|---|
| **OpenSpec Scope & Gate Status** | `Stage 0 + Stage 1 PISSM` + `Early Warning` + internal comparators (`A2`, `Stage 1 EnKF`); **`G0 = APPROVED`**; `G1` separate diagnostic authorization still required | No production implementation (`G3` forbidden); `Stage 2 S1` & `Stage 3` declared future extensions |
| **Stage 1 Weather Source** | `Open-Meteo Historical Weather` (`ERA5-Land` / `IFS`: `Tmax`, `Tmin`, `Tmean`, `RH`/`VPD`, solar radiation, wind, precip, `tcwv`, **`FAO-56 Penman-Monteith ET0`**) for `causal_nowcast_early` `w_{≤t}` (2020–2025; replaceable by Amir Kabir station); **`Open-Meteo Previous Runs / Single Runs` (`ECMWF IFS HRES`, `1–7 d` leads from March 2024+)** + live Forecast API for `true_forecast_risk` | Must be downloaded, hash-logged, and provenance-verified before any Stage-1 run; `2020–2023` stays `causal_nowcast_early` or explicit `forecast_proxy_perturbed` (never `ERA5` as multi-day forecast) |
| **Thermal Path & `G5` Margin** | Primary = cohort-relative `ΔT` (`L30 lwir11`, `≥2 px` interior erosion); Optional secondary `Stage 1` branch = `IMW LST → CWSI_LST` (`Wang 2015` + `NDVI` emissivity + `Open-Meteo T2/tcwv`; **no METRIC**). **`G5` Pass:** non-degrading `ΔAUPRC ≥ 0.0` AND `≥ 5%` MDM improvement (or `≤ −2 d` lead time) on water/heat injections + cross-sensor coherence | `L30 lwir11` TOA BT never called LST/CWSI in Stage 0; `IMW` error caveats (`PWV > 2 g/cm²`, bare soil) mandatory |
| **Stage 2 Sentinel-1 Contract** | Event-time `S1 GRD` (`VV`, `VH`, `VH/VV`, RVI/DPRVIc), strictly **per-orbit** (no cross-orbit intercept mixing), linear power before dB aggregation, noise-floor censoring | Absent in zarr; separately verified before use |
| **FAR Target & Alert Budget** | `FAR ≤ 5.0%` across negative control windows AND operational alert budget `≤ 2.0 alerts / field-season` | Computed separately from any threshold-selection fold |
| **Interval Coverage (`D3` / Cal)** | Empirical coverage of nominal `95%` predictive intervals within **`[88%, 98%]`** (`95% ± 7%` tolerance) | Evaluated under `zarr`-matched sparse cadence |
| **`D2` Parameter Dependence** | Maximum pairwise absolute correlation **`|ρ| ≤ 0.90`** across free parameters + finite profile-likelihood 95% CIs on training data | Any pair violating `>0.90` or unbounded CI is fixed, reparameterized, or dropped |
| **`D3` Parameter Recovery** | Relative recovery bias **`≤ 15%`** AND true parameter inside estimated `95% CI` in `[88%, 98%]` of sparse-cadence simulation trials | Cadence replicates L30/S30 empirical gaps (`5/7 d` median, up to `35–57 d` gaps) |
| **`D4` Saturation / Censoring** | Active-season clipped/saturated observation days **`≤ 25%`** (`κ` / high-cover upper plateau diagnostic) | If `>25%`, report `κ` as lower-bound-only or rely on `NDRE`/`SWIR` non-saturated channels |
| **`D6` Cross-Sensor Agreement** | On the 57 dual-sensor `L30/S30` dates: optical anomaly/state residuals agreement **`r ≥ 0.85`** (Pearson/CCC) with zero dual-date pseudo-replication | L30 and S30 always held out together in validation splits |
| **`AC-20 / D8` Minimum Effect** | Over empirical stage-aligned **`A2`**, achieve **`ΔAUPRC ≥ +0.03`** OR early-warning **`Δdelay ≤ −5.0 d`** on gradual/shock injections with non-inferior `FAR` | Preserves failure-honesty: if unmet, reject complex arm and document negative result |
| **`MDM` Severity Ladder** | 6-level perturbation ladder `S1..S6` spanning `0.5×..3.0× MAD` equivalent canopy/moisture/thermal perturbation across gradual, shock, and 1-date events | Distinct generative equations from `PISSM` (`AC-18` anti-circularity) |
| **Cohort `c(t)` Support Floor** | Leave-field-out concurrent cohort median requires **`n_valid_fields ≥ 15`** (of 32); log `low_support` below 15 and always report ablation **without `c(t)`** | Prevents small-sample noise or estate-wide event cancellation (`R3`) |
| **Max Assessable Gap Limit** | Intervals with **`Δt > 45 days`** flagged **`unassessable_gap`** (uncertainty propagates via `Q·Δt` / `OU`, no confident normal/alert call forced) | Prevents false certainty over extreme cloud blackouts (observed max up to 57 d) |
| **1-Date Transient Stress Rule** | Permitted via **Dual-Filter**: Huber/Student-t tracking protects state `B`, unweighted directional **`CST_stress`** (`NDMI/NDRE/SAVI` + optional `L30 ΔT > 0`) + cold-cloud veto + spatial coherence **`≥ 2/8`** valid interior neighbors (`≥ 25%`) | Rejects 1-px unmasked clouds (`ψ → ψ_min`) while preserving sub-field patches and estate/field-wide stress |
| **`Early Warning` Output Labels** | Mandatory separation of **`causal_nowcast_early`** (`y_{1:t}`, `w_{≤t}`) vs **`true_forecast_risk`** (`x_{t|t}` + **genuine issued `1–7 d` forecast weather** `w_fcst_{t+1:t+h}` via `Previous Runs` `IFS HRES` Mar 2024+ / live Forecast API) | Historical `ERA5` or `0h`-stitched `Historical Forecast` strictly forbidden as multi-day `w_fcst`; `2020–2023` labeled `causal_nowcast_early` or `forecast_proxy_perturbed` |
| **Harvest / Reset Coherence** | Reset triggers only when joint physical evidence holds: `ΔSAVI < −δ_harv` + **`SWIR/NDTI` residue signature** + age `φ ≥ φ_min,harv` + (**2-date `pending` confirmation** OR **`≥ 35%` coherent within-field swath**) | Pre-maturity non-residue drops flagged `early_loss_suspect` (`R5` blind-spot guard) |
| **`τ_c` / Cycle Ambiguity Rule** | If `τ_c` posterior is multimodal (entropy above threshold) or `α_{f,c}` destabilizes early cycle, fall back gracefully to **`DOY/AGDD + OU` baseline**, then **`A2` comparator** | Prevents cycle-start misassignment from fabricating phase anomalies (`R2`) |
| **Invariance Tolerance & Splits** | `||G(Y_{1:T}, W_{1:T}, t) − G(Y_{1:t−1}, W_{1:t}, t)||_∞ ≤ ε = 1e−6` on pre-registered test dates (`AC-16`); **`LOFO` + `LOYO` (`≥ 30 d` seasonal buffer)**, paired `L30/S30` holdout | Prevents pixel-level spatial leakage (`STS-NET` trap) and temporal leakage |

---

## 2. Source Reconciliation & Verified Data Provenance (`OpenSpec §1` & `R1–R7` / `F1–F5` / `C1–C5`)

### 2.1 Reconciliation of Design v2 (`06`), Technical Review (`07`), Gate (`08`), Synthesis (`11`) & `PISSM` (`14`)

| Review / Gate Item | Original Issue | Resolution Frozen in `PISSM` (`14_`) & This Protocol |
|---|---|---|
| **`F1` (Scale ambiguity)** | `(ε_RUE, fPAR, g_c)` unidentifiable up to `B` rescaling | Reparameterized around reduced `κ = ε_RUE·fPAR_max` with anchored relative `B ∈ [0,1]` and training-quantile observation bounds (`§3.1`) |
| **`F2` (`k_VPD` unidentifiable)** | Zero local variation; bound-hitting in prior fit | Excluded (`f_W ≡ 1`) in `Stage 0`; literature-fixed / profile-likelihood checked (`|ρ| ≤ 0.90`, finite CI) in `Stage 1` |
| **`F3` / `D5` (Senescence vs harvest)** | `γ_sen` absorbs harvest drop | Explicit SWIR/NDTI + `φ_min` + `pending` harvest/reset hypothesis competing with continuous dynamics; `D5` with/without ablation required |
| **`F4` (Observation mapping)** | Arbitrary ungrounded VI curves; no LAI truth | Bounded monotonic family (`SAVI`, `EVI2`, `NDMI`, `S30 NDRE`, `L30 ΔT`) fit on training fields only; zero LAI/biomass claims; Fisher/residual contribution per channel |
| **`F5` / `AC-04` (Gap uncertainty)** | Zero process noise hides uncertainty between scenes | `Var(η_B) = Q_B·Δt`, `Var(η_φ) = Q_φ·Δt`, `Var(η_s) = σ_{s,∞}²(1 − e^{−2Δt/τ_s})`, strictly non-decreasing on gaps (`Δt > 45 d` flagged unassessable) |
| **`C1` / `AC-01, AC-03`** | Daily emission notation fabricated missing observations | Corrected: emission `L_d = p(y_{t_k} | x_{t_k})` at actual valid scene dates `t_k` only, `L_d = 1` on unobserved days |
| **`C2` / `R3` (Clock mismatch)** | Mixing GDD hazards with day durations | `Stage 0` uses single effective-day clock; `Stage 1` steps continuous state over daily thermal-time `Δφ(T)` + fixed timescale `τ_s` in physical days (no mixed clocks in one transition) |
| **`C3` / `R7` / `AC-05`** | Reanalysis `w_{≤t}` confused with early-warning forecast | Strict separation: `causal_nowcast_early` (`w_{≤t}`) vs `true_forecast_risk` (`w_fcst` only) |
| **`C4` / `AC-07`** | Delayed green-up scored as stress | Explicit `phenological_shift` / causal cycle-vigor `α_{f,c}` (`[0.65, 1.35]`) + `A2` `AGDD` comparator + negative control test |
| **`C5` / `AC-13`** | Residual directly resets `B` (circularity) | Residuals never force a reset; reset requires joint `ΔSAVI + SWIR/NDTI + φ_min + coherence/pending` management evidence |
| **`R1` (`scene_inventory.parquet`)** | Referenced nonexistent parquet | Replaced strictly by `zarr` coordinate `time`, `item_id`, `status` (verified in `cycles/provenance.json`) |
| **`R2` (`AC-08` trivial on prior)** | Prior didn't see `y_t` so single-outlier rule was vacuous | Moved single-observation rule to **Dual-Filter monitoring innovation & decision gate** (`CST_stress` + cold-cloud veto + `≥2/8` spatial coherence) |
| **`R4` / `AC-19` (No ground truth)** | Needed independent field labels | Explicit `L2` ceiling; `Stage 3` field labels (`irrigation/harvest/ECe/yield`) marked `absent` until acquired |
| **`R5` (`AC-18, AC-20` thresholds)** | Missing numeric thresholds | Frozen in `§1` above by Owner UI decision (`2026-12-06`) |
| **`R6` (Cross-fitting + local zarr QC)** | Global fit leaks across fields/years; zarr checks pending | Mandatory `LOFO + LOYO` cross-fitting; local zarr QC checks enumerated in `todo.md §B` |

### 2.2 Historical L2 Preservation & Local Provenance Verification
- **Historical Evidence Statement (`openspec 1.5`):** The prior 490-field Landsat study (`thesis_implementation/data/studies/physics_hybrid_growth/real_v1/summary.json`, SHA `8e99f51c`; Finding 29; `Research/README.md` Table 2 `E1–E7`) is preserved strictly as **historical L2 synthetic-sensitivity evidence**, NOT physiological parameter identification and NOT transferable to the 32-field HLS subset without independent validation. Its empirical lessons (`E3`: hybrid lagged gradual-stall `0.116 / 65d` vs `0.565 / 39d` for `E1_gdd_phase`; `E4`: soft physics loss `Δ=0.0000`) directly motivate `PISSM`'s structural (non-soft-loss) state-space design.
- **Provenance Verified inside `PINN/cycles/provenance.json` & `PINN/cycles/extract_cycles.py`:**
  - `zarr`: `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr` (`sha256: 646cb5bf09d30aab28ab9bc1a23dbc6faba81029bf2443f423a39d19d7a22583`, built UTC `2026-12-05T14:29:39`);
  - `roi`: `/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson` (`sha256: 6c6918e05dec681926befbe7876e6ab841b7032b41d9b852ab0bc74f7eecbb43`), `32` fields, `EPSG:32639`, `100×164` 30 m grid;
  - Composition: `L30 = 315` scenes, `S30 = 317` scenes, `57` dual-sensor dates (`1824` field-dual events / `32` fields), `2020-01-05 .. 2025-12-30`;
  - Boundary erosion (`3×3`, 1-px): `0` empty fields, interior pixel counts `172` (field 199) to `205` (fields 191, 194);
  - `lwir11` TOA BT audit (`10,080` field-scenes): `raw ∈ [0.1121, 0.5632]` → `BT_K ∈ [284.36 K, 329.47 K]`, `0` quarantined, **not LST** (`lst_conversion: absent`);
  - Cross-repo note: `/home/mahdi/RS/Thesis/Data/...`, `../thesis_implementation/`, and `../thesis_research/memory/` live outside this cloud sandbox and remain to be directly checked on the owner's workstation (`todo.md §B`).

---

## 3. Analytical `D1` Identifiability Proof & Sparse Observation Calculus (`OpenSpec §2–§3`)

### 3.1 Scale Invariance Proof (`OpenSpec 2.1`)
Consider rescaling the latent canopy state $B'_t = c\, B_t$ with $c > 0$, keeping $\phi_t$ and $s_t \in [0, 1]$ fixed (away from saturation clipping $B=1$). Substituting into `Research/14` §2.1:

$$\frac{dB'}{dt} = (c\,\kappa)\,\alpha_{f,c} f_T f_W (1 - s_t)\, \frac{B'_t}{c}\!\left(1 - \frac{B'_t}{c}\right) - \gamma_{\text{sen}}\,\sigma\!\left(\frac{\phi_t - \phi_{\text{sen}}}{w_{\text{sen}}}\right) B'_t$$

$$\Longleftrightarrow \quad \frac{dB'}{dt} = \kappa\,\alpha_{f,c} f_T f_W (1 - s_t)\, B'_t\!\left(1 - \frac{B'_t}{c}\right) - \gamma_{\text{sen}}\,\sigma(\cdot)\,B'_t$$

Simultaneously, transforming the observation curves $h'_m(B', s) = h_m(B'/c, s) = a_m + (b_m c^{-\beta_m})(B')^{\beta_m} - c_m s$ and scaling process/initial uncertainties $Q'_B = c^2 Q_B$, $P'_{B,0} = c^2 P_{B,0}$ leaves the entire observation likelihood $p(\mathbf{y}_{1:K} \mid \theta)$ **mathematically invariant**.
- **Identifiable Equivalence Class:** Only after fixing the dimensionless ceiling $B \in [0, 1]$ via training-quantile anchors $h_m(0, 0)$ (bare-soil $q_{05}$) and $h_m(1, 0)$ (peak-canopy $q_{98}$) does $c=1$ lock uniquely.
- **Resulting Identifiable Combinations:**
  1. $\kappa = \varepsilon_{\text{RUE}}\cdot \mathrm{fPAR}_{\max}$ (reduced intrinsic growth rate — **never** decompose into $\varepsilon_{\text{RUE}}$ vs $\mathrm{fPAR}_{\max}$);
  2. Relative product $b_m \, B^{\beta_m}$ anchored to $[0, 1]$;
  3. Signal-to-noise ratios $c_{\text{NDMI}}/\sigma_{\text{NDMI}}$, $c_{\text{NDRE}}/\sigma_{\text{NDRE}}$, $c_T/\sigma_{\Delta T}$ relative to OU scale $\sigma_{s,\infty}$;
  4. Dimensionless cycle capacity ratio $\alpha_{f,c}$ (identifiable only under tight log-normal prior $\sigma_\alpha = 0.12$ and causal early-growth-only updating).

### 3.2 Complete `D1` Analytical Parameter Classification (`OpenSpec 2.2–2.8`)

| Parameter | Dimension / Domain | Analytical Status (`D1`) | Treatment / Action |
|---|---|---|---|
| $\kappa$ | $\text{d}^{-1}$ (`Stage 0`) / $\text{GDD}^{-1}$ (`Stage 1`), $>0$ | **Identifiable** once $B \in [0, 1]$ is quantile-anchored | Pooled population parameter; lower-bound reported if `D4 > 25%` |
| $\alpha_{f,c}$ | Dimensionless, $[0.65, 1.35]$ | **Conditionally identifiable** under tight prior & early-only update | Causal log-normal prior $\mathcal{N}(0, 0.12^2)$; absorbs Plant/Ratoon vigor without absorbing late stress |
| $\mathrm{fPAR}(B)$ shape | Absorbed into $B(1-B)$ / $\kappa$ | **Structurally absorbed (`F1`)** | Not separately parameterized |
| $k_{\text{VPD}}$ | $\text{kPa}^{-1}$ (`Stage 1` only) | **Non-identifiable in `Stage 0` (`absent`)**; collinear risk in `Stage 1` | Excluded in `Stage 0`; literature-fixed sensitivity in `Stage 1` unless `D2` passes (`|ρ| ≤ 0.90`, finite CI) |
| $\gamma_{\text{sen}}, \phi_{\text{sen}}, w_{\text{sen}}$ | Rate & age onset | **Confounded with harvest (`D5` / `F3`)** | Tight agronomic prior; reported phenomenological; `D5` with/without reset required |
| $\tau_s, \sigma_{s,\infty}, Q_B, Q_\phi$ | Days / variances $>0$ | **Identifiable** via multi-interval innovation covariance $\Lambda_k(\Delta t_k)$ | Strictly $>0$; cannot decrease over missing days (`Q·Δt`) |
| $a_m, b_m, \beta_m, c_m, \mathbf{R}_{\text{sensor}}$ | Per-channel map & noise | **Identifiable** under sign constraints & training endpoints | Fit strictly on training fields; drop channels with negligible Fisher information (`F4`); `c_T` gated by `G5` |

### 3.3 Sparse Acquisition Indexing, Missingness & Censoring Taxonomy (`OpenSpec 3.1–3.6`)
- **Acquisition Indexing:** Let $\mathcal{T}_p = \{t_1 < t_2 < \dots < t_K\}$ be actual `L30`/`S30` valid dates for pixel $p$, with $\Delta t_k = t_k - t_{k-1} \ge 1$ day. Dual-sensor dates (`L30` and `S30` on identical UTC calendar day) collapse into **one single epoch $t_k$** with stacked joint observation vector and cross-sensor covariance $\mathbf{R}_{\text{dual}}$ ($\rho \in [0.5, 1.0]$).
- **Likelihood Factorization:** On any calendar day $d$:
  $$L_d(\theta) = \begin{cases} p\big(\mathbf{y}_{p, t_k} \mid \mathbf{x}_{p, t_k}, \theta\big) & \text{if } d = t_k \in \mathcal{T}_p \\ 1 & \text{otherwise (no observation fabricated)} \end{cases}$$
- **Missing vs Invalid vs Censored Taxonomy (`OpenSpec 3.6`):**
  1. **`missing_no_pass`:** No satellite acquisition on day $d$ $\Rightarrow L_d=1$, state & uncertainty advance continuously (`Q·Δt`, OU propagation).
  2. **`invalid_qa`:** Scene acquired, but pixel fails `fmask` (`bit 1 cloud`, `bit 2 cloud_adjacent`, `bit 3 cloud_shadow`, `255 nodata`, or `< 1–2 px` boundary erosion, or `valid_frac < tau_valid`) $\Rightarrow$ excluded from likelihood ($L_d=1$) and advances uncertainty identically to missing days; if post-QA check triggers `cloud_suspect` cold-cloud veto, robust tracker applies Huber downweight $\omega \ll 1$ and alert gate sets $V^{\text{cloud}}=0$.
  3. **`censored_saturated`:** Valid pixel where optical `NDVI/SAVI` reaches canopy saturation plateau (`B > B_sat` or `D4` upper ceiling) or `S1` hits noise floor (`Stage 2`) $\Rightarrow$ likelihood switches to censored/bounded gradient or prioritizes non-saturated `NDRE`/`NDMI`/`ΔT` channels rather than pretending zero growth noise.

---

## 4. Staged Data-Contract Zonal & Pixel Tensor Schema (`todo.md §C`)

Before any diagnostic run (`G1`), Stage-0 and Stage-1 preprocessing produces a single reproducible read-only input package (never mutating `cycles/` or raw zarr):

1. **Pixel-Level Interior Tensor (per field $f$, `HDF5/Zarr/NPZ` temp artifact):**
   - Coordinates: `field_id`, `pixel_idx` (`N_f ∈ [172, 205]` after 1-px erosion; `interior_2px_mask` boolean for `lwir11`), `time` (`datetime64[D]`, unique acquisition dates $\le 575$), `sensor_mask` (`{L30_only, S30_only, DUAL_L30_S30}`).
   - Channels: `SAVI`, `EVI2`, `NDMI`, `NDVI` (`L30/S30`), `NDRE` (`S30` / NaN on `L30`), `SWIR1`, `NDTI` (residue), `BT_K` (`L30 lwir11` / NaN on `S30`), optional Stage-1 `IMW_LST_K`, `CWSI_LST`, plus `valid_pixel_mask`, `fmask_bits`, `blue_spike_flag`.
2. **Field-Day Context & Stage-1 Forcing Table (`Parquet`):**
   - `field_id`, `date`, `stage_label` (`Stage0` / `Stage1` / `Stage2`), `delta_t_days`, `unassessable_gap_flag` (`delta_t > 45`), `valid_frac_optical`, `valid_frac_thermal`, `n_valid_cohort_fields`, `c_t_low_support_flag` (`n_valid_cohort_fields < 15`), `Tmax`, `Tmin`, `Tmean`, `VPD_kPa`, `ET0_mm`, `precip_mm`, `tcwv_kg_m2`, `fcst_horizon_h` (strictly tagged `analysis` vs `issued_forecast`).
3. **Model Output Schema (`anomaly_timeline.parquet`):**
   - `field_id`, `date`, `stage_label`, `protocol_label` (`causal_nowcast_early` vs `true_forecast_risk`), `anomaly_score_median`, `anomaly_score_q85`, `affected_area_frac`, `ew_risk_score`, `cloud_suspect_frac`, `harvest_reset_state` (`none | pending | confirmed | early_loss_suspect`), `fallow_suppressed_frac`, `tau_c_ambiguity_fallback`.

---

## 5. Falsifiable Evaluation Protocol (`Stage 0` + `Stage 1` + `Early Warning`)

### 5.1 Leakage-Free Cross-Validation Splits
- **`LOFO` (Leave-One/Group-Fields-Out):** 4-to-8 field spatial folds across the 32 fields (never splitting pixels of the same field across train/eval — fixes `STS-NET` leakage). Note honestly in every report that all 32 fields belong to one contiguous estate unit (`D1` geographic correlation limit).
- **`LOYO` (Leave-One-Year-Out):** Hold out each full growing season/year (`2020..2025`) with a **`±30 day` temporal buffer** around split boundaries; dual-sensor `L30/S30` pairs on the same day are never split between train and evaluation.
- **Strict Fit Isolation:** All observation curve parameters $(a_m, b_m, \beta_m, \mathbf{R})$, quantile anchors, and population $\kappa$ fit **strictly inside training folds**. Alert operating thresholds are selected on nested calibration folds, never on the reported evaluation slice (`Research/07` §4.2).

### 5.2 Non-Circular Synthetic Injection Benchmark (`AC-18` Compliant)
To avoid testing `PISSM` on perturbations generated by `PISSM` itself, synthetic anomalies are injected directly onto clean empirical observation trajectories (or independent mechanistic `APSIM/FAO-56` forward perturbations in `Stage 1`) across the 6-level `MDM` ladder (`S1..S6`):
1. **Gradual Growth Stall (`E3` remediation):** Slow sustained growth suppression (`15–45%` slope reduction over `20–50 d` prior to visible greenness peak).
2. **Sudden Heat + VPD Shock:** Acute `5–14 d` stomatal closure signature (`L30 ΔT` rise `+1.5..+4.0 K`, `NDMI` drop, lagging `SAVI` slowdown).
3. **1-Date Transient Water Stress:** Single-pass coordinated multi-band stress (`Δt ≥ 10 d` flanking window; `≥ 2/8` coherent cluster or whole field; `NDMI` down + `ΔT` up) recovering on the subsequent pass.
4. **Non-Stress Phenological Shift (`AC-07`):** Pure `±15..30 d` green-up delay or early winter slowdown under cold `Tmean` — **must NOT trigger stress**.

### 5.3 Mandatory Negative Controls (`FAR ≤ 5%` Target)
1. **Isolated 1-px Unmasked Cloud/Shadow:** Single pixels spiked bright/cold (`ΔT < −3 K` or Blue/Red aerosol burst) $\Rightarrow$ must be vetoed / downweighted (`ψ → ψ_min`).
2. **Winter Slowdown (`Khuzestan Dec–Feb`):** Low growth rate during `Tmean < 14°C` under `Stage 1 AGDD` $\Rightarrow$ zero anomaly inflation.
3. **Fallow / Short Weed Green-Up Pulse (cf. field 191 pattern):** Transient sub-threshold greenness blip during bare rest $\Rightarrow$ suppressed by energy gate.
4. **Confirmed Harvest & Pre-Harvest Sucrose Ripening:** Abrupt drop with `SWIR/NDTI` residue signature at `φ ≥ φ_min` $\Rightarrow$ routed to `harvest_reset`, not stress alert.

### 5.4 Ablation & Comparator Arms (`D8 / AC-20`)
Every evaluation run reports `Stage 0` and `Stage 1` explicitly across:
- **`A2` Baseline:** Stage-aligned simple difference (`Zhao et al. 2025` `AGDD/DAE` pixel-first);
- **`PISSM-Opt` (`Stage 0`):** Optical-only `(SAVI, EVI2, NDMI, NDRE)` without thermal;
- **`PISSM-Full` (`Stage 0` & `Stage 1`):** Full Dual-Filter `(B, φ, s)` + `G5` cohort `ΔT` + two-level spatial readout;
- **`PISSM + BOCPD`:** Adding explicit Bayesian online change-point reset hazard;
- **`>=2-pass` Ablation:** Replacing `Δt`-aware 1-date `CST` with rigid `≥2` consecutive pass filter (quantifying transient event loss);
- **`Stage 1` Optional `IMW CWSI_LST`:** Replacing/augmenting cohort `ΔT` with `IMW CWSI_LST`;
- **`Stage 1` Internal Research Comparator (`EnKF-FAO56`):** Lightweight ensemble assimilation into FAO-56 water balance (internal benchmark only, excluded from supervisor proposal framing per owner instruction).

### 5.5 Gate Matrix & Fail-Closed Stopping Rules (`G0–G5`)

| Gate | Requirement to Pass | Status | Fail-Closed Consequence |
|---|---|---|---|
| **`G0`** | Complete specs, equations (`14_`), pre-registration (`15_ §1`), OpenSpec alignment | **APPROVED (2026-12-06)** | Holds until owner signs |
| **`G1`** | Separate owner authorization for read-only local data QC (`todo §B`) & diagnostic `D2–D8` scripts | **PENDING OWNER** | Zero execution allowed |
| **`G2`** | `D1–D3` PASS (`|ρ| ≤ 0.90`, finite CIs, `bias ≤ 15%`, `cov ∈ [88%, 98%]`) + `AC-16` (`ε ≤ 1e-6`) + `D4–D8` | **NOT EVALUATED** | Simplify parameters or fall back to `DOY/OU` or `A2`; **never** expand parameters or claim physics |
| **`G3`** | Separate implementation OpenSpec change after `G2` pass | **FORBIDDEN** | Production code & checkpoints untouched |
| **`G4`** | Harvest-vs-stress confusion & negative controls (`FAR ≤ 5%`, `SWIR` reset accuracy) | **NOT EVALUATED** | Retain `early_loss_suspect` flag; no stress claim on ambiguous drops |
| **`G5`** | Thermal admission (`ΔAUPRC ≥ 0` AND `MDM −5%` or `delay −2 d` + `r_L30/S30 ≥ 0.85`) | **NOT EVALUATED** | Drop thermal (`PISSM-Opt`); report thermal uninformative |
