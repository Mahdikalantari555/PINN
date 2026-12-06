# 14 — Frozen Mathematical Formulation (`[design-only]`): Physics-Informed State-Space Model (`PISSM`)

**Date:** 2026-12-06  
**Status:** DESIGN FREEZE CANDIDATE (`[design-only]`). No production or diagnostic code written; gates `G0–G3` remain pending (`openspec/changes/pinn-identifiability-first-gates/`). Maximum scientific claim remains **L2** until `Stage 3` independent field validation exists.  
**Inputs & Decisions Reflected:** `AGENTS.md` (staged data contract + Ponytail/parallel hygiene), `Research/06`–`08`, `Research/11`, `Research/12_Early_Warning_Proposal.md`, `Research/13_External_Search_Literature_Log.md` (§5 continuous-time SDE, crop-clock EnKF, dual-filter `CST+SPRT`), and owner approvals (2026-12-06):
1. Population/field-regularized intrinsic growth rate $\kappa$ + bounded causal cycle-level vigor factor $\alpha_{f,c}$ (prevents older-ratoon confounding without absorbing sudden intra-cycle stress);
2. Pixel-level continuous-time base model + two-level spatial aggregation (`median`, upper quantile, affected-area fraction) executed with vectorized NumPy / smart CPU workers;
3. Document `EnKF` on FAO-56 / simple water balance strictly inside internal research docs (`14_`, `todo.md`) as a secondary `Stage 1` comparison arm (NOT part of the core `PISSM` proposal for the supervisor consultation deck).

---

## 1. State Vector, Causal Protocol & Staged Forcing

For every polygon-eroded interior pixel $p \in \mathcal{P}_f$ of field $f$ at continuous time $t$ (evaluated at actual valid acquisition timestamps $t_k \in \mathcal{T}_p$, with irregular spacing $\Delta t_k = t_k - t_{k-1} > 0$), define the 3-dimensional biophysical state:

$$\mathbf{x}_{p,t} = \begin{bmatrix} B_{p,t} \\ \phi_{p,t} \\ s_{p,t} \end{bmatrix}, \qquad B_{p,t} \in [0, 1],\quad \phi_{p,t} \ge 0,\quad s_{p,t} \in [0, 1]$$

where:
- **$B_{p,t}$:** Relative latent canopy cover/vigor on $[0, 1]$, strictly **not** absolute LAI or absolute biomass (`AGENTS.md` §Scientific Traps; scale fixed by constrained training-only observation bounds).
- **$\phi_{p,t}$:** Cumulative physiological/phenological age since active cycle emergence/reset ($\text{days}$ in `Stage 0`, $\text{AGDD}$ in `Stage 1`). Prevents Khuzestan winter slowdown and staggered planting/harvest from triggering false stress (motivated by *Field Crops Res.* 2023 crop-clock regulation and Zhao et al. 2025 `AGDD > DAE > DOY`).
- **$s_{p,t}$:** Latent physiological stress/growth-attenuation factor ($s=0$ denotes unstressed potential growth given $\phi$ and weather; $s \to 1$ denotes full growth suppression / stomatal & canopy water stress).

### Causal vs Forecast Protocols (`AC-05` Guard)
- **`causal_nowcast_early(p, t_k)`:** State prior $\hat{\mathbf{x}}_{p, t_k|t_{k-1}}$ depends strictly on $y_{p, 1:t_{k-1}}$ and Stage-1 weather $w_{\le t_k}$; anomaly score uses current observation $\mathbf{y}_{p, t_k}$ only against that causal prior.
- **`true_forecast_risk(p, t_k \to t_k + h)`:** Propagates $\hat{\mathbf{x}}_{p, t_k|t_k}$ forward over $h$ days using **genuine issued forecast weather** $w^{\text{fcst}}_{t_k+1:t_k+h}$ (`Open-Meteo Previous Runs / Single Runs` `ECMWF IFS HRES` 1–7 d leads from **March 2024+** and live Forecast API — never post-hoc `ERA5` reanalysis or `0h`-stitched series), emitting cumulative water-deficit/stress probability before the next clear pass (`2020–2023` evaluates `causal_nowcast_early` or explicit `forecast_proxy_perturbed` only).

### Staged Input Contract
- **Stage 0 (`hls_farms_subset_2020_2025.zarr` alone):** Daily weather drivers $f_T(\cdot), f_W(\cdot), s^{\text{prior}}$ collapse to unit / neutral baseline ($f_T \equiv 1, f_W \equiv 1, s^{\text{prior}} = 0$), and $\Delta\phi_d = 1$ effective day per day (optionally modulated only by static deterministic solar-daylight curve if pre-registered, never calendar-DOY stress lookup).
- **Stage 1 (Declared Weather Extension, e.g., Open-Meteo `ERA5/IFS` or station):** Enables daily thermal-time step $\Delta\phi_d = \mathrm{clip}(T_{\text{mean},d} - T_{\text{base}}, 0, T_{\text{cap}} - T_{\text{base}})$ with Keating cardinal temperatures $(T_{\text{base}}=9^\circ\text{C}, T_{\text{opt}}=32^\circ\text{C}, T_{\text{ceil}}=45^\circ\text{C})$, thermal growth modifier $f_T(T_d)$, VPD/demand modifier $f_W(\text{VPD}_d)$ (sensitized/regularized per `D2`), exogenous soil-water stress prior $s^{\text{prior}}_d$ from a minimal FAO-56 root-zone depletion budget (`Ks`), and optional `IMW LST → CWSI_LST` (`tcwv`, `T2`).
- **Stage 2 (Declared Sentinel-1 Extension):** Adds event-time per-orbit `(VV, VH, VH/VV)` observation likelihood terms sensitive to sub-canopy waterlogging and stalk moisture shifts during long cloud gaps.

---

## 2. Continuous-Time State Transitions Across Irregular $\Delta t_k$

Between two valid acquisition dates $t_{k-1}$ and $t_k$ ($\Delta t_k = t_k - t_{k-1}$ days), no synthetic satellite observations are fabricated (`L_d = 1` on unobserved days; `openspec` Requirement: Sparse-observation state dynamics).

### 2.1 Continuous-Time Drift & Process Noise (`SDE` / Daily Integration)
Over days $d \in \{t_{k-1}, \dots, t_k - 1\}$ (integrated analytically/RK2 over $\Delta t_k$ in `Stage 0`, or stepped over daily weather forcing in `Stage 1` without emitting synthetic satellite likelihoods):

1. **Phenological Clock $\phi$:**
   $$\phi_{p, d+1} = \phi_{p, d} + \Delta\phi_d + \eta_{\phi, d}, \qquad \mathrm{Var}(\eta_{\phi, k}) = Q_\phi \, \Delta t_k$$

2. **Relative Canopy Growth $B$ (Identifiable Reduced Parameterization $\kappa$ + Cycle Capacity $\alpha_{f,c}$):**
   $$\frac{dB_p}{dt} = \underbrace{\kappa \cdot \alpha_{f,c}(t) \cdot f_T(T_t) \cdot f_W(\text{VPD}_t) \cdot (1 - s_{p,t}) \cdot B_{p,t}\big(1 - B_{p,t}\big)}_{\text{growth attenuated by temperature, atmospheric demand, and latent stress}} \;-\; \underbrace{\gamma_{\text{sen}} \, \sigma\!\left(\frac{\phi_{p,t} - \phi_{\text{sen}}}{w_{\text{sen}}}\right) B_{p,t}}_{\text{natural pre-harvest maturation/senescence}}$$
   with continuous-time process noise variance strictly non-decreasing across cloud gaps:
   $$\mathrm{Var}(\eta_{B,k}) = Q_B \, \Delta t_k \qquad (Q_B > 0)$$
   - **Population/Field $\kappa$ + Causal Cycle Capacity $\alpha_{f,c}(t)$ (D1 Identifiability Fix):** $\kappa$ is shared/tightly pooled across training fields so it cannot drift per-field to absorb chronic stress. To accommodate biological vigor differences between Plant and Ratoon cycles without knowing variety/ratoon numbers, $\alpha_{f,c} \in [0.65, 1.35]$ has a tight prior $\log \alpha_{f,c} \sim \mathcal{N}(0, \sigma_\alpha^2)$ (e.g., $\sigma_\alpha \approx 0.12$), **initialized at $1.0$ upon each cycle reset and updated strictly causally via low-gain filtering only during clean unstressed canopy establishment ($\phi_{p,t} \in [\phi_{\text{est}}, \phi_{\text{peak}}]$, $s_{p,t|t-1} < s_{\text{thresh}}$)** — never retroactively over $y_{1:T}$.
   - **Keating Maturity Guard:** $\sigma((\phi - \phi_{\text{sen}})/w_{\text{sen}})$ models mild pre-harvest dry-down / sucrose accumulation so normal late-cycle ripening is not penalized as acute stress.

3. **Latent Stress Attenuation $s$ (Continuous-Time Ornstein–Uhlenbeck Process):**
   $$s_{p, t_k^-} = e^{-\Delta t_k / \tau_s} s_{p, t_{k-1}} + \big(1 - e^{-\Delta t_k / \tau_s}\big)\, s^{\text{prior}}_{p, t_k} + \eta_{s, k}$$
   $$\mathrm{Var}(\eta_{s, k}) = \sigma_{s,\infty}^2 \left(1 - e^{-2\Delta t_k / \tau_s}\right)$$
   - Notice: As $\Delta t_k \to \infty$ during prolonged cloud cover, $\mathrm{Var}(\eta_{s,k})$ approaches the stationary ceiling $\sigma_{s,\infty}^2$ (saturating uncertainty cleanly, never collapsing to zero or exploding linearly forever).
   - At `Stage 0`, $s^{\text{prior}} \equiv 0$, so $s$ decays exponentially toward healthy potential growth at timescale $\tau_s$ unless sustained spectral/thermal evidence pushes it up. At `Stage 1`, high FAO-56 root-zone water deficit raises $s^{\text{prior}} > 0$ even across cloud gaps.

---

## 3. Multi-Channel Observation Model, Dual-Sensor Dates & Dual-Filter 1-Date Discrimination

### 3.1 Constrained Observation Vector $\mathbf{y}_{p, t_k}$ (No `LAI` Required)
At each valid acquisition $t_k$ passing HLS `fmask` erosion (`>= 1` px boundary erosion for optical, `>= 2` px for 100 m `lwir11` thermal), the available channels at pixel $p$ depend on active sensors:

$$\mathbf{y}_{p, t_k} = \mathbf{h}_{\text{sensor}(t_k)}\big(B_{p,t_k},\, s_{p,t_k}\big) + \boldsymbol{\varepsilon}_{p, t_k}, \qquad \boldsymbol{\varepsilon}_{p, t_k} \sim \mathcal{N}\big(\mathbf{0},\, \mathbf{R}_{\text{sensor}(t_k)}\big)$$

Channel equations (fitted on **training fields only**, monotonic bounded shapes):
1. **Structural/Greenness channels (`L30` & `S30`):**
   - $h_{\text{SAVI}}(B) = a_{\text{SAVI}} + b_{\text{SAVI}} \, B^{\beta_{\text{SAVI}}}$ ($\beta_{\text{SAVI}} \in [0.5, 1.5]$, soil-adjusted linear-to-moderate canopy);
   - $h_{\text{EVI2}}(B) = a_{\text{EVI2}} + b_{\text{EVI2}} \, B^{\beta_{\text{EVI2}}}$ (higher-biomass sensitivity before saturation).
2. **Pre-visual / High-LAI & Moisture channels (`L30` & `S30` `NDMI`; `S30`-only `NDRE`):**
   - $h_{\text{NDMI}}(B, s) = a_{\text{NDMI}} + b_{\text{NDMI}} \, B^{\beta_{\text{NDMI}}} - c_{\text{NDMI}} \, s$ ($c_{\text{NDMI}} > 0$: canopy water deficit lowers SWIR-moisture directly);
   - $h_{\text{NDRE}}(B, s) = a_{\text{NDRE}} + b_{\text{NDRE}} \, B^{\beta_{\text{NDRE}}} - c_{\text{NDRE}} \, s$ ($c_{\text{NDRE}} > 0$, `S30` Red-Edge mitigates dense-canopy saturation above $\text{LAI}>3\text{–}5$).
3. **Thermal channel (`L30`-only `lwir11`, admission-gated `G5`):**
   - Baseline (`Stage 0` & safe `Stage 1`): cohort-relative $\Delta T_{p,t_k} = \mathrm{BT}_{p,t_k} - \mathrm{median}_{q \in \text{valid cohort}}(\mathrm{BT}_{q, t_k})$ (removes scene-wide atmospheric path variation);
   - Optional secondary branch (`Stage 1` only): $\text{CWSI}_{\text{LST}}$ via Wang et al. (2015) Improved Mono-Window (`lwir11` + $\varepsilon(\text{NDVI})$ + Open-Meteo `T2`, `tcwv`);
   - Observation map: $h_{\Delta T}(B, s) = -\delta_B B + c_T \, s$ ($c_T > 0$: stomatal closure warms canopy *before* chlorophyll collapses).

### 3.2 Handling the 57 Dual-Sensor Same-Day (`L30` + `S30`) Dates
On dates $t_k$ where both `L30` and `S30` observe pixel $p$ on the same calendar day ($\Delta t = 0$):
- **Rule (No pseudo-replication / double counting):** Never run two sequential Kalman updates on the same day. Instead, construct a **single joint update** stacking harmonized optical channels and sensor-unique channels (`NDRE` from `S30`, $\Delta T$ from `L30`) with cross-sensor residual correlation $\rho \in [0.5, 1.0]$ on shared optical bands (`SAVI`, `EVI2`, `NDMI`) inside block covariance $\mathbf{R}_{\text{dual}}$, and always hold both sensors out together in cross-validation splits (`AGENTS.md`).

### 3.3 Dual-Filter Architecture: 1-Date Transient Stress vs Unmasked Cloud (*Aerospace 2026* & *Aerosp. Sci. Technol. 2026*)
A rigid `>= 2` consecutive pass filter fails when gaps span 10–30 days; conversely, standard Huber weighting hides real abrupt 1-date water stress. We separate state propagation from anomaly detection:

1. **Prior Prediction & Unweighted Monitoring Innovation:**
   $$\hat{\mathbf{x}}_{k|k-1} = \mathbf{f}_{\Delta t_k}(\hat{\mathbf{x}}_{k-1|k-1}, w_k), \qquad \mathbf{P}_{k|k-1} = \mathbf{F}_k \mathbf{P}_{k-1|k-1} \mathbf{F}_k^\top + \mathbf{Q}(\Delta t_k)$$
   $$\boldsymbol{\nu}_{p, k} = \mathbf{y}_{p, k} - \mathbf{h}(\hat{\mathbf{x}}_{k|k-1}), \qquad \boldsymbol{\Lambda}_{p, k} = \mathbf{H}_k \mathbf{P}_{k|k-1} \mathbf{H}_k^\top + \mathbf{R}_{\text{sensor}(k)}$$
   where $\mathbf{F}_k, \mathbf{H}_k$ are analytical Jacobians of the 3-state transition and channel maps (`EKF`/`UKF` in 3D).

2. **Robust Tracking Filter Update (State Protection):**
   Use Huber / Student-t observation scaling weight $\omega_{p,k} \in (0, 1]$ derived from normalized innovation magnitude $d_k^2 = \boldsymbol{\nu}_{p,k}^\top \boldsymbol{\Lambda}_{p,k}^{-1} \boldsymbol{\nu}_{p,k}$ (threshold $c_{\text{Huber}}$ e.g. $1.345$–$2.5$ per channel) to inflate $\mathbf{R}_{\text{eff}, k} = \mathbf{R}_k / \omega_{p,k}$ when updating $\hat{\mathbf{x}}_{k|k}$. Thus a 1-date unmasked cloud/shadow outlier **does not corrupt** latent canopy state $B_{p,k}$.

3. **Cold-Cloud Veto & Directional 1-Date Stress Test (`CST_stress`):**
   Define signed unit stress vector $\mathbf{u}_{\text{stress}}$ over observed channels (`[-w_SAVI, -w_EVI2, -w_NDMI, -w_NDRE, +w_ΔT]`, masked to available bands on date $t_k$).
   - **Cold-Cloud / Aerosol Veto ($V^{\text{cloud}}_{p,k}$):** Flag `cloud_suspect = True` and suppress stress score ($V^{\text{cloud}}_{p,k} \to 0$) if either:
     - `L30` thermal drops sharply cold ($\nu_{\Delta T, k} < -z_{\text{cold}} \sqrt{\Lambda_{\Delta T,k}}$), OR
     - Blue/Red reflectance spikes anomalously above canopy bounds without matching `SWIR/NDMI` moisture-drying consistency.
   - **1-Date Directional Test (`CST`):**
     $$Z^{\text{dir}}_{p, k} = \frac{\max\big(0,\, \mathbf{u}_{\text{stress}}^\top \boldsymbol{\Lambda}_{p,k}^{-1} \boldsymbol{\nu}_{p,k}\big)}{\sqrt{\mathbf{u}_{\text{stress}}^\top \boldsymbol{\Lambda}_{p,k}^{-1} \mathbf{u}_{\text{stress}}}}$$
     Notice that when $\Delta t_k$ is large, $\mathbf{P}_{k|k-1}$ naturally inflates via $\mathbf{Q}(\Delta t_k)$, preventing random baseline drift over long gaps from creating false spikes, while multi-channel coherence (`NDMI` drop + `S30 NDRE` drop + warm `L30 ΔT > 0` or `Stage 1` elevated cumulative `ET0/VPD`) amplifies genuine transient water stress on a single pass!

4. **Sequential Slow-Drift Accumulator (`SPRT / CUSUM` with $\Delta t$ Decay):**
   To catch gradual growth stalls (fixing external study finding `E3`), maintain a $\Delta t$-weighted one-sided sequential accumulator:
   $$C_{p, k} = \max\Big(0,\; e^{-\Delta t_k / \tau_C} C_{p, k-1} + \big(Z^{\text{dir}}_{p, k} - k_{\text{ref}}\big)\, V^{\text{cloud}}_{p, k}\Big)$$
   where $k_{\text{ref}}$ is the pre-registered reference allowance and $\tau_C$ prevents ancient mild noise from lingering across cycles.

---

## 4. Harvest/Reset Impulse, Fallow Gate & Two-Level Spatial Readout

### 4.1 Explicit Harvest / Reset Impulse (Replacing "Regime-Switching")
Rather than an arbitrary discrete regime-switching HMM over stress states, harvest/planting resets compete at each step via an explicit reset hypothesis (`BOCPD`/Bayes factor $p^{\text{reset}}_{p,k}$):
- A date $t_k$ triggers **Harvest/Reset** ($\phi_{p,k} \leftarrow 0$, $B_{p,k} \leftarrow B_{\text{bare}}$, $s_{p,k} \leftarrow 0$, $\alpha_{f,c}$ re-initialized from prior) **only when physical management evidence holds jointly**:
  1. Large negative canopy drop $\Delta \text{SAVI} < -\delta_{\text{harv}}$;
  2. Residue/bare-soil SWIR signature (`NDTI` / `SWIR1 > NIR` or `NBR` drop per `cane_cycle` and Bégué et al., separating straw/soil from dark-wet drought);
  3. Physiological maturity gate $\phi_{p, t_k^-} \ge \phi_{\min, \text{harv}}$ (or strong whole-block coherent harvest swath across $\ge \rho_{\text{harv}}$ of field pixels).
- If a severe sudden drop occurs *before* $\phi_{\min, \text{harv}}$ without harvest residue coherence, it is NOT silenced as harvest — it is flagged `early_loss_suspect` (`Research/11` R5 blind-spot guard).

### 4.2 Fallow / Short Weed-Pulse Suppression
While $B_{p, k|k-1} < B_{\text{est}}$ and integrated post-reset growth energy $\int_{\text{reset}}^{t_k} B\,d\phi < E_{\text{est}}$, isolated brief greenness blips (e.g., winter weeds on fallow, cf. field 191 `2022-11-01` observation in `cycles/spatial_check_191_192.md`) are gated from firing crop-stress alarms (`fallow_pulse_suppressed`).

### 4.3 Two-Level Spatial Coherence & Final `anomaly_score`
- **Level 1 (Self-Trajectory Residual First):** $Z^{\text{dir}}_{p,k}$ and $C_{p,k}$ compare pixel $p$ strictly against its own physics-informed biophysical trajectory — neighbors NEVER define the baseline, so estate-wide or whole-field drought is never washed out (`L_spatial` error avoided).
- **Level 2 (Neighborhood Coherence Readout):** Let $f^{\text{coh}}_{8}(p, t_k) \in [0, 1]$ be the fraction of valid interior 8-neighbors of pixel $p$ inside field $f$ whose unweighted directional statistic $Z^{\text{dir}}_{q,k} > z_{\text{nbr}}$. Define spatial coherence factor $\psi_{\text{spatial}}(p, t_k)$:
  - Isolated 1-pixel spike ($f^{\text{coh}}_8 = 0$): downweighted ($\psi \to \psi_{\min} \ll 1$, noise suppression);
  - Sub-field patch (e.g. salinity/irrigation blockage, $f^{\text{coh}}_8 \ge 2/8$) OR field-wide drop: full preservation ($\psi = 1$).
- **Pixel Anomaly Score & Early Warning Readout:**
  $$\mathrm{anomaly\_score}(p, t_k) = V^{\text{cloud}}_{p,k} \cdot \psi_{\text{spatial}}(p, t_k) \cdot \max\!\big(\lambda_1 Z^{\text{dir}}_{p,k},\; \lambda_2 C_{p,k}\big) \cdot \mathbb{1}_{\text{active\_cane}}(p, t_k)$$
- **Field-Level Output Timeline (Aligned with Spectral & Weather Timelines):**
  For field $f$ on date $t_k$ (requiring minimum valid eroded pixel support `valid_frac >= tau_valid`):
  $$\mathrm{FieldScore}_{f, t_k} = \Big(\mathrm{median}_{p \in \mathcal{P}_f^{\text{valid}}}\, \mathrm{anomaly\_score},\;\; q_{0.85}(\mathrm{anomaly\_score}),\;\; \mathrm{frac}\{\mathrm{anomaly\_score} > \theta_{\text{alert}}\}\Big)$$
  allowing simultaneous visualization of whole-field decline (`median`) and localized patch emergence (`q_85` & `affected_area_frac`).

---

## 5. `D1` Parameter Identifiability Summary Table & Documented Comparators

| Parameter | Role | Status / Identifiability (`D1–D2`) | Action / Fallback |
|---|---|---|---|
| $\kappa$ | Reduced intrinsic growth ($\varepsilon_{\text{RUE}}\cdot\mathrm{fPAR}_{\max}$) | Globally identifiable given anchored $B \in [0,1]$ scale | Shared/pooled at population level; never split into $\varepsilon_{\text{RUE}}$ & $\mathrm{fPAR}_{\max}$ |
| $\alpha_{f,c}$ | Cycle vigor/capacity factor (`Plant` vs `Ratoon`) | Weakly identifiable if unrestricted; risks absorbing stress | Bounded $[0.65, 1.35]$ with tight log-normal prior $\sigma_\alpha$; updated causally only in early unstressed growth |
| $\gamma_{\text{sen}}, \phi_{\text{sen}}, w_{\text{sen}}$ | Late-cycle maturation/senescence | Confounded with harvest (`D5`) | Fixed/tightly bounded literature prior; `D5` ablation with/without reset required |
| $Q_B, \sigma_{s,\infty}, \tau_s$ | Process noise & stress memory | Identifiable via marginal innovation likelihood across $\Delta t$ | Bounded strictly positive; cannot collapse on gaps |
| $k_{\text{VPD}}$ (`Stage 1`) | Atmospheric VPD growth sensitivity | Unidentifiable in `Stage 0` (`absent`); weak local contrast in `Stage 1` | Excluded in `Stage 0`; fixed or profile-likelihood checked (`D2`) in `Stage 1` |
| $a_c, b_c, \beta_c, c_c$ | Channel observation maps | Identifiable given $B$ quantile anchor + sign constraints | Fit on training fields only; `c_T` (`L30 ΔT`) admission-gated (`G5`) |

### Documented Research Comparator Arms (Internal Protocol Only)
Per the evaluation framework (`Research/06`, `Research/11`, Shi et al. 2025 `arXiv:2504.16141`), internal benchmark comparisons on `Stage 0` & `Stage 1` include:
1. **`A2` Empirical Stage-Aligned Baseline** (Zhao et al. 2025 `AGDD/DAE` simple difference);
2. **`PISSM` Core (Candidate 1)** and **`PISSM + BOCPD` (Candidate 2)**;
3. **Lightweight `EnKF` on FAO-56 / Minimal Soil-Water Balance (`Stage 1` Research Comparator Only):** An internal `PBM` data-assimilation benchmark arm comparing `PISSM` against direct sequential assimilation of optical/thermal observations into a reduced FAO-56 water-balance model (to test Shi et al. 2025 trade-offs under missing soil/variety metadata — explicitly excluded from supervisor proposal framing per owner instruction).

---

## 6. CPU Vectorization & Smart Parallel Workers Blueprint (`i7-12700H`, 23 GiB RAM)

1. **Vectorized Per-Field Kernel (No Python Loop Over Pixels × Dates):** For field $f$ with $N_f \approx 150\text{–}300$ interior pixels and $K \le 575$ acquisition dates, represent state as `(N_f, 3)` and covariance as `(N_f, 3, 3)` batched NumPy arrays (`np.einsum` for `3×3` matrix products and closed-form/Cholesky `5×5` max observation inversions). Wall-time per field across 6 years is ~tens of milliseconds.
2. **Process-Level Field Parallelism (`concurrent.futures.ProcessPoolExecutor`):** Because fields $f \in \{1,\dots,32\}$ are mutually independent during filtering (`Level 1`), distribute across `max_workers <= min(8, os.cpu_count() // 2)` after **setting `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`** inside worker initializers to prevent thread oversubscription.
3. **Memory Discipline:** Stream one field's clipped zarr time-slice `(T, H_f, W_f, C)` per task rather than loading dense full-grid copies across workers.
4. **Cohort / Two-Level Spatial Step:** Executed vectorized once all per-field Stage-1 monitoring statistics exist (or two fast vectorized passes when cohort $\Delta T$ median is precomputed at scene level).

---

## 7. Checklist to Align `openspec/changes/pinn-identifiability-first-gates/` With Staged `PISSM` Contract

*(Prepared for owner confirmation before editing `openspec/` files; current `0/40` tasks in `tasks.md` remain unchecked.)*

| OpenSpec File | Current Stale Assumption (2026-12-06 zarr-only freeze) | Required Alignment Update |
|---|---|---|
| `proposal.md` | States "There is no weather, no METRIC product, no 490-field archive and no Sentinel-1" as permanent constraint | Replace with `AGENTS.md` **Staged Data Contract** (`Stage 0` zarr verified; `Stage 1` weather & `Stage 2` S1 explicitly declared extensions; no METRIC-as-input); add `PISSM` + `Early Warning` framing & `α_{f,c}` cycle-vigor parameter |
| `design.md` | Marks `k_VPD` permanently unevaluable and `G(Y, W, t)` weather-empty; excludes `true_forecast_risk` | Split Decision §3–§5 explicitly into `Stage 0` (weather terms neutral, `causal_nowcast_early`) and `Stage 1` (`AGDD`, `f_T`, `s_prior`, optional `IMW CWSI_LST`, `true_forecast_risk` using published forecast weather); record `EnKF` strictly as research comparator |
| `tasks.md` | Tasks `1.4, 2.4, 3.4, 3.5` say weather is absent and forecast has no exogenous input | Update `2.4` (`Stage 0` neutral vs `Stage 1` profile-likelihood sensitivity), `3.4`–`3.5` (`Stage 0` vs `Stage 1` `W_{1:t}` invariance & forecast weather rule), add `Dual-Filter CST/SPRT` 1-date stress check + two-level spatial check into §3 & §4 pre-registration |
| `specs/.../spec.md` | Purpose & requirements say "no meteorological data exists" and forecast has no exogenous input | Align `Purpose`, `Explicit parameter confounding`, `Causal nowcast and forecast separation`, and `Falsifiable feasibility diagnostics` (`D1–D8`) with `Stage 0–Stage 3` rules and `Early Warning` detection-delay / cold-cloud / fallow-pulse negative controls |
| `references/external-capability-delta.md` | Note repeats "there is no meteorological archive in the data" & "forecast has no exogenous input" | Update delta wording to reflect staged provenance-verified `Stage 1` weather / `Stage 2` S1 while keeping `thesis_implementation` unmodified |
