# 31 — Deep Research: Implementing a Real, Professor-Presentable PINN for the Sugarcane Thesis

**Status:** `[design-only]` / unvalidated. No code, no experiments. Claim ceiling L2 until independent evidence.
**Prepared by:** atlas (literature/research), for thesis-lead.
**Date:** 2026-12-09
**Scope:** create this one file only; no repo edits, no installs.

---

## 1. What AgriPINN actually is (from local notes)

Source: `PINN/Research/02_Paper_Notes_AgriPINN.md` (full text read of the PDF at `/home/mahdi/RS/Thesis/new_papers/1-s2.0-S2772375526007641-main.pdf`); citation Shi et al. (2026), *Smart Agricultural Technology* 15, 102539, DOI 10.1016/j.atech.2026.102539.

**Governing equation (paper eq. 1):**
$$\frac{d\mathrm{AGB}}{dt} = \mathrm{RUE}\cdot \mathrm{PAR}\cdot (1-e^{-k\cdot \mathrm{LAI}})\cdot F_W,\quad F_W\in[0,1]$$

**Network:** CNN backbone takes an agro-environmental tensor (climate, soil, management) plus time; outputs jointly AGB, LAI, PAR, RUE, F_W.

**Physics residual (paper eq. 4):** $r = \Delta\mathrm{AGB}_\theta - \mathrm{RUE}\cdot \mathrm{PAR}\cdot(1-e^{-k\cdot\mathrm{LAI}})\cdot F_W$, where $\Delta\mathrm{AGB}_\theta$ is the autodiff time derivative of predicted AGB.

**Loss (paper eq. 5):** $L = L_{\text{data}} + \lambda L_{\text{phys}}$, $L_{\text{data}}$ squared error on AGB only. $\lambda$ selected on validation RMSE; $\lambda=0.20$ chosen from a sweep (RMSE 2.817 at $\lambda=0$ to 2.037 at $\lambda=0.20$ to 2.617 at $\lambda=1$).

**Self-supervised vs supervised:** AGB is the only supervised target; LAI, PAR, RUE, F_W are unsupervised latents. Pretraining on SIMPLACE simulations (24,375 samples, 397 German NUTS-3 regions, 1951–2015) then fine-tune on field data. Measured LAI/PAR/RUE/F_W withheld for post-hoc check only.

**Drivers required:** climate (temperature, radiation, precipitation), soil, management, time. AGB target for $\lambda$ tuning and for the data term.

**Identifiability assumption (author-stated caveat):** compensating combinations of LAI, PAR, RUE, F_W can yield the same biomass increment; PAR is derivable from the solar-radiation input, so its 5–6 % error is not evidence of an unsupervised latent. The authors acknowledge the latents are not uniquely identified.

**Why it is not directly transferable here:** requires a labelled biomass target, a calibrated process model for the crop, a large simulation corpus, and a labelled validation set for $\lambda$. None exists for sugarcane in this project (no biomass labels, no planting/irrigation records, no simulation archive). Task is also supervised regression of a smooth integrated quantity, not departure-from-trajectory detection.

---

## 2. Candidate defensible "real PINN" for this thesis

Binding definition (PINN AGENTS): process-constrained/residual (GDD/FAO-56/light-use style), not PDE-solving. METRIC products must never be input+validation. No field labels. Validation ceiling L2.

**Recommended formulation: residual growth PINN anchored on the M0 core (`pissm_growth_core.py`) and Research/14/25.**

States (per pixel $p$, continuous time $t$):
- $B_{p,t}\in[0,1]$ relative canopy cover/vigor (latent, observed only through reflectance).
- $\phi_{p,t}\ge0$ cumulative thermal age (AGDD since cycle start).
- $s_{p,t}\in[0,1]$ latent stress/growth-attenuation factor.

**Observed quantities (Stage-0 HLS only):** $y_{p,t}$ = SAVI, EVI2, NDMI (and NDRE on S30), from reflectance. No METRIC input.

**Process equations (numbered, from Research/14 §2 and M0 core):**

(1) Phenology clock: $\phi_{p,d+1} = \phi_{p,d} + \Delta\phi_d$, $\Delta\phi_d = \mathrm{clip}(T_{\text{mean},d}-T_{\text{base}},0,T_{\text{cap}}-T_{\text{base}})$ with $T_{\text{base}}=9^\circ\mathrm{C}$, $T_{\text{opt}}=32^\circ\mathrm{C}$, $T_{\text{ceil}}=45^\circ\mathrm{C}$ (Keating 1999; M0 `gdd`).

(2) Growth: $\frac{dB}{dt} = \kappa\,\alpha_{f,c}\,f_T(T_t)\,f_W(\mathrm{VPD}_t)\,(1-s_{p,t})\,B_{p,t}(1-B_{p,t}) - \gamma_{\text{sen}}\,\sigma\!\left(\frac{\phi-\phi_{\text{sen}}}{w_{\text{sen}}}\right)B_{p,t}$.

(3) Stress OU: $s_{p,t_k^-}=e^{-\Delta t/\tau_s}s_{p,t_{k-1}}+(1-e^{-\Delta t/\tau_s})s^{\text{prior}}_{p,t_k}+\eta_{s,k}$, with $\mathrm{Var}(\eta_{s,k})=\sigma_{s,\infty}^2(1-e^{-2\Delta t/\tau_s})$. Stage 0: $s^{\text{prior}}\equiv 0$.

(4) Observation map (SAVI example): $h_{\text{SAVI}}(B)=a_{\text{SAVI}}+b_{\text{SAVI}}\,B^{\beta_{\text{SAVI}}}$, $\beta\in[0.5,1.5]$.

(5) Physics residual (the "PINN" term): $r_{p,t} = \widehat{\frac{dB}{dt}}_\theta - \left[\kappa\,\alpha\,f_T f_W(1-s)B(1-B)-\gamma_{\text{sen}}\sigma B\right]$, where $\widehat{dB/dt}_\theta$ is the autodiff derivative of the network's predicted $B$ trajectory.

(6) Loss: $L = L_{\text{obs}} + \lambda L_{\text{phys}} + \mu L_{\text{prior}}$, with
- $L_{\text{obs}} = \sum_{p,t} (y_{p,t}-h(\hat B_{p,t}))^2/\sigma_y^2$ (self-supervised: no labels, only reflectance reconstruction),
- $L_{\text{phys}} = \sum_{p,t} r_{p,t}^2$,
- $L_{\text{prior}}$ anchors $\kappa,\alpha,\gamma,\tau_s$ to literature priors (Keating 1999 RUE 1.80 plant/1.65 ratoon; Christina 2025 no crop-class RUE effect).

**Observed vs latent:** $B,\phi,s$ latent; $y$ (SAVI/EVI2/NDMI/NDRE) observed. $\phi$ is deterministic given weather (Stage 1) or unit step (Stage 0).

**Priors vs learned:** $\kappa$ pooled (shared, not per-field); $\alpha_{f,c}\in[0.65,1.35]$ with tight log-normal prior; $\gamma_{\text{sen}},\phi_{\text{sen}},w_{\text{sen}}$ fixed/tightly bounded; $Q_B,\sigma_{s,\infty},\tau_s$ learned positive; observation-map coefficients $a,b,\beta,c$ learned on training fields only; the network $\theta$ (small MLP/GRU over per-pixel time series) learns $B,s$ trajectories. Stage-1 weather terms ($f_T,f_W$) learned or fixed per D2 profile-likelihood check.

**Data each term needs:** $L_{\text{obs}}$ needs HLS per-pixel reflectance (Stage-0 zarr). $L_{\text{phys}}$ needs $\phi$, hence AGDD, hence Stage-1 weather (or unit-step proxy in Stage 0). $s^{\text{prior}}$ needs Stage-1 weather for FAO-56 $K_s$ (optional). Thermal channel needs Stage-1 weather for IMW LST (admission-gated G5).

**Circularity guards:** no METRIC inputs; thermal used only as observation, never as input+validation; $\lambda$ tuned on a held-out reconstruction/forecast criterion, not on a labelled target (unlike AgriPINN).

---

## 3. Professor-presentable requirements

**Ablations (minimum):**
1. Data-only NN (same architecture, $\lambda=0$) vs physics-only M0 vs PINN ($\lambda>0$).
2. Backbone sweep (1D-CNN, GRU, small Transformer) with identical residual — AgriPINN template.
3. $\lambda$ sensitivity curve (0, 0.05, 0.1, 0.2, 0.5, 1.0) with RMSE and residual magnitude.
4. With/without Stage-1 weather (Stage 0 neutral vs Stage 1 AGDD).
5. With/without harvest/reset impulse (D5 ablation).
6. With/without spatial coherence readout (Level 1 only vs Level 1+2).

**Baselines:** A2 (Zhao et al. 2025 AGDD/DAE empirical reference curve); DOY z-score; ESI anomaly; random-init encoder of same architecture.

**Splits (L1/L2 aligned):** leave-one-field-out, leave-one-year-out, leave-one-sensor-out (hold both L30+S30 together on dual dates). L3 would require new years/farms not in 2020–2025 archive (not available → L2 ceiling). L4 needs independent agronomic evidence (absent).

**Metrics:** reconstruction RMSE/MAE on held-out acquisitions; AUC-PR for synthetic perturbation detection at 1×MAD; detection rate at 5 % cycle-level FAR; median detection delay (days); calibration (reliability diagram); parameter plausibility (RUE/Tbase/k inside literature ranges); residual share $\|r\|/\|\text{total}\|$ per crop. Report mean ± std over $\ge 3$ seeds, n, date range, seeds, device, git SHA, data_source, split hashes.

**Figures:** (a) observed vs predicted reflectance time series per pixel; (b) latent $B,s$ trajectories; (c) physics residual over time; (d) innovation z-scores; (e) spatial anomaly map with coherence. Separate observation/hidden/prediction panels.

**Exact calculation rule:** every number in the thesis must cite file:line or artifact path; no placeholder/NaN; no "should work".

---

## 4. CPU-only feasibility (i7-12700H, no GPU, 23 GiB RAM, geo env)

**Model size:** small. Recommended: 2-layer GRU or 1D-CNN, hidden dim 64–128, per-pixel input dim $\le 8$ (SAVI, EVI2, NDMI, NDRE, $\Delta T$, weather). Parameter count $\sim 0.1$–$0.5$ M, comparable to AgriPINN's 0.5 M LSTM backbone. No convolution over spatial grids in v1; field-level aggregation is post-hoc.

**Training cost (reasoning, not measured):** per-pixel time series length $\le 575$ dates, 32 fields, $\sim 150$–$300$ interior pixels per field $\Rightarrow \sim 5{,}000$–$10{,}000$ sequences. Autodiff through a 3-state ODE residual adds ~2–3× forward cost. With batch size 256–512 and 100–300 epochs, expect tens of minutes to a few hours per seed on CPU (estimate, not benchmarked). Memory: batched $(N,3)$ states and $(N,3,3)$ covariances are small; stream one field at a time per worker (Research/14 §6). Use ProcessPoolExecutor with $\le 6$–$8$ workers, BLAS threads pinned to 1.

**Feasibility verdict:** feasible on this machine for v1 prototype, provided jobs are handed to the owner as exact commands after smoke tests (per AGENTS §7). No GPU required.

---

## 5. Verified reference list

- [read local] `PINN/Research/02_Paper_Notes_AgriPINN.md` (Shi et al. 2026, DOI 10.1016/j.atech.2026.102539).
- [read local] `PINN/Research/14_PISSM_Mathematical_Formulation.md` (PISSM design freeze, 2026-12-06).
- [read local] `PINN/Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md` (owner spec, 2026-12-08).
- [read local] `PINN/scratch/pissm_growth_core.py` (M0 core, Keating constants).
- [read local] `PINN/Research/24_APSIM_Deep_Dive.md` (APSIM licensing/availability).
- [read local] `PINN/Research/27/28/29_LitReview_*.md` (hybrid/process literature).
- [web] Keating et al. (1999), *Field Crops Res.* 61:253–271 (APSIM-Sugarcane; in repo `Papers/text/b-a-keating-1999-…`).
- [web] Christina et al. (2025), *Agric. For. Meteorol.* 375:110854, DOI 10.1016/j.agrformet.2025.110854 (RUE stability).
- [web] Zhao et al. (2025), *Int. J. Appl. Earth Obs. Geoinf.* 139, 104526, DOI 10.1016/j.jag.2025.104526 (AGDD alignment).
- [web] Fang & Gentine (2024), *J. Adv. Model. Earth Syst.* 16, e2024MS004308, DOI 10.1029/2024MS004308 (learned Ks).
- [web] Duan et al. (2024), *ISPRS J. Photogramm. Remote Sens.* 213, 33–52, DOI 10.1016/j.isprsjprs.2024.05.021 (thermal-time EVI2 reference).

**Unverified items:**
- The exact $\lambda$-tuning procedure in a label-free setting (AgriPINN tunes on labelled validation RMSE; no direct equivalent here) — flagged as open design question, not resolved.
- Whether the M0 core's $f_W(\mathrm{VPD})$ and $f_T(T)$ functional forms are calibrated or placeholders (they are placeholders per M0 header) — must not be presented as calibrated.
- No independent field validation exists; L4 claims impossible.

---

## 6. Professor-attack risks (top 3)

1. **Circularity / self-confirmation:** the physics residual and the observation model both derive from the same reflectance and weather; without an independent check, "physics helps" is unproven. Mitigation: held-out thermal (METRIC-free) cross-modal check, synthetic injection with a *different* generator than M0, parameter plausibility bounds.
2. **Identifiability:** $B,s,\kappa,\alpha$ are jointly underdetermined from reflectance alone (AgriPINN's own caveat). Mitigation: pooled $\kappa$, bounded $\alpha$, tight priors, identifiability test on synthetic data with known parameters.
3. **No labels → no L3/L4:** validation ceiling is L2 (synthetic/leave-out). Any claim of real stress detection would overstate. Mitigation: state the L2 ceiling explicitly in every result table; do not rename "anomaly" as "stress".
