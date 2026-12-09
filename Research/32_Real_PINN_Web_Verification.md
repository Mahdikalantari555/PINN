# 32 — Real PINN Web Verification (sourced, dated)

**Goal:** Web-based deep research with sourced, dated claims for a real, professor-presentable PINN for Mahdi's sugarcane thesis.
**Prepared by:** Research Desk (openbot agent-3db5d7c1), for thesis-lead (agent-592c4e4c).
**Access date for every web claim below:** 2026-12-09.
**Scope:** Create ONLY this file. No repo edits, no installs, no experiments, no system Python. Facts and inference are kept strictly separated.
**Binding context:** PINN here = process-constrained/residual (GDD/FAO-56/light-use style), NOT a PDE-solving PINN. No biomass/yield labels exist. No METRIC product may be both input and validation. Validation ceiling L2. Full constraints in `PINN/AGENTS.md` and `/home/mahdi/RS/Thesis/AGENTS.md`.

---

## (a) FACTS

Every claim carries its source URL and the access date 2026-12-09. Equation-level detail for AgriPINN is traced to the full-text PDF notes (`PINN/Research/02_Paper_Notes_AgriPINN.md`, full text read 2026-12-05); the arxiv page below confirms the paper's identity/abstract but its MathJax equations were not rendered in the text snapshot.

### A1. AgriPINN (Shi et al., 2026) — verified via primary web page + local full-text notes

**Identity (primary web page, arxiv):**
- Title: *AgriPINN: A Process-Informed Neural Network for Interpretable and Scalable Crop Biomass Prediction Under Water Stress*
- Authors: Yue Shi, Liangxiu Han, Xin Zhang, Tam Sobeih, Thomas Gaiser, Nguyen Huu Thuy, Dominik Behrend, Amit Kumar Srivastava, Krishnagopal Halder, Frank Ewert
- arXiv:2601.16045 [cs.AI], submitted 22 January 2026; arXiv DOI https://doi.org/10.48550/arXiv.2601.16045
- Published form: *Smart Agricultural Technology* 15, 102539; DOI 10.1016/j.atech.2026.102539 (received 2026-04-06, accepted 2026-09-02). Publisher page (ScienceDirect) was blocked by a Cloudflare CAPTCHA on 2026-12-09 and could not be opened; arxiv preprint is the primary web source used.
- URL: https://arxiv.org/abs/2601.16045 (accessed 2026-12-09)

**Governing / physics-residual equations (from full-text PDF notes, read 2026-12-05):**
- Paper eq. 1 (reduced LINTUL5 light-use-efficiency growth law): `dAGB/dt = RUE · PAR · (1 − e^(−k·LAI)) · F_W`, with `F_W ∈ [0, 1]`.
- Paper eq. 4 (process residual): `r = ΔAGB_θ − RUE · PAR · (1 − e^(−k·LAI)) · F_W`, where `ΔAGB_θ` is the automatic-differentiation time derivative of the network's predicted AGB.
- Paper eq. 5 (objective): `L = L_data + λ · L_phys`, with `L_data` a squared-error term on AGB only.

**Network inputs / outputs:**
- CNN backbone receives an agro-environmental tensor (climate, soil, management) plus time; outputs AGB, LAI, PAR, RUE and `F_W` jointly.

**Drivers (weather/soil/remote sensing):** climate (temperature, radiation, precipitation), soil, management, and time. No satellite NDVI time series in this paper; no HLS/Sentinel per-pixel input.

**Supervision level:** NOT self-supervised. AGB is the only supervised (labelled) target; LAI, PAR, RUE and `F_W` are unsupervised latents recovered through the constraint. Measured LAI/PAR/RUE/F_W were withheld from training and used only as a post-hoc physiological check.

**Pretraining / data:** Pretrained on SIMPLACE simulations, winter wheat and maize, 397 German NUTS-3 regions, 1951–2015, 24,375 samples, stratified five-fold cross-validation. Fine-tuned on one field experiment at Selhausen (TERENO): winter wheat 2016 and maize 2017–2018, three water treatments (sheltered, rainfed, irrigated). Spatial check: winter wheat 2016 across Germany, ERA5 downscaled to 250 m with MODIS NDVI, county yields → AGB via fixed harvest index 0.55.

**Training / weights (from notes):** PyTorch 2.1 on RTX 2080 Ti; Adam, lr 10⁻³ cosine annealing, batch 128, dropout 0.3, ≤1,000 steps, seed 42; λ selected on validation RMSE (λ=0 → RMSE 2.817; λ=0.20 → 2.037; λ=1.00 → 2.617). λ=0.20 selected.

**Reported validation design:** supervised regression benchmarks vs Random Forest, XGBoost, CNN–Transformer, SLTF, ConvLSTM–ViT; winter-wheat RMSE by water treatment; backbone sweep (same residual into 1D-CNN, LSTM, ResNet-18, TFT); λ sensitivity (0–1.0); simulation-pretraining ablation; multiplicative-noise sensitivity on pretraining labels; latent RMSPE vs withheld field measurements (LAI 4.2–7.1 %, PAR 5.2–6.2 %, RUE 6.0–7.1 %, F_W 4.2–5.1 %); spatial check R² 0.837 / RMSE 0.781 t ha⁻¹ vs LINTUL5 0.802 / 0.998.

**Relevance gap (stated by authors + notes):** one field site, two crops, three seasons; Germany-only spatial evaluation; fixed harvest index; structural bias in reduced LINTUL5; latents not uniquely identified; transfer to other crops/climate/irrigation not established. Requires a labelled biomass target, a calibrated process model for the crop, a large simulation corpus and a labelled validation set for λ — none exist for sugarcane in this project.

### A2. Canonical PINN definition (Raissi et al., 2019) — verified via primary web page

**Identity (primary web page, arxiv):**
- Title: *Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations*
- Authors: Maziar Raissi, Paris Perdikaris, George Em Karniadakis
- arXiv:1711.10561 [cs.AI], submitted 28 November 2017; arXiv DOI https://doi.org/10.48550/arXiv.1711.10561
- URL: https://arxiv.org/html/1711.10561 (accessed 2026-12-09)

**What mathematically counts as a PINN (verbatim/paraphrased from the source):**
- PINNs are neural networks "trained to solve supervised learning tasks while respecting any given law of physics described by general nonlinear partial differential equations."
- General form: `u_t + N[u; λ] = 0`, `x ∈ Ω, t ∈ [0, T]`, where `u(t, x)` is the latent solution and `N` is a nonlinear differential operator parametrised by λ.
- Define the physics residual `f(t, x) := u_t + N[u]` (the left-hand side of the governing equation). Approximate `u` by a deep neural network; the resulting `f(t, x)` is the physics-informed neural network. Gradients `u_t, u_x, u_xx` obtained by automatic differentiation (chain rule).
- Loss (eq. 4 of the source): `MSE = MSE_u + MSE_f`, where `MSE_u` is the data/initial-boundary misfit on `{t_u, x_u, u}` and `MSE_f = (1/N_f) Σ |f(t_f, x_f)|²` enforces the governing equation at a finite set of **collocation points** `{t_f, x_f}`.
- Two problem classes: data-driven solution (predictive inference/filtering/smoothing of hidden state u given known λ) and data-driven discovery (system identification — learning λ that best describes observed data).
- Continuous-time and discrete-time algorithm classes; no spatio-temporal domain discretisation; L-BFGS full-batch (or mini-batch SGD for larger data); success requires a well-posed PDE, unique solution, expressive network, sufficient collocation points.

**Implication for this thesis:** an ODE-residual crop-growth network matches the PINN *pattern* (residual of a governing ODE in the loss, autodiff derivative, collocation at observation times) but is not a PDE-solving PINN. It is most honestly described as a **process-informed / physics-guided residual network** (the repo's binding definition). Calling it a "PINN" is defensible only if qualified as ODE-residual/process-constrained, not PDE-based.

### A3. Other primary crop-growth PINN / physics-informed NN papers relevant to NDVI/biomass time series — verified

| # | Paper | Authors | Year | Venue / primary page | Equations & data (verified) | Verification status |
|---|-------|---------|------|----------------------|----------------------------|---------------------|
| 1 | *Exploring Physics-Informed Neural Networks for Crop Yield Loss Forecasting* | Miro Miranda, Marcela Charfuelan, Andreas Dengel | 2024 (submitted 31 Dec 2024) | arXiv:2501.00502 [cs.LG]; NeurIPS 2024 Tackling Climate Change w/ ML workshop | Estimates pixel-level water use and crop sensitivity to water scarcity; yield-loss equation `Yl = 1 − Ya/Yx = Ky(1 − ETa/ETx)`; enhanced loss with indicator penalties; inputs: Sentinel-2 imagery, climate data, simulated water use, pixel-level yield; SwissYield, Switzerland 2017–2021, 10 m, 54,098 samples; R² up to 0.77 vs RNN/Transformer | **VERIFIED** — primary arxiv page opened, https://arxiv.org/abs/2501.00502 (accessed 2026-12-09) |
| 2 | *Physics-Informed Earth Observation for High-Resolution Crop Evapotranspiration Mapping and Sustainable Agricultural Water Management* (AquaVolt-AI) | Umer Tanveer, Kiran Falak Sher, Ahmed Khan, Abdu Salam, Jamal Ahmed, Farhan Amin, Gyu Sang Choi, Isabel de la Torre, Lázaro Javier Hernández Rodríguez, Pablo Herrero García | 2026 | *Land* 15(10):1822, DOI 10.3390/land15101822, published 28 Sep 2026; MDPI page opened | FAO-56 dual Kc `ETc = (Ks·Kcb + Ke)·ET0`; bounded residual MLP `δKc = 0.15·tanh(...)`; inputs Sentinel-2 (NDVI/SAVI), ECOSTRESS LST, meteorological (T, Rn, RH, u2); UC Davis Russell Ranch, 36 days (28 Jun–3 Aug 2026), 256 sectors at 10 m; CIMIS ground validation; RMSE 0.3000 mm/day, MAE 0.2688 mm/day | **VERIFIED** — primary MDPI page opened, https://www.mdpi.com/2073-445X/15/10/1822 (accessed 2026-12-09) |
| 3 | *Deep Learning Meets Process-Based Models: A Hybrid Approach to Agricultural Challenges* | Yue Shi, Liangxiu Han, Xin Zhang, Tam Sobeih, Thomas Gaiser, Nguyen Huu Thuy, Dominik Behrend, Amit Kumar Srivastava, Krishnagopal Halder, Frank Ewert | 2025 (submitted 22 Apr 2025) | arXiv:2504.16141 [cs.LG] | Systematic review of PBMs, DL, hybrid PBM-DL; classifies DL-informed PBMs vs PBM-informed DL; case study on crop dry biomass using SIMPLACE (radiation, LAI, PAR) + LSTM; three German sites, 68 years daily weather, 1951–1999 calibration / 1999–2019 evaluation; dry biomass target | **VERIFIED** — primary arxiv page opened, https://arxiv.org/abs/2504.16141 (accessed 2026-12-09) |
| 4 | *AgriPINN* (see A1) | Shi et al. | 2026 | *Smart Agricultural Technology* 15:102539; arXiv:2601.16045 | LINTUL5 ODE residual in loss; supervised AGB + unsupervised latents; SIMPLACE + Selhausen | **VERIFIED** (identity via arxiv; equations via local full-PDF notes) |

**Unverified crop-growth PINN claims:** No additional crop-growth PINN / physics-informed NN papers for NDVI/biomass time series were found beyond items 1–4 above on arxiv/MDPI primary pages (searches: `"physics informed neural network" crop`, `"physics informed neural network" biomass NDVI`, `AgriPINN`). Any other paper named only in local notes but not opened at a primary page is treated as **unverified** and is not cited as fact here.

### A4. Items that could not be verified (not cited as fact)

1. AgriPINN publisher/ScienceDirect page (DOI 10.1016/j.atech.2026.102539): blocked by Cloudflare CAPTCHA on 2026-12-09; only the arxiv preprint (2601.16045) was accessible.
2. AgriPINN exact equation rendering (eq. 1, 4, 5 MathJax): not rendered in the arxiv HTML text snapshot; equation text taken from local full-PDF notes read 2026-12-05.
3. The exact λ-tuning procedure in a **label-free** setting: AgriPINN tunes λ on labelled validation RMSE; no label-free equivalent is described in the source.
4. Whether the M0 core's `f_W(VPD)` and `f_T(T)` functional forms are calibrated or placeholders (M0 header marks them placeholders) — must not be presented as calibrated.
5. Independent field validation (L4) for sugarcane: absent; no biomass/yield labels, no planting/irrigation records, no simulation archive exist in this project.
6. Any crop-growth PINN paper beyond items 1–4 found only in local notes but not opened at a primary page: unverified.

---

## (b) INFERENCE (clearly separated from facts; all labels below are INFERENCE)

### B1. Applicability analysis — recommended formulation

**Recommended formulation:** the residual growth PINN / process-constrained state-space model already specified in `PINN/Research/14_PISSM_Mathematical_Formulation.md` and `PINN/Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md` (M0 core `pissm_growth_core.py`), NOT AgriPINN. Rationale (INFERENCE): AgriPINN requires a labelled biomass target, a calibrated process model, a large simulation corpus and a labelled λ-validation set — none exist for this project. The residual growth formulation is self-supervised on reflectance reconstruction only, which matches the no-label constraint.

**States (per pixel p, time t):** `B` (relative canopy cover/vigor, latent), `φ` (cumulative thermal age / AGDD), `s` (latent stress/growth-attenuation factor). **Observed:** HLS per-pixel reflectance → SAVI/EVI2/NDMI (+ NDRE on S30). Stage-1 weather drives `φ` and `f_T`, `f_W`; Stage 0 uses a unit-step proxy.

**Loss equation (INFERENCE):**

```
L = L_obs + λ·L_phys + μ·L_prior

L_obs   = Σ_{p,t} ( y_{p,t} − h( B̂_{p,t} ) )² / σ_y²        # self-supervised reflectance reconstruction; no labels
L_phys  = Σ_{p,t} r_{p,t}²,   r = dB̂/dt|_θ − [ κ·α·f_T·f_W·(1−s)·B(1−B) − γ_sen·σ(φ) · B ]   # ODE residual (autodiff)
L_prior = anchors κ, α, γ_sen, τ_s to literature priors (Keating 1999 RUE; Christina 2025 RUE stability)
```

**Why this fits HLS 30 m per-pixel NDVI + Stage-1 weather + latent biomass/F_W + CPU-only + no labels + L1/L2 ceiling:**
- Self-supervised `L_obs` needs only reflectance (Stage-0 zarr) — no labels.
- `L_phys` is an ODE residual at observation times (collocation = HLS acquisition dates), matching the Raissi PINN pattern without PDE discretisation; CPU-friendly (small MLP/GRU, ~0.1–0.5 M params, ≤575 dates × 32 fields × ~150–300 px ≈ 5k–10k sequences).
- `F_W`-like stress factor `s` is latent, inferred, not labelled — consistent with AgriPINN's latent-recovery idea but without its labelled AGB requirement.
- Pooled `κ` + bounded `α` + tight priors address identifiability (see risks).
- Ceiling: L1 (temporal patterns) → L2 (synthetic injection / leave-field-out / leave-year-out); L3 needs new years/farms (not in 2020–2025 archive), L4 needs independent agronomic evidence (absent).

**Best verified formulation to borrow elements from:** AgriPINN's residual form (`r = dB/dt|_θ − process law`, `L = L_data + λ·L_phys`, λ-sweep ablation, backbone sweep with identical residual) and Tanveer's bounded residual (`δKc` bounded via tanh) — both verified above. AgriPINN's supervision/pretraining does NOT transfer (labelled target + SIMPLACE corpus absent).

### B2. Top 3 professor-attack risks (INFERENCE)

1. **Circularity / self-confirmation.** The physics residual and the observation model both derive from the same reflectance and weather; without an independent check, "physics helps" is unproven. *Mitigation:* held-out cross-modal check, synthetic injection with a generator different from M0, parameter-plausibility bounds (RUE/Tbase/k inside literature ranges).
2. **Identifiability.** `B`, `s`, `κ`, `α` are jointly underdetermined from reflectance alone (AgriPINN's own stated caveat: compensating combinations of latents yield the same biomass increment). *Mitigation:* pooled `κ`, bounded `α ∈ [0.65,1.35]` with tight log-normal prior, tight bounds on `γ_sen`, `φ_sen`, `w_sen`, identifiability test on synthetic data with known parameters.
3. **No labels → L2 ceiling; do not rename "anomaly" as "stress".** Validation cannot exceed L2 (synthetic/leave-out); any claim of real stress detection overstates. *Mitigation:* state the L2 ceiling explicitly in every result table; keep "anomaly ≠ stress"; L4 requires independent field evidence (absent).

---

## (c) Reference list with verification status per source

All accessed 2026-12-09.

1. Shi, Y., Han, L., Zhang, X., Sobeih, T., Gaiser, T., Thuy, N. H., Behrend, D., Srivastava, A. K., Halder, K., Ewert, F. (2026). *AgriPINN: A Process-Informed Neural Network for Interpretable and Scalable Crop Biomass Prediction Under Water Stress.* arXiv:2601.16045 [cs.AI]. https://arxiv.org/abs/2601.16045 — **VERIFIED** (primary arxiv page opened; identity + abstract confirmed). Published: *Smart Agricultural Technology* 15, 102539, DOI 10.1016/j.atech.2026.102539 (publisher page blocked by Cloudflare CAPTCHA, not re-opened). Equation-level detail traced to local full-PDF notes (`PINN/Research/02_Paper_Notes_AgriPINN.md`, read 2026-12-05).

2. Raissi, M., Perdikaris, P., Karniadakis, G. E. (2017/2019). *Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations.* arXiv:1711.10561 [cs.AI]. https://arxiv.org/html/1711.10561 — **VERIFIED** (primary arxiv HTML opened; definition, residual `f := u_t + N[u]`, loss `MSE = MSE_u + MSE_f` at collocation points, autodiff gradients confirmed).

3. Miranda, M., Charfuelan, M., Dengel, A. (2024). *Exploring Physics-Informed Neural Networks for Crop Yield Loss Forecasting.* arXiv:2501.00502 [cs.LG]; NeurIPS 2024 TCC-ML workshop. https://arxiv.org/abs/2501.00502 — **VERIFIED** (primary arxiv page opened; yield-loss equation, Sentinel-2 + climate + simulated water use + pixel yield, SwissYield 54,098 samples, R² up to 0.77 confirmed).

4. Tanveer, U., et al. (2026). *Physics-Informed Earth Observation for High-Resolution Crop Evapotranspiration Mapping and Sustainable Agricultural Water Management* (AquaVolt-AI). *Land* 15(10):1822, DOI 10.3390/land15101822. https://www.mdpi.com/2073-445X/15/10/1822 — **VERIFIED** (primary MDPI page opened; FAO-56 dual Kc, bounded residual MLP, Sentinel-2/ECOSTRESS/meteorological inputs, 36-day UC Davis evaluation, RMSE 0.3000 mm/day confirmed).

5. Shi, Y., et al. (2025). *Deep Learning Meets Process-Based Models: A Hybrid Approach to Agricultural Challenges.* arXiv:2504.16141 [cs.LG]. https://arxiv.org/abs/2504.16141 — **VERIFIED** (primary arxiv page opened; hybrid PBM-DL taxonomy, dry-biomass case study, SIMPLACE + LSTM, three German sites, 68-year weather confirmed).

6. Keating, B. A., et al. (1999). *Modelling Sugarcane Production Systems.* (APSIM-Sugarcane; local repo `Papers/text/b-a-keating-1999-…`). — Local text artifact; **not re-verified on the web in this task** (cited as design context only, per PINN AGENTS.md).

7. Christina, et al. (2025). *Agric. For. Meteorol.* 375:110854, DOI 10.1016/j.agrformet.2025.110854 (RUE stability). — Cited in local notes as prior; **not re-verified on the web in this task**.

8. Zhao, et al. (2025). *Int. J. Appl. Earth Obs. Geoinf.* 139, 104526, DOI 10.1016/j.jag.2025.104526 (AGDD alignment). — Cited in local notes as prior; **not re-verified on the web in this task**.
