# real_pinn_implementation_spec.md — physics-residual model (spec only, no training code)

Status: [design-only] / unvalidated. L2 ceiling. No field labels, no METRIC input, no true LOYO (0 rows), no stress naming.

Reconciliation notes vs pinn-audit review (2026-12-09):
- Eq (2) now aligned to M0 APAR/LUE form (scratch/pissm_growth_core.py:biomass_increment/biomass_step); the earlier logistic form is dropped.
- f_W (Ta/Tp clip) and f_VPD (VPD limitation) are separated; M0 keeps them as water_limitation vs vpd_status_limitation.
- s_prior Stage-0 semantics corrected to NaN/absent (MEMORY.md; scratch/local_tools/stage1_tensor.py:135), not 0.
- Per-pixel vs field-median explicitly resolved; spec does NOT claim current CSV runs per-pixel.
- Gradient-nonzero test upgraded to an implementable test design with exact assertion; lambda>0 replacing `loss = rec` (train_residual.py:135) is the required code change. Standalone test snippet included in §3 (spec only, not executed).
- One-line Christina 2025 caveat added on the plant/ratoon RUE prior split.

## 1. Exact equations
States per pixel p, time t (daily):
- B_{p,t} in [0,1] latent relative canopy cover/vigor, observed only through reflectance h(B).
- phi_{p,t} >= 0 cumulative thermal age (AGDD since cycle start) [°C-days], deterministic from weather.
- s_{p,t} in [0,1] latent stress/growth-attenuation factor, dimensionless (OU process eq. 3).

Process equations (aligned to M0 APAR/LUE form; source scratch/pissm_growth_core.py plus Research/25 §8):

(1) Phenology clock: phi_{p,d+1} = phi_{p,d} + clip(Tmean_d - Tbase, 0, Tcap - Tbase), with Tbase = 9 °C, Tcap = 45 °C [M0 gdd(), KEATING_BASE_TEMP_C=9, cap 36 °C above base]; units °C-days/day.

(2) Biomass increment (M0 biomass_increment form):
    dB_{p,t}/dt = RUE_{f,c} · APAR_{p,t} · f_T(T_t) · f_W(Ta/Tp) · f_VPD(VPD_t) · s_vig_{p,t}  [g DM m^-2 d^-1]
    where:
      - RUE_{f,c} in {1.80 (plant), 1.65 (ratoon)} g DM MJ^-1 APAR, FIXED literature prior (not estimated); one-line caveat: Christina 2025 finds no crop-class RUE effect, so the plant/ratoon split may not be defensible — treat as pending owner decision.
      - APAR_{p,t} = PAR_{p,t} · (1 - exp(-k · LAI_{p,t})) [M0 apar/beer_lambert_fapar], MJ m^-2 d^-1; k = 0.38 fixed extinction coeff [M0 FIPAR_EXTINCTION_K, must be > 0]; PAR = 0.48 · Rs [M0 par_from_rs, PAR_FRACTION=0.48].
      - f_T(T) piecewise-linear in [0,1]: 0 at/below 9 °C, 1 at 32 °C, 0 at/above 45 °C [M0 temperature_response]; dimensionless.
      - f_W(Ta/Tp) = clip(Ta/Tp, 0, 1) [M0 water_limitation]; dimensionless; Ta/Tp NOT measured on this estate → f_W unavailable in Stage 0 (see §4 s_prior semantics).
      - f_VPD(VPD) = clip(1 - VPD/4.0, 0, 1) [M0 vpd_status_limitation; vpd_crit_kpa=4.0 placeholder]; dimensionless.
      - s_vig in [0,1] vigour/senescence factor [M0 biomass_increment s parameter; partial_pool alpha shrinkage].

(3) Stress OU (states B, phi, s attenuation — distinct from s_vig vigour in eq. 2):
    s_{p,t_k^-} = exp(-dt/tau_s) · s_{p,t_{k-1}} + (1 - exp(-dt/tau_s)) · s_prior_{p,t_k} + eta_{s,k},
    Var(eta_{s,k}) = sigma_sinf^2 · (1 - exp(-2 dt / tau_s)).
    Units: tau_s [days]; sigma_sinf dimensionless [0,1]; s_prior = NaN (absent) in Stage 0 → s evolves as pure OU decay toward 0; Stage 1 optional FAO-56 K_s prior if water balance fitted.

(4) Observation map per index:
    h_SAVI(B) = a_SAVI + b_SAVI · B^beta_SAVI, beta_SAVI in [0.5, 1.5]; analogous for EVI2, NDMI (NDRE on S30).
    Coefficients a, b dimensionless (reflectance units); learned on training fields only; sigma_y in reflectance units.

(5) Physics residual (autodiff ODE residual, the "PINN" term):
    r_{p,t} = (dB/dt)_{theta} - [RUE · APAR · f_T · f_W · f_VPD · s_vig - gamma_sen · sigma((phi - phi_sen)/w_sen) · B]
    where (dB/dt)_theta is the autodiff time derivative of the network's predicted B trajectory.
    Units g DM m^-2 d^-1. gamma_sen [g DM m^-2 d^-1], phi_sen [°C-days], w_sen [°C-days] — tightly bounded pending owner-furnished numerics (D2 ridge fix kept max|rho| context; exact values not yet in code).

(6) Loss: L = L_obs + lambda · L_phys + mu · L_prior (defined in §3).

Observed vs latent: B, phi, s latent; y (SAVI/EVI2/NDMI/NDRE) observed. phi deterministic given Stage-1 weather (or unit-step proxy in Stage 0). RUE fixed prior; kappa/alpha pooled shared; gamma_sen/phi_sen/w_sen tightly bounded; Q_B, sigma_sinf, tau_s learned positive; observation-map coefficients learned on training fields only; network theta (small GRU/MLP over per-pixel series) learns B, s trajectories.

## 2. Observation operator and collocation
- Observed y: SAVI, EVI2, NDMI (NDRE on S30). Collocation points = HLS acquisition dates per pixel (irregular); weather/AGDD interpolated to those dates.
- Per-pixel vs field-median (resolve): this spec targets the per-pixel HLS cube once the pinn-data cube lands. CURRENT artifact is field-median: scratch/local_tools/field_timeseries.py:62-66 computes per-pixel indices then collapses via float(np.nanmedian(...)) to one field-median per field-date-sensor (20224 rows per done.md). Do NOT claim the spec already runs per-pixel on current CSV.
- No METRIC input (binding rule). Stage-0 proxy uses unit-step phi.

## 3. Loss, lambda/mu selection, gradient-nonzero test
- L_obs = sum_{p,t} (y_{p,t} - h(Bhat_{p,t}))^2 / sigma_y^2 (self-supervised reflectance reconstruction; no labels).
- L_phys = sum_{p,t} r_{p,t}^2.
- L_prior anchors kappa, alpha, gamma_sen, tau_s to literature priors (RUE 1.80/1.65 fixed; Christina 2025 caveat above).
- lambda, mu selection (label-free): held-out reconstruction/forecast criterion + residual magnitude ||r||/||total|| + parameter plausibility (RUE/k/Tbase inside literature ranges). Honest statement: no verified label-free AgriPINN equivalent exists — AgriPINN tunes lambda on labelled validation RMSE (Research/31), unavailable here.
- Gradient-nonzero test (implementable design, spec only):
    Inputs: fixed mini-batch of N sequences (x_{1:N}, y_{1:N}); current parameters theta.
    Step 1: run one forward/backward with lambda = lambda0 > 0, mu > 0.
    Assertion A: || grad_{theta_phys}(L_phys) ||_2 > epsilon on that mini-batch (theta_phys = params feeding RUE/kappa/gamma path), proving physics params receive nonzero gradient.
    Assertion B: trajectory with lambda0 > 0 differs from trajectory with lambda = 0 (same seed/data) beyond tolerance tol.
    Expected failure on current code: scratch/train_residual.py:135 sets loss = rec only and the model returns fw unused (phys = torch.var(fw)*0.0 placeholder), so Assertion A fails (grad == 0) and Assertion B fails (no difference).
    Required code change (not implemented here): replace `loss = rec` with L = L_obs + lambda·L_phys + mu·L_prior (lambda>0) and wire fw into the residual so grad flows to physics params.
  This is a standalone test snippet in the spec; no training code executed.

## 4. Identifiability
- Recoverable from per-pixel HLS + Stage-1 weather: relative canopy trajectory B(t), phenology phi(t), stress attenuation s(t) up to observation noise; observation-map coefficients on training fields.
- Not recoverable: RUE (fixed literature prior, not identifiable from reflectance alone); absolute biomass (no field labels); per-field alpha beyond shrinkage bounds [0.65, 1.35]; gamma_sen/phi_sen/w_sen numerics (not yet owner-furnished).
- s_prior semantics: Stage 0 = NaN/absent (MEMORY.md; scratch/local_tools/stage1_tensor.py:135 out["s_prior"] = np.full(..., np.nan) "no soil-water balance yet"), NOT 0. Zero is a stress prior; NaN means no water balance fitted. f_W handling: Stage 0 absent (f_W unavailable, s_prior=NaN); Stage 1 optional FAO-56 K_s prior if water balance fitted; never METRIC. L2 ceiling only, no stress claim.

## 5. Ablation list (paired bootstrap CIs)
1. Data-only NN (lambda=0) vs physics-only M0 vs PINN (lambda>0).
2. Backbone sweep (1D-CNN, GRU, small Transformer) same residual.
3. lambda sensitivity (0, 0.05, 0.1, 0.2, 0.5, 1.0).
4. With/without Stage-1 weather (Stage 0 neutral vs Stage 1 AGDD).
5. With/without harvest/reset impulse.
6. With/without spatial coherence readout.
Baselines: A2 empirical reference curve (Zhao 2025), DOY z-score, ESI anomaly, random-init encoder.
Splits: leave-one-field-out, leave-one-year-out, leave-one-sensor-out. L3/L4 not available (ceiling L2). True LOYO = 0 rows acknowledged.

## 6. Professor-facing naming
Exact sentence: "This is a process-informed residual model (process-constrained growth dynamics with an autodiff ODE residual in the loss), not a PDE-solving PINN; validation ceiling is L2 (reconstruction/forecast on held-out acquisitions), with no field-level biomass labels and no METRIC inputs."

## 7. Blocked/unverified list
- No AgriPINN label-free equivalent verified; lambda tuning without labels unresolved.
- RUE not calibrated on this estate; constants literature-initialised; plant/ratoon RUE split caveat (Christina 2025) unresolved.
- Ta/Tp not measured; f_W absent in Stage 0 (s_prior=NaN).
- True LOYO = 0 rows; no stress naming permitted.
- residual_model.py/train_residual.py physics term currently zero placeholder (train_residual.py:135 loss = rec; fw unused) — must be replaced, not trusted.
- gradient-nonzero test not executed; design only.
- CPU feasibility estimated, not benchmarked.
- Per-pixel pipeline change not tested (current CSV is field-median).
- Any claim of stress detection requires L3/L4 evidence not available.