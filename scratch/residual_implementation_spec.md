# Residual (AgriPINN-style) implementation spec — Phase A2

Status: implementation-ready spec, no code yet. Phase B starts after pinn-data eval harness lands.
Owner: pinn-review. Scope: scratch/residual_implementation_spec.md only.

## 1. Loss formula (physics-guided/residual, NOT a true PINN)

L_total = L_phys + λ_rec * L_rec + λ_fw * L_fw_prior + λ_smooth * L_smooth

- L_rec: masked self-supervised reconstruction. MSE over observed NDVI days only; predicted NDVI head vs observed NDVI with artificial gaps masked. Target index = held-out observed NDVI (E1 style).
- L_phys: residual of biomass ODE mapped onto EXISTING M0 functions in scratch/pissm_growth_core.py:
  - accumulated_gdd (thermal time)
  - phenology_phase_mask (phase gate + harvest event detection)
  - gated_biomass_step (biomass accumulation with harvest reset)
  Residual: ||B_{t+1} - gated_biomass_step(B_t, dB_pred, phase_mask, harvest_events)|| plus penalties for negative biomass, out-of-phase growth, harvest-reset consistency.
- L_fw_prior: bounded latent F_W in [0,1] via sigmoid; optional range prior [0.3,1.0]; NO data target.
- L_smooth: temporal smoothness on F_W and B (small).
- RUE stays bounded prior (1.80/1.65), not estimated parameter with CI.
- f_W is LATENT and bounded; not claimed as implemented water balance (Stage 1 s_prior = NaN). Marked latent/bounded in all figures.
- Explicitly NOT a true PINN: no PDE residual solved; physics enters as residuals/penalties + bounded parameters. Label = physics-guided/residual.

## 2. Smallest backbone in geo env

Env check: /home/mahdi/micromamba/envs/geo has torch 2.15.0+cu132 (CPU only; no CUDA). Fallback if torch absent: NumPy-only GRU (pure Python, slower) — not needed now.

Backbone: 1-layer GRU, hidden dim 32, window L=30 days. Inputs per pixel-day: [NDVI_obs, AGDD, Rs, T, RH, S1 backscatter]. Heads: NDVI recon (1), latent biomass B_t (1), F_W (1, sigmoid). Frozen M0 constants.

## 3. Phase-B plan

Files: scratch/residual_model.py, scratch/residual_train.py, scratch/test_residual_model.py, scratch/residual_predictions_*.csv.

Training loop:
1. Build masked series from field_timeseries.csv + stage1 tensor (AGDD).
2. For each batch window L=30: mask 15/30/60 d gaps (pinn-data contract).
3. Forward GRU -> heads.
4. Compute L_total; backward; Adam lr=1e-3.
5. Log metrics per gap bin.
Success criterion vs calendar baseline via pinn-data harness: pre-registered threshold = masked-reconstruction MAE improvement >=10% relative in long-gap bin (31-60d) AND no regression in 1-15d bin; plus phase consistency (monotone biomass outside harvest resets). Calendar baseline MAE 0.019164 (E1).

## 4. Blockers and non-claims

Blockers: APSIM synthetic pretraining pending atlas literature check; no field labels (Stage 3 absent); f_W latent only.
NOT claimed: no G3; no label-based supervision; no water balance; RUE not identifiable; real-data model results require pre-registration amendment.