# ARCHITECTURE.md — Living Architecture Record (PINN, sugarcane, Khuzestan)

> **خلاصهٔ فارسی:** این سند منبع حقیقت معماری است. هر مدل، معادله، واحد، ورودی، هدف، تقسیم داده، ادعا و نقص شناخته‌شده اینجا ثبت می‌شود. هر تغییر در کد مدل بدون به‌روزرسانی این سند ناقص است (AGENTS.md، «Physics Integrity Gate»). نمره‌ها و ادعاها فقط با artifact.

**Last updated:** 2026-12-09 (created after the physics-integrity review; see `Research/34_Physics_Integrity_Fix_Plan.md`)
**Claim ceiling:** L2 (no field labels). **G2 verdict stands:** PISSM-Full not admitted; fallback `DOY/AGDD + OU → A2`; G3 forbidden.
**Update rule:** edit §2–§6 in the same commit as any model/loss/eval change; append a line to §7.

---

## 1. Thesis target (what the architecture is for)

- **Core:** physics-informed model of sugarcane growth dynamics and crop condition from multi-sensor satellite time series + weather (`Research/25_`).
- **Primary output requested by owner (2026-12-08):** pixel × date map of *likely* stressed pixels. Allowed wording until independent evidence: "growth deficit relative to weather-expected trajectory" — not "stress" (AGENTS.md).
- **Secondary outputs from the same state:** gap-filled indices, phenology/thermal age, ETa (emulation only), yield only if harvest/yield tables arrive.
- **Generalisation (future):** same core with crop trait vector + literature priors (`Research/28_`, `Research/crop_params/`).

## 2. Component inventory

| ID | Component | File(s) | Role | Status | Physics live? | Evidence / last result |
|---|---|---|---|---|---|---|
| M0 | Mechanistic growth core (Beer–Lambert, APAR, RUE, f_T, f_W, f_VPD, senescence, harvest hook) | `scratch/pissm_growth_core.py` | equation library | design-only, 17 + 5 tests | n/a (library) | no real-data fit |
| PF | PISSM-Full state-space | `scratch/pissm_full.py`, `d2_d8_harness.py` | state-space model | **rejected at G2** | — | max\|ρ\| 0.930, FAR 0.595, ΔAUPRC −0.138 (`Research/21_`, `23_`) |
| WB | FAO-56 soil-water bucket → `s_prior` | `scratch/water_balance.py` | stress prior | implemented, not wired into any trained model | yes (library) | — |
| GF-E1 | Calendar interpolation gap-fill | `scratch/gapfill_experiment.py` | **strongest gap-fill baseline** | L2 | no | 2025 holdout MAE 0.0191635, R² 0.9815, n 3519 (`done.md`) |
| GF-P | Physics-residual gap-fill (AGDD interp + MLP) | `scratch/pinn_gapfill.py` | candidate | result not recorded in `done.md` | bounded rate penalty | — |
| ET | ET emulator (ET0·Kc(SAVI) + bounded MLP residual) | `scratch/pinn_eta.py` | emulation of METRIC ETaDaily | L2 emulation | prior only | 2025 MAE 1.26, R² 0.833; **no MLP-without-prior ablation** |
| RM | Residual GRU (NDVI, bio, fw heads) | `scratch/residual_model.py`, `train_residual.py`, `residual_eval.py` | gap reconstructor | L2 | **NO — loss = rec only** | MAE 0.07728 vs DOY climatology 0.09522 (not vs GF-E1) |
| RP | "Real PINN" ODE-residual MLP | `scratch/train_real_pinn.py` | intended core | F1–F5 integrity rewrite done (`6fbe301`); **L1 in-model only, predictive skill NOT demonstrated** (not PDE-PINN, no stress claim) | gradient flows (SGD probe), physics live | assessment: `Research/36_F1F5_Retrain_Assessment_FA.md` |
| AUD | Physics-integrity auditor + runtime contract | `scratch/audit/`, `skills/physics-integrity-audit/`, `agents/physics-auditor.md` | gate | active | — | 9 tests |

## 3. Target architecture (agreed direction, not yet implemented)

```
weather (ERA5-Land cell-level, causal VPD/dew point; Ahvaz-corrected)  ─┐
HLS L30/S30 pixel indices (masked)  ─► encoder (GRU, sees masked obs) ──┼─► bounded per-pixel parameters (φ0, α, τ, water-curve knots)
Sentinel-1 VV/VH (per orbit)        ─┘                                  │
                                                                         ▼
           differentiable process core (daily, days as clock, harvest = reset)
             phenology  φ_{t+1} = φ_t + f_GDD(T)
             canopy     fAPAR_t = 1 − exp(−k·LAI(B_t))
             growth     dB/dt = r_max · (Rs_t/Rs_ref) · fAPAR_t · f_T(T_t) · f_W(D_t) − sen(φ_t)·B_t     [B: dimensionless, t: d]
             water      D_t from FAO-56 bucket (ET0, Kc(φ), rain, irrigation = latent input)
             f_W        learned 1-input monotone bounded curve (Fang & Gentine 2024 style)
                                                                         ▼
           observation operators  h_VI(B), h_S1(B, soil moisture) (water cloud), optional h_CWSI (check only)
                                                                         ▼
 outputs: B(t), φ(t), f_W(t) → P(f_W < τ) "likely growth-limited" map; gap-fill; ETa (emulation)
```

Loss: `L = L_obs(masked y) + λ·L_phys + μ·L_prior`, λ>0 fixed by label-free criterion (held-out reconstruction + residual share + parameter plausibility). No learnable physics gain.

## 4. Equations, units and data contract of the CURRENT RP (as coded, 2026-12-09)

| Quantity | Coded as | Unit as coded | Problem |
|---|---|---|---|
| state B | MLP sigmoid output | dimensionless [0,1] | RHS is g DM m⁻² d⁻¹ → unit mismatch (D3) |
| time | `arange(n)/n` per pixel | row-index fraction | not days, irregular sampling ignored (D4) |
| APAR | `10.0 · clamp(y)` | "MJ m⁻² d⁻¹" | uses the **observed target** y (D1); real Rs unused (D2) |
| f_W, f_VPD, s_vig | ones | — | stress not representable (D5) |
| physics gain | `sigmoid(physics_scale)` learnable | — | optimiser can shrink physics (D6) |
| encoder input | (t, AGDD, f_T, DOY sin/cos) | — | sees no observation → climatology curve (D7) |
| evaluation | MAE over all windows | — | train data scored, no split (D8) |

Data contract unchanged (AGENTS.md): METRIC never an input; Stage-1 weather and Stage-2 S1 only with provenance; no field labels.

## 5. Evaluation protocol (binding for any reported number)

- Splits: 2025 held-out year **and** spatial blocks of neighbouring fields (fields are adjacent; plain LOFO is not independent); masked gaps 15/30/60 d; both sensors held out together on dual dates.
- Same harness for all arms: GF-E1 calendar interpolation, DOY climatology, RM, λ=0 NN, M0 physics-only, PINN.
- ≥3 seeds, train to plateau, paired bootstrap CIs, run manifest (command, env, SHA, data hashes).
- Stress map: synthetic twin with an independent generator (AquaCrop-style), held-out-sensor check (optical model vs thermal CWSI), negative controls, METRIC/CWSI only as external checks.

## 6. Defect register

| ID | Defect | Where | Audit rule | Severity | Status | Fix (Research/34 step) |
|---|---|---|---|---|---|---|
| D1 | Observed target y inside APAR | `train_real_pinn.py:505,510` | R1 | HIGH | open | F2 |
| D2 | Constant PAR 10, real Rs unused | `train_real_pinn.py:509` | R4 | HIGH | open | F2 |
| D3 | State [0,1] vs RHS g m⁻² d⁻¹ | `train_real_pinn.py` physics_prediction | C3 | HIGH | open | F1 |
| D4 | Row index as time | `train_real_pinn.py:459` | R7 | HIGH | open | F1 |
| D5 | f_W/f_VPD/s_vig locked to 1 | `train_real_pinn.py:211-212,304,401,457-458,512-514` | R2 | HIGH | open | F3 |
| D6 | Learnable physics gain | `train_real_pinn.py:114` | R5 | HIGH | open | F4 |
| D7 | Encoder blind to observations | `train_real_pinn.py` build_pixel_arrays | review | HIGH | open | F5 |
| D8 | Eval on training data, 5 epochs | `train_real_pinn.py:534,585` | R8 | MEDIUM | open | F6 |
| D9 | Residual GRU physics dead (`loss = rec`) | `train_residual.py:136` | R3 | HIGH | open | F7 |
| D10 | RM compared with DOY climatology, not GF-E1 | `residual_eval.py` | review | MEDIUM | open | F6 |
| D11 | Hardcoded `/home/mahdi/...` paths (10 files) | various | R6 | MEDIUM | open | F8 |
| D12 | Weather fetched per field, no causal VPD/dew point | `local_tools/stage1_tensor.py`, weather fetch | review | MEDIUM | open | F9 (`Research/26_` A1–A5) |
| D13 | ET emulator lacks MLP-without-prior ablation | `pinn_eta.py` | review | MEDIUM | open | F10 |

## 7. Change log

- 2026-12-09 — created; inventory, target architecture, defect register D1–D13 from the review; auditor (R1–R8, C1–C5) added. Audit on HEAD: 14 HIGH, 17 MEDIUM, 0 waived.
