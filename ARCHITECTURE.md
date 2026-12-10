# ARCHITECTURE.md — Living Architecture Record (PINN, sugarcane, Khuzestan)

> **خلاصهٔ فارسی:** این سند منبع حقیقت معماری است. هر مدل، معادله، واحد، ورودی، هدف، تقسیم داده، ادعا و نقص شناخته‌شده اینجا ثبت می‌شود. هر تغییر در کد مدل بدون به‌روزرسانی این سند ناقص است (AGENTS.md، «Physics Integrity Gate»). نمره‌ها و ادعاها فقط با artifact.

**Last updated:** 2026-12-10 (RADIANT experimental scaffold; physics-integrity review: `Research/34_Physics_Integrity_Fix_Plan.md`)
**Claim ceiling:** component-specific. `train_real_pinn.py` is L1 only (`Research/36_`); selected gap-fill/emulation tasks have separate L2 evidence; no model has field-ground-truth validation. **G2 verdict stands:** PISSM-Full not admitted; fallback `DOY/AGDD + OU → A2`; G3 forbidden.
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
| SYN | Independent synthetic crop-growth experiment | `scratch/synthetic_experiment/`, `scratch/synthetic_experiment.py` | synthetic-only model comparison | implemented; no real-data claims | hybrid APAR/GDD residual + observed moisture-proxy head | end-to-end CPU run: `scratch/results/synthetic_experiments/demo/`; 21/7/16 farms, seed 42, about 12 s; report is synthetic-only |
| PHY | Reusable physics-engine scaffold | `scratch/physics_engine/` | unit-aware NumPy/Torch process graph + calibration/strategy contracts | scaffold only; no real-data adapter or evaluation | selectable modules; none implicitly enabled | 8 software tests; full audit/API/plan: `Research/39_Physics_Engine_Audit_Architecture_And_Plan.md`; real-data vertical slice blocked on absent inputs |
| RAD | RADIANT v0.1 experimental package | `scratch/experimental_wcfm/radiant/`, `openspec/changes/radiant-experimental/` | irregular-token encoder + daily bounded process rollout, event/contamination heads, optional gated optical decoder/SAR, CPU trainer/evaluator | partial implementation; 11 software tests pass; R0–R6 gates NOT PASSED; no real-data run | process RHS live; optical decoder locked until independent oracle RMSE+gradient gates; SAR/thermal disabled by default | independent synthetic twin and one-epoch test-decoder plumbing smoke only; no emulator fit, no real-data score, no stress/yield claim |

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

## 4. Equations, units and data contract of RP (as coded, 2026-12-10)

F1–F5 have been implemented in `scratch/train_real_pinn.py` and reviewed in `Research/36_F1F5_Retrain_Assessment_FA.md`. This records engineering status, not predictive skill.

| Quantity | Current implementation | Unit / semantics | Remaining caveat |
|---|---|---|---|
| state B | integrated daily canopy state | dimensionless [0,1] | relative state, not biomass/LAI |
| time | actual date span expanded to daily steps | days; RHS d⁻¹ | assumed daily weather interpolation |
| APAR | model-state fAPAR × PAR from Rs channel | MJ m⁻² d⁻¹ | RUE and scales remain literature priors |
| f_W | bounded differentiable curve over a weather-derived deficit proxy | [0,1] availability factor | irrigation/soil water are not independently observed |
| physics weight | fixed positive `LAMBDA_PHYS` | dimensionless | ablations and out-of-domain validation still needed |
| encoder | GRU over masked observations + weather | causal per sequence | current held-out split is by pixels within the same fields/period |
| empirical evidence | held-out-pixel reconstruction | L1 in-model only | poor baseline-relative skill; see `Research/36_`; no stress/yield claim |

Data contract unchanged (AGENTS.md): METRIC never an input; Stage-1 weather and Stage-2 S1 only with provenance; no field labels.

### Experimental RADIANT v0.1 (not admitted as thesis core)
`RADIANTModel` is isolated under `scratch/experimental_wcfm/radiant/` and does not alter RP/PISSM paths. Its clock is daily days; state `[B, Cab, Cw, theta_root, theta_surface, f_water, R_brown]` uses units `[g DM m-2, µg cm-2, g cm-2, m3 m-3, m3 m-3, 1, g DM m-2]`. The implemented growth term is `epsilon [g DM MJ-1] × APAR [MJ m-2 d-1] × fT × fW`, yielding `g DM m-2 d-1`; soil storage is a simplified bucket with ET0 forcing and is not yet verified against the SPEC 1e-5 mm/day conservation gate. Traits are bounded but their priors are provisional, not locally calibrated. Model encoder consumes observed reflectance/QA and acquisition-time/weather features; its daily process rollout is differentiable. The independent twin has a separate saturating-canopy/bucket generator and distinct generator equations; it is a software fixture, not an AquaCrop-validated crop simulator. Optical decoder is optional and fail-closed until a disjoint ≥100k PROSAIL test set meets per-band RMSE ≤0.01 and a finite-difference gradient correlation ≥0.95. Sensor SRFs must be supplied with source metadata; no official HLS SRF artifact is currently present. SAR WCM is implemented in linear power but not validated; thermal is disabled. Real data, locked spatial IDs, embargo, owner pre-registration, and independent review are absent. Consequently R0–R6 remain NOT PASSED/BLOCKED and no RADIANT metric is an acceptance result. See OpenSpec `radiant-experimental` tasks and its test files for exact coverage.

## 5. Evaluation protocol (binding for any reported number)

- Splits: 2025 held-out year **and** spatial blocks of neighbouring fields (fields are adjacent; plain LOFO is not independent); masked gaps 15/30/60 d; both sensors held out together on dual dates.
- Same harness for all arms: GF-E1 calendar interpolation, DOY climatology, RM, λ=0 NN, M0 physics-only, PINN.
- ≥3 seeds, train to plateau, paired bootstrap CIs, run manifest (command, env, SHA, data hashes).
- Stress map: synthetic twin with an independent generator (AquaCrop-style), held-out-sensor check (optical model vs thermal CWSI), negative controls, METRIC/CWSI only as external checks.

## 6. Defect register

| ID | Defect | Where | Audit rule | Severity | Status | Fix (Research/34 step) |
|---|---|---|---|---|---|---|
| D1 | Observed target y inside APAR | historical `train_real_pinn.py` | R1 | HIGH | fixed in F2; covered by `test_real_pinn.py` (no skill claim implied) | F2, `Research/36_` |
| D2 | Constant PAR 10, real Rs unused | historical `train_real_pinn.py` | R4 | HIGH | fixed in F2; real Rs channel is used | F2, `Research/36_` |
| D3 | State [0,1] vs RHS g m⁻² d⁻¹ | historical `train_real_pinn.py` | C3 | HIGH | fixed in F1; B is dimensionless and RHS d⁻¹ | F1, `Research/36_` |
| D4 | Row index as time | historical `train_real_pinn.py` | R7 | HIGH | fixed in F1; integration uses daily steps from actual dates | F1, `Research/36_` |
| D5 | f_W/f_VPD/s_vig locked to 1 | historical `train_real_pinn.py` | R2 | HIGH | fixed in F3/F9 scope; f_W is live, unsupported f_VPD is omitted | F3, `Research/36_` |
| D6 | Learnable physics gain | historical `train_real_pinn.py` | R5 | HIGH | fixed in F4; physics weight is fixed | F4, `Research/36_` |
| D7 | Encoder blind to observations | historical `train_real_pinn.py` | review | HIGH | fixed in F5; encoder receives masked observations | F5, `Research/36_` |
| D8 | Evaluation/baseline protocol insufficient for L2 | `train_real_pinn.py` | R8 | MEDIUM | partially resolved: disjoint held-out pixels, but matched full-set baselines and independent year/field validation are absent; L1 ceiling retained | F6, `Research/36_` |
| D9 | Residual GRU physics dead (`loss = rec`) | `train_residual.py:136` | R3 | HIGH | open | F7 |
| D10 | RM compared with DOY climatology, not GF-E1 | `residual_eval.py` | review | MEDIUM | open | F6 |
| D11 | Hardcoded `/home/mahdi/...` paths (10 files) | various | R6 | MEDIUM | open | F8 |
| D12 | Weather fetched per field, no causal VPD/dew point | `local_tools/stage1_tensor.py`, weather fetch | review | MEDIUM | open | F9 (`Research/26_` A1–A5) |
| D13 | ET emulator lacks MLP-without-prior ablation | `pinn_eta.py` | review | MEDIUM | open | F10 |
| D14 | RADIANT daily bucket, priors, observation operators and identifiability are not scientifically gated; no official SRF, oracle emulator gate, locked real split, owner thresholds, or independent reviewer verdict | `scratch/experimental_wcfm/radiant/` | R0–R6 | HIGH (release/training block) | open; fail-closed training/optical gate in code; no waiver | complete owner-approved R0–R6 sequentially; do not use as accepted model before review |

## 7. Change log

- 2026-12-09 — created; inventory, target architecture, defect register D1–D13 from the review; auditor (R1–R8, C1–C5) added. Audit on HEAD: 14 HIGH, 17 MEDIUM, 0 waived.
- 2026-12-10 — RP F1–F5 defect statuses reconciled with `Research/36_`; added SYN independent synthetic simulator/SSM/GRU/hybrid experiment. End-to-end run outputs and limitations are recorded in `scratch/results/synthetic_experiments/demo/research_report.md` (synthetic-only).
- 2026-12-10 — delivered the required reuse-first physics-engine audit/API/dependency graph/mapping/priority plan in `Research/39_Physics_Engine_Audit_Architecture_And_Plan.md`; added PHY API/kernel scaffold with eight software tests. The real-data workflow remains blocked; historic results are not reproduced in this checkout.
- 2026-12-10 — added isolated experimental RADIANT v0.1 package and OpenSpec change (`openspec/changes/radiant-experimental/`). Eleven package software tests pass; bounded twin/one-epoch plumbing smokes are not scientific results. R0–R4 remain partial/not passed; R5/R6 blocked; no real holdout improvement. Open D14 (scientific gate/review blocker); uncommitted pending owner decisions and independent physics review. Details in `implementation-status.md`.

## 8. Synthetic experiment architecture (synthetic-only, 2026-12-10)

The generator in `scratch/synthetic_experiment/simulator.py` is independent of the model implementation and does not import M0, PISSM-Full, or RP. Its state is a biomass pool `M` and root-zone water fraction `W`; observations and latent truth are saved separately:

```text
APAR_t = Rs_t × 0.48 × (1 − exp(−k × LAI_t))
M[t+1] = clip(M[t] + RUE × APAR_t × fT × fW × fHeat × fOther × sink − senescence(age_t) × M[t])
W[t+1] = clip(W[t] + (rain + latent_irrigation − ET_demand) / root_capacity, 0, 1)
B_t = M_t / farm_capacity
```

The experiment model receives weather plus *past* noisy observations (causal shift); scenario, suppression labels, water truth and reset times are not model inputs. It compares the AGDD reference, persistence, two-sided interpolation (noncausal reconstruction only), local-trend Kalman SSM, sparse-label GRU, and a GRU with OPTRAM-proxy moisture observation loss and a robust APAR/GDD transition residual:

```text
Bdot_phys = η·APAR(B)·fT(T)·fW_hat·(1−B) − γ(AGDD)·B
L_phys = Huber((ΔB_hat − Bdot_phys)/0.004, 0)
```

This physical residual is an experimental prior, not a calibrated crop law. Event detection uses positive forecast-minus-observed optical residuals; validation-control thresholding and synthetic dense truth make evaluation optimistic versus field deployment. Relative BT-like values are not LST. Full code, tests, configuration, artifacts and results: `scratch/synthetic_experiment/` and `scratch/results/synthetic_experiments/demo/`. Results show this first hybrid configuration is worse than persistence/SSM and did not demonstrate stress detection; see the report for subgroup false alarms and ablations. No real data were read.

## RADIANT repair progress — 2026-12-10
- D15: independent bounds allowed theta_wp >= theta_fc, invalidating available-water calculations. Fixed by conditional parameterization in scratch/experimental_wcfm/radiant/physics.py. Evidence dossier: Research/physics_registry/radiant_soil_water_params.md. Added tests for bounds, strict ordering and finite gradients. This does not calibrate soil hydraulic properties.
- Remaining RADIANT defects: event semantics, forecast forcing vintage, process closure and modality fusion remain open pending their own evidence dossiers.
