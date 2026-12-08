# Design — physics-informed-growth-model

Source of truth for the science: `Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md`
(owner-attached, verbatim). This file only records *how this repository will
honour it*; it does not reinterpret the spec.

## 1. Layer separation (from spec §1, §6)

- **Layer 1 — Multi-Sensor State Observation** (`optical HLS L30/S30` +
  `Sentinel-1 (declared; absent)` + `Stage-1 weather (verified, Research/22_)`).
  Output: per-pixel/per-field observation vector with masks + quality flags +
  acquisition protocol (HLS v2, 30 m grid, EPSG:32639).
  Sensor asynchrony and 1-date transient coherence handled as in the existing
  tensor builder (`scratch/local_tools/stage1_tensor.py`).
- **Layer 2 — Physics-Informed Growth Modeling (core)**: Beer–Lambert FAPAR,
  APAR = PAR·FAPAR, RUE ΔB_pot, `f_T(T)`, `f_W(Ta/Tp clip)`, `f_VPD`, optional
  learnable `s = sigmoid(MLP(h))`; constraints per spec §10.3; biomass state
  recursion `B_{t+1} = B_t + ΔB_t − L_t` (spec §8.8).
- **Layer 3 — Downstream tasks (optional, not the thesis core):** growth
  monitoring, limitation assessment, stress-consistent evidence mapping,
  anomaly detection, early warning, prediction, mapping. Each is an adapter on
  the core — none is a mandatory dependency.

**Architectural invariant:** the core must remain executable and meaningful
with phenology disabled (spec §7.5) and with SAR absent (Stage-1 only).

## 2. Module map (this repository)

| Component | Artifact | Status |
|---|---|---|
| Mechanistic core (NumPy reference) | `scratch/pissm_growth_core.py` + tests | **M0 done 2026-12-08** (17 pytest) |
| FAO-56 water balance (s_prior input) | `scratch/water_balance.py` (existing, tests green) | reused as diagnostic input |
| Stage-1 tensor (observation layer) | `scratch/local_tools/stage1_tensor.py` (existing) | reused |
| State estimator / fusion (spec §9) | not started | blocked on Phase 1–3 |
| Learnable limitation MLP | not started | owner-env PyTorch |
| Phenology (optional) | not started | deferred by design |
| Ablations A–F (spec §14.2) | not started | requires new protocol |

## 3. Physics layer choices for M0 (and why)

| Equation | Implementation | Initialiser (NOT calibrated) |
|---|---|---|
| FAPAR = 1−e^(−kLAI) | `beer_lambert_fapar` | Keating k=0.38 |
| APAR = PAR·FAPAR | `apar`; `par_from_rs (PAR≈0.48·Rs, flagged assumption)` | — |
| f_T piecewise-linear | `temperature_response` | Keating base 9 / opt 32 / max 45 °C |
| f_W = clip(Ta/Tp) | `water_limitation` + `water_limitation_interval` | scenario-derived ratio ONLY (Ta/Tp unmeasured) |
| f_VPD linear-clip | `vpd_status_limitation (vpd_crit=4 kPa flagged placeholder)` | not literature-fixed |
| ΔB = RUE·APAR·f_T·f_W·f_VPD·s | `potential/biomass_increment` | RUE 1.80/1.65 (plant/ratoon) |
| B recursion + loss/harvest hook | `biomass_step` (raises on negative biomass) | — |
| Senescence reparam | `senescence_rate` (half-max AGDD + slope sigmoid) | agdd50/slope user-supplied |
| Hierarchical shrinkage α | `partial_pool` | prior = bounded α prior from `pissm_full` work |
| Bootstrap-t CIs (non-gated) | `bootstrap_t_interval` (jackknife-studentised) | — |
| Harvest-first veto | `harvest_first_decision` | thresholds MUST be pre-registered |
| K-draw ensemble alerts | `ensemble_alert` | majority vote default |

The learnable `s` is deliberately NOT in the M0 module signature yet — it is a
documented hook (`biomass_increment(..., s=...)`) exactly as spec §10.2 defines;
the MLP itself is owner-env PyTorch work.

## 4. Honest improvement map (Research/23 §4 → this change)

| Research/23 improvement | Where it landed |
|---|---|
| 3a senescence reparameterisation (D2 ridge) | `senescence_rate` + tests; D2 gate NOT re-run |
| 3a′ partial pooling | `partial_pool` + tests |
| 3b Ta/Tp interval honesty | `water_limitation_interval` + tests |
| 3c bootstrap-t CIs (D3 cell, non-gated) | `bootstrap_t_interval` + tests |
| 3d harvest-first two-stage gate (D5) | `harvest_first_decision` + tests |
| 3e K-posterior-draw ensemble (D5 specificity) | `ensemble_alert` + tests |
| Stage-3 acquisition (§4.1) | pending owner; NOT implementable here |
| Benchmark re-registration (§4.2) | pending owner signature; template in `tasks.md` P8 |
| (re-running failed gates retroactively) | forbidden without new pre-registration |

## 5. Evaluation protocol (delta vs Research/15)

- The M0 core defines **nothing** about gates. Any claim on real data requires:
  (i) owner-signed amendment to pre-registration (Phase P8), (ii) fresh LOFO/
  LOYO folds, (iii) the spec §14.1 baselines 1–5 and §14.2 ablations A–F,
  (iv) explicit statement of the calibration-population limits (Keating 1999;
  Research/24), (v) L2 ceiling unless Stage-3 lands.
- False-alarm budget, FAR thresholds, AUPRC targets etc. are inherited from
  `Research/15_` ONLY when Layer 3 is enabled; the core itself is evaluated on
  spec §14.4 metrics (MAE/RMSE/bias/calibration/physical-consistency), NOT on
  FAR/AUPRC.
- No LAI claim; `lwir11` used only with product spec verified; no
  METRIC-as-input; no cross-sensor leakage in folds (LOFO/LOYO as written in
  `Research/15_`).

## 6. Dependencies & environment

M0 (this change, sandbox): `numpy`, `scipy`, `pytest` only (Python 3.11,
`.scratch/venv`, git-ignored). Later phases (owner workstation, `geo` env):
`xarray`, `zarr`, `rasterio`, `geopandas`, `PyTorch (CPU ok)`, `matplotlib`;
HLS zarr at `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`.

## 7. Failure modes (kept visible)

1. Stage-3 never arrives → deliverable stays L2 core model + ablation study on
   synthetic/unlabelled folds only; the thesis claims must say so.
2. `Ta/Tp` identifiability: f_W unverifiable without ET0↔ETa separation or
   Stage-3 anchor; report `water_limitation_interval` widths always.
3. Benchmark saturation repeat (AC-20 trap) → any AUPRC/FAR claim requires the
   Phase-8 re-registration, not a re-use of the saturated ladder.
