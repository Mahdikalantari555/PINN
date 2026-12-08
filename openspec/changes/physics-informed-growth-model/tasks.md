# Tasks — physics-informed-growth-model

Convention: `[x]` = done & committed; `[ ]` = open; `(owner)` = owner
workstation or owner decision, not the sandbox.

## Phase 0 — Re-scope & M0 mechanism core (2026-12-08)

- [x] 0.1 Owner re-scope recorded: this change (`openspec/changes/physics-informed-growth-model/`).
- [x] 0.2 `Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md` added verbatim (owner-attached spec of record).
- [x] 0.3 Mechanistic core implemented: `scratch/pissm_growth_core.py` (Beer–Lambert, APAR, RUE, f_T, f_W±interval, f_VPD, biomass recursion + harvest hook; senescence half-max reparam; partial pooling α; bootstrap-t CIs; harvest-first veto; K-draw ensemble). `scratch/test_pissm_growth_core.py` — **17 pytest passed** (numpy/scipy/pytest, `.scratch/venv`, Python 3.11; equations only, no claims).
- [x] 0.4 Ledgers synced (`todo.md`, `done.md`, `MEMORY.md`, `Research/README.md`, `AGENTS.md` thesis-topic line).

## Phase 1 — Data audit & QC (owner, workstation)

- [ ] 1.1 Re-verify Stage-0 zarr hash/manifest against `Research/16_`; keep `lwir11` flagged "not validated LST".
- [ ] 1.2 Add SAR declaration only after provenance (Stage-2) is approved; until then Sentinel-1 = `absent`.
- [ ] 1.3 PAR conversion assumption documented (PAR≈0.48·Rs) in the tensor builder doc string; flag if owner switches to product PAR.

## Phase 2 — Spectral & SAR feature extraction

- [ ] 2.1 NDVI/SAVI/EVI/NDMI/LAI-proxies/FAPAR-proxies; no bare outputs without masks.
- [ ] 2.2 SAR features (VV, VH, VV/VH, trends) behind the Stage-2 declaration.
- [ ] 2.3 Cross-sensor harmonisation policy (per `Research/17_` + spec §2.2-B) with per-sensor quality flags.

## Phase 3 — Weather integration

- [x] 3.0 Stage-1 weather fetched & verified (`Research/22_`); reuse.
- [ ] 3.1 Daily VPD via Tetens from T/RH (M0 `vpd_from_t_rh` reused); document grid resolution (Open-Meteo ≈0.1°/nearest field).
- [ ] 3.2 Cumulative precipitation windows; AGDD series (`accumulated_gdd` M0) exported per field.

## Phase 4 — State-estimation baseline

- [ ] 4.1 Observation-only baseline (spec §14.1 #1) with uncertainty; temporal holdout + LOFO folds.
- [ ] 4.2 Report residual diagnostics vs `Research/16_` QC; no LAI claims without retrieval validation.

## Phase 5 — Mechanistic growth modelling

- [ ] 5.1 Wire M0 core to the tensor; produce APAR/expected-growth trajectories per field/cycle.
- [ ] 5.2 Calibrate f_T/f_W parameters **only** under the Phase-8 protocol (no hand-tuning against outputs).
- [ ] 5.3 Compare against FAO-56 s_prior as a diagnostic (never as truth).

## Phase 6 — Physics-informed learning

- [ ] 6.1 (owner) Implement `s = sigmoid(MLP(h))` in PyTorch; bounds via sigmoid + parameter clipping; CPU training.
- [ ] 6.2 Staged loss activation (spec §11.7); ablation A–F pre-registered before results are unblinded.
- [ ] 6.3 Uncertainty outputs (interval or ensemble LAI/FAPAR/APAR/ΔB).

## Phase 7 — Spatial & (optional) biological constraints

- [ ] 7.1 Boundary-aware Huber spatial regularisation (spec §10.4); ablation E.
- [ ] 7.2 Optional phenology (spec §7, defer until E shows value); ablation F.

## Phase 8 — Validation & ablation (pre-registered!)

- [ ] 8.1 **Owner signature required** on the new pre-registration (amendment to `Research/15_` or new `Research/26_`): refusing to evaluate any model against real data before this is signed. No silent threshold reuse.
- [ ] 8.2 Ablation table A–F (spec §14.2) + physical-consistency metrics (spec §14.4); claim ceiling L2 unless Stage-3.
- [ ] 8.3 If Layer-3 (anomaly/early-warning) is enabled: re-use frozen D2–D8 framework only via the amendment; saturated AC-20 ladder must be replaced with the non-saturating design (Research/23 §3.1).

## Phase 9 — Applications (only after Phase 8)

- [ ] 9.1 Growth monitoring / limitation maps.
- [ ] 9.2 Stress-consistent evidence (NOT "stress detection" as ground truth).
- [ ] 9.3 Anomaly detection module (optional).
- [ ] 9.4 Yield-related modeling — only with Stage-3 yield/biomass data.

## Explicit non-goals / stop conditions

- No edits to `../thesis_implementation/`, no detector/checkpoint release.
- No claim that internal consistency = agronomic validity (spec §15.1-E).
- No re-running the failed 2026-12-08 gates under this change to claim repair.
- Stage-3 acquisition (Research/23 §4.1) is a standing owner action; it gates L3 claims, not Phases 0–4.
