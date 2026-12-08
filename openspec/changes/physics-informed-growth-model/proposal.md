# Proposal — physics-informed-growth-model (`L2`, design-only)

**Date:** 2026-12-08 · **Owner:** ratified direction of 2026-12-08 (message
condensed: thesis core must be *Physics-Informed Modeling of Sugarcane Growth
Dynamics and Crop Condition Using Multi-Sensor Satellite Time Series and
Meteorological Data*; anomaly/stress detection is an optional Layer-3 module,
not the thesis core).

**Supersedes (scope, not evidence):** the early-warning PISSM framing as the
thesis core. The `G2` verdict on the detection contract stands unchanged
(`Research/23_G2_Owner_Decision_2026-12-08.md`); this change re-aims the
research programme forward.

## Why

1. The 2026-12-08 `G2` verdict showed the detection contract is not satisfiable
   on this estate with the current data (D2/D3/D5/D7-D8/G5 FAIL). A core tied to
   one downstream task inherits that fragility.
2. The owner's stated final goal (2026-12-08) is a physics-informed model of
   **growth dynamics and crop state** from multi-sensor satellite time series
   and meteorology — independent of task.
3. A three-layer separation (Observation → Physics-Informed Growth Modeling →
   Flexible Applications) keeps the scientific contribution modular,
   interpretable, and publishable even if applications change.

## What changes

- New thesis title (EN): *Physics-Informed Modeling of Sugarcane Growth
  Dynamics and Crop Condition Using Multi-Sensor Satellite Time Series and
  Meteorological Data.*
- New research question, objectives, architecture (Layer 1/2/3), capability
  map, evaluation protocol — recorded verbatim in
  `Research/25_Physics_Informed_Sugarcane_Growth_Model_Spec.md`.
- New OpenSpec change tracks Phases 0–9 of the spec (`tasks.md`), starting
  with M0: an executable, unit-tested NumPy mechanistic core (`scratch/pissm_growth_core.py`).

## Hard boundaries (unchanged)

- **G3 forbidden.** Nothing here authorises production implementation, model
  promotion, detector release, or deployment.
- Frozen D2–D8 thresholds and `Research/15_` pre-registration **not edited**;
  the new direction does NOT retro-fit the old verdict. Evaluating the new
  model against real data requires a new pre-registered protocol + owner
  signature.
- **L2 ceiling.** No L3/L4 claim without Stage-3 records (irrigation, harvest,
  ECe, yield/sucrose/biomass).
- No use of `lwir11` as validated LST; no METRIC-as-input; no LAI/landsat
  ST_B10 data; no `thesis_implementation/` edits.
- Stage-1/Stage-2 extensions stay exactly as verified/declared (weather:
  `Research/22_`; S1: declared, not acquired); `s_prior` remains a derived
  prior, not validation.

## Why now

- `Research/23_` established the detection path is blocked at L2.
- `Research/24_APSIM_Deep_Dive.md` established the process-model reference
  (APSIM) is a *generator/reference*, not a validator — so the core must be
  self-contained and uncertainty-aware rather than an APSIM port.
- The M0 core already runs and is tested (17 pytest) — see `tasks.md` Phase 0.

## Risks / honest notes

- The spec's recommended PyTorch stack is **not installed in the cloud
  sandbox**; Phase 0/M0 is NumPy reference code. PyTorch wiring is owner-env
  work (`geo`), not claimed here.
- Real-data execution remains blocked on the Stage-3 decision. Nothing in this
  change fabricates irrigation/harvest/ECe labels or claims they exist.
