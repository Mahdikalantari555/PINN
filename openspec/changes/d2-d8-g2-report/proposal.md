# Real-Data Diagnostics & G2 Report (`d2-d8-g2-report`)

**Change ID:** `d2-d8-g2-report`  
**Status:** harness implemented and smoke-verified 2026-12-07 (`scratch/d2_d8_harness.py` + `scratch/report_g2.py`, 35 pytest passed); full 32-field run and `Research/21_` generation are owner-executed (exact command in `todo.md` Priority 2). No self-verdict; G2 remains an owner decision.  
**Claim ceiling:** **L2**; this change outputs a *report for the owner's G2 decision*, never a feasibility verdict by itself.

## Staged data contract
Stage 0 + Stage 1 (verified by Change 1). Stage 2/3 absent. No METRIC/LAI/ST_B10.

## Why
`G2` is an owner decision grounded in D1–D8 evidence. This change executes that evidence exactly as frozen in Research/15_ §5, on training folds, with no threshold edits.

## What Changes
- Diagnostic harness: split management (LOFO/LOYO ±30 d, holdout untouched for calibration), D2 (|ρ|≤0.90 + finite 95% profile CIs), D3 (bias ≤ 15%, coverage ∈ [88%, 98%]) on synthetic folds then zarr-cadence-matched sparsity, D4 saturation ceiling, D5/G4 harvest-vs-stress controls, D6 cross-sensor check on 57 dates, D7 ablation ladder (`PISSM-Opt`, `PISSM-Full`, `A2`, `>=2-pass`; internal Stage-1 EnKF comparator not supervisor-facing), D8/AC-20 vs `A2`.
- Non-circular injection ladder S1–S6 (gradual / sharp / 1-date / phenology-shift-negative) → AUPRC, Recall@FAR≤5%, F1, lead-time; `FAR ≤ 5%` and `≤ 2.0` alerts/field-season budget.
- Output: `Research/21_G2_Feasibility_Report.md` (signed L2; includes 32-contiguous-fields caveat) + `openspec` task closure 5.3–5.7 + ledgers update.

## Non-Goals
- No verdict inside the report; no production code/detector changes; no Stage 2/3 work; no supervisor deck rewrite beyond linking appendices if owner asks.
- No relaxation of frozen thresholds; if a gate fails, report the failure and the mandated fallback (`DOY/AGDD + OU` → `A2`).

## Authorization gates
G0 APPROVED · G1 GRANTED (execution authorized) · G2 = **owner decision after this change's report** · G3 FORBIDDEN.
