# Cycle/Reset Segmentation (`cycle-reset-segmentation`)

**Change ID:** `cycle-reset-segmentation`  
**Status:** implementation complete (2026-12-07); local run pending on fetched/QC'd inputs.  
**Claim ceiling:** **L2**; candidate cycles are `[design-only] [unvalidated]`.

## Staged data contract
Stage 0 verified zarr (used now for smoke/local run). Stage 1 weather not required. Stage 2/3 unused.

## Why
Fitting a single logistic across 2020–2025 is invalid (multiple ratoon cycles). Diagnostics (D3/D5) need per-cycle windows. No validated cycle boundaries exist; therefore this change emits *candidates with confidence*, never truth.

## What Changes
- `scratch/cycle_reset.py`: robust SAVI drop detection (absolute + robust-z), optional NDTI (`SWIR16/red`) confirmation, annual fallback when no resets are found (always `low`), single-cycle fallback for short spans; min-cycle-length enforcement; outputs `cycles.csv` (git-ignored) + report + manifest.
- CLI and tests (`scratch/test_cycle_pissm_full.py`) — synthetic sawtooth recovers 3–5 cycles from 720 days with 7-day sampling.
- D5 harvest-vs-stress confusion matrix is prepared here (detection), but the *evaluation* belongs to `d2-d8-g2-report`.

## Non-Goals
- No claim of true harvest dates; no SWIR confirmation without both bands valid; no production cycle tables; no `cycles/` overwrite; no G2.
- No use of field attribute tables (ratoon/variety absent).

## Authorization gates
G0 APPROVED · G1 GRANTED (local execution allowed) · G2 NOT EVALUATED · G3 FORBIDDEN.
