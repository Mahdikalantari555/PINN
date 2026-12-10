# Proposal — RADIANT Defect Repair

**Status:** implementation specification; physical changes remain gated by evidence dossiers and owner authorization.  
**Scope:** isolated experimental package `scratch/experimental_wcfm/radiant/`.

## Problem
RADIANT v0.1 has semantic and causal defects that prevent scientific interpretation. Passing unit tests or gradient smoke tests cannot establish valid event transitions, water balances, forecast inputs, or physics losses.

## Change
Create a defect register and repair each issue with minimal changes, pre-written regression tests, and the mandatory physics-research-first and integrity reviews. Preserve v0.1 outputs/checkpoints as historical evidence.

## Goals
Make state/event semantics explicit; enforce causal forcing; separate process closure from residual regularization; enforce parameter ordering and flux accounting; ensure modality values are truly consumed; keep unsupported paths disabled.

## Non-goals
No real-data training, stress claims, unvalidated PROSAIL/S1/thermal activation, or G0–G3 bypass.
