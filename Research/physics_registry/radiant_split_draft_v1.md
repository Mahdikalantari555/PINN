# RADIANT split protocol — draft v0.1

**Status: DRAFT / NOT LOCKED.** This file records the owner's approved temporal defaults only. It is not a valid training/evaluation split and must not be used to unlock real training.

## Temporal defaults

| Partition | Years | Status |
|---|---:|---|
| Train | 2020–2023 | Proposed |
| Validation | 2024 | Proposed |
| Test | 2025 | Proposed |
| Calibration | Unassigned | Blocked |

## Spatial protocol

- Grouping key: farm ID, sourced from the real farm geometry/archive metadata.
- Intended design: spatial-block holdout with farm-level grouping.
- Block size and embargo distance are intentionally unset until actual projected farm geometries are inspected.
- Pixel-level random splitting is prohibited because it leaks spatially correlated observations.

## Observation and baseline policy

- Preserve same-day L30/S30 observations separately until platform/SRF routing is scientifically reconciled.
- Use validated HLS QA masks; do not impute cloud gaps or missing weather.
- Required matched baselines: calendar climatology and last-valid-observation persistence. Both leakage-safe baseline functions are implemented in `scratch/experimental_wcfm/radiant/baselines.py` and have synthetic regression tests; real-harness outputs are pending.
- Evaluate every baseline with the exact same temporal masks, spatial groups, target definition, and metric harness as RADIANT.

## Lock blockers

1. The calibration partition must be assigned without overlap with validation or test.
2. Actual farm geometries are needed to define spatial blocks and embargo.
3. Baseline implementations and their matched evaluation outputs are not yet present.
4. The owner must explicitly authorize the final manifest.

See radiant_split_draft_v1.json for the machine-readable draft. owner_authorized is deliberately false.
