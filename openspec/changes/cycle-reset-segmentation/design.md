# Design (`cycle-reset-segmentation`)
## Decisions
1. Detection runs on an in-memory daily interpolated SAVI (never written as observations); acquisition sampling preserved for fitting elsewhere.
2. Reset = local minimum following SAVI decline with robust-z(dz) and/or absolute drop ≥ 0.08; candidates within 30 d are merged keeping the deepest point.
3. Optional confirmation via NDTI-style `(SWIR16 − red)/(SWIR16 + red)` upper-envelope excursion > 0.5σ; confidence = high/medium/low, never binary "truth".
4. Ambiguity is first-class: cycles shorter than `min_cycle_days` are dropped from the fit table but reported; annual fallback windows are explicitly `fallback_annual`/`low`.
5. Outputs are `cycles.csv` (git-ignored) with `claim_level` embedded per row.
## Risks
- End-of-2025 window truncated by acquisition availability → report coverage explicitly; do not extrapolate peaks.
- 2020 start: first cycle may be ratoon at unknown vigor → α absorbs it only within bounds; flag field-cycle with low vigor prior in fit.
