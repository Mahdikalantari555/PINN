# A2 AGDD/DAE empirical comparator — implementation note

Date: 2026-12-11  
Status: **research prototype; not yet protocol-complete or connected to the G2 harness**

## What was implemented

- `scratch/a2_agdd_baseline.py` implements a one-pixel empirical expected-growth surface using two explicit coordinates: accumulated growing degree days (AGDD) and days after emergence (DAE).
- The surface uses a compact Gaussian neighbourhood and weighted median, with robust scaling estimated from training years only.
- Training residuals are cross-fitted by leaving one training year out. The OU timescale and stationary residual scale are estimated from those cross-fitted residuals using irregular acquisition intervals.
- Held-out scoring uses causal OU innovations. The evaluation years cannot overlap training years, and the scoring function never refits on evaluation observations.
- `scratch/test_a2_agdd_baseline.py` uses six synthetic seasons and checks anomaly response, train/test separation, minimum year support, non-negative phase coordinates, and the single-pixel input contract.

## Important boundaries — do not claim these are solved

1. **DAE anchor:** DAE must be days after an independently verified emergence date. The current Stage-1 field tensor does not contain a verified emergence anchor. A candidate SAVI cycle start is not automatically emergence and must not be substituted.
2. **Pixel-level input:** The current Stage-1 tensor is field-level/ROI-aggregated. The registered A2 description requires pixel-level residuals before spatial aggregation. This prototype accepts one pixel series; there is no pixel-level archive adapter yet.
3. **DOY-V discrepancy:** The design spec §8 describes `b_c(DOY-V, AGDD)`, while §15 names the A2 arm as AGDD/DAE-aligned. These are not assumed equivalent. The exact coordinate definition must be resolved against the cited Zhao et al. method before claiming exact reproduction.
4. **Weather provenance:** AGDD must be computed from documented daily temperature inputs, base temperature, and emergence anchor, with provenance and missing-day policy. The prototype consumes AGDD; it does not fetch weather or compute AGDD.
5. **No gate promotion:** This implementation is not inserted into D7/D8 and does not change historical AC-20 values, frozen thresholds, the G2 owner verdict, or the G3 prohibition.

## Next acceptance criteria

- Verify the exact Zhao et al. (2025) definitions of DOY-V, DAE, AGDD, baseline fitting and residual construction.
- Decide whether the project can lawfully/technically retain pixel-level HLS trajectories through the pipeline; if not, define a clearly named field-level analogue rather than claiming pixel-level A2.
- Add an independently sourced emergence/planting anchor and auditable AGDD construction.
- Only then add a separate A2 arm to a newly registered benchmark, fit it inside each training fold, and compare it with M0 on held-out fields/years.
