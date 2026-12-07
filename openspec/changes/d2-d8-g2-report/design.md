# Design (`d2-d8-g2-report`)
## Decisions
1. Harness is a thin orchestrator over `pissm_full.fit_full_cycle` per cycle; nothing re-implements dynamics. A Numba-JIT drop-in replaces only the integrator for runtime (parity ≤1e−12 asserted in pytest); the pure-Python reference is untouched.
2. Training folds first: D2/D3 never see holdout; LOFO/LOYO holdout used only for final stability table; paired L30/S30 dates stay together.
3. Injections are non-circular: stress signals are injected into channels without changing model physics terms, verified by a negative phenology-shift arm that must NOT alert.
4. Report generator writes the numbers and the frozen thresholds side-by-side; any PASS is marked `gate=PASS(owner to ratify)`.
5. G5 thermal branch is computed but only admitted if it improves ΔAUPRC ≥ 0 and ≥ 5% MDM or ≤ −2 d lead — otherwise the branch is reported as rejected. It uses the L30 TOA-BT cohort ΔT proxy, never LST/CWSI, and additionally requires D6 r ≥ 0.85.
6. D5/G4 FAR is window-level: the fraction of confirmed-reset control windows with ≥1 late alert (in [0,1]), with threshold calibrated on the early 60% of each cycle. AC-20 Δdelay is signed `(t_alert_PISSM − t_alert_A2)`; negative means earlier.
## Risks
- Estate replication: 32 contiguous fields → all LOFO/LOYO statements carry an explicit limitation note.
- Cycle mis-segmentation → confidence-weighted results only; low-confidence cycles excluded from headline metrics (counted separately).
