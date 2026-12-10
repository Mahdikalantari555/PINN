# Tasks — fast-anything Rust Hot Paths

## Phase 0 — Baseline
- [ ] 0.1 Select representative synthetic, preprocessing, evaluation, and training commands.
- [ ] 0.2 Record environment, Git SHA, threads, wall time, and peak RAM.
- [ ] 0.3 Run fast-anything scan on owner-local workloads.
- [ ] 0.4 Reject I/O/native-library dominated candidates.

## Phase 1 — First port
- [ ] 1.1 Select one pure function with stable semantics.
- [ ] 1.2 Record synthetic/sanitized calls and inspect TASK.md.
- [ ] 1.3 Implement with PyO3/maturin; add Rayon only if justified.
- [ ] 1.4 Run cargo check/build and fast-anything verify.
- [ ] 1.5 Add edge, NaN/mask, dtype, shape, and numerical-tolerance tests.

## Phase 2 — Benchmark
- [ ] 2.1 Enable the verified port reversibly.
- [ ] 2.2 Run whole-workload benchmark with A/A noise control.
- [ ] 2.3 Record runtime, peak RAM, CPU utilization, and thread budget.
- [ ] 2.4 Keep only reproducible end-to-end wins.
- [ ] 2.5 Add CI correctness checks and rollback instructions.

## Phase 3 — Expand
- [ ] 3.1 Repeat for next ranked hotspot only after first-port review.
- [ ] 3.2 Preserve optional build and Python fallback.
- [ ] 3.3 Publish performance report without unmeasured speedup claims.
