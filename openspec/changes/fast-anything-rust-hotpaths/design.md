# Design — fast-anything Rust Hot Paths

## Required workflow
1. Select a representative owner-local CPU command.
2. Run `fast-anything scan -- <command>`.
3. Select functions with material self-time and pure/stable semantics (the skill uses 2% as a screening floor).
4. Run `fast-anything port <id>`; read generated `.fast/ports/<id>/TASK.md`.
5. Implement only the Rust function; retain Python original.
6. Run `fast-anything verify <id>`; resolve every mismatch.
7. Run `fast-anything enable <id>`, whole-workload `fast-anything bench`, then `fast-anything report`.
8. Keep only reproducible end-to-end gains beyond A/A noise; otherwise disable.

## Candidate workloads
Synthetic generator loops; per-pixel/window QA and indexing; repeated aggregation/metrics; lab preprocessing. These are candidates only after profiling. Storage/decompression may be I/O-bound; PyTorch and NumPy kernels may already be native.

## Implementation rules
- PyO3 + maturin packaging; Rayon only for independent CPU work.
- Coarse-grained contiguous typed array/chunk interfaces; explicit dtype/shape/stride.
- Release Python during Rust-only compute.
- Avoid per-pixel Python↔Rust calls and object conversion.
- Bound Rayon workers; avoid nested BLAS/OpenMP/PyTorch oversubscription.
- Benchmark release builds; document floating-point tolerance and deterministic behavior.
- Keep optional build and Python fallback; use synthetic/sanitized recorded calls.

## Acceptance
Replay verification, edge-case/numerical parity, and end-to-end benchmark with A/A noise control. Report per-call and total-workload speedup, wall time, peak RAM, CPU threads, and build profile. Microbenchmark-only wins are insufficient.
