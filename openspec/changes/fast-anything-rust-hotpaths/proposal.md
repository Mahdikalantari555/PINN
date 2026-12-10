# Proposal — fast-anything Rust Hot Paths

**Status:** profiling and design first; no Rust port is accepted before local profiling.  
**Workflow:** upstream fast-anything skill, one function at a time.

## Problem
The repository has CPU-oriented simulation, preprocessing, and experiment code. Rewriting large parts in Rust without profiling may add complexity and fail to accelerate work dominated by PyTorch, NumPy, storage, or native libraries.

## Change
Profile representative owner-local commands, select only pure functions with material self-time, port with PyO3/maturin (and Rayon when justified), replay recorded calls, and benchmark the whole workload with noise controls.

## Goals
Establish reproducible baseline; port measured hotspots only; preserve Python fallback; prove output equivalence and end-to-end benefit; control CPU threads.

## Non-goals
No wholesale rewrite, default porting of PyTorch/autograd/vectorized NumPy, enabling unverified ports, or claiming speedup from microbenchmarks alone.
