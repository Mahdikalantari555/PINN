# Capability: Verified Rust Acceleration

## Requirement: Profile first
Representative workloads SHALL be profiled before selecting code for Rust acceleration.

## Requirement: Pure hot-path selection
Only material self-time functions with stable pure semantics SHALL be considered. I/O-bound and already vectorized native-library work SHALL not be ported without separate evidence.

## Requirement: Behavioral equivalence
Every Rust port SHALL replay representative recorded calls and pass edge-case/numerical parity checks before enablement.

## Requirement: Reversibility
The original Python implementation SHALL remain as fallback and every port SHALL be disableable.

## Requirement: End-to-end performance
Acceptance SHALL use whole-workload benchmarking with noise control and report per-call/end-to-end runtime, peak RAM, and CPU thread settings.

## Requirement: Resource control
Rust parallelism SHALL use explicit worker budgets and avoid uncontrolled nested parallelism with PyTorch/BLAS/OpenMP.
