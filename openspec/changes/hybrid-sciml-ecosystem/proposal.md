# Proposal — Hybrid Scientific Computing Ecosystem

**Status:** research/design only; package adoption is gated by PoC evidence.  
**Decision:** hybrid architecture. Python + PyTorch remain core; external models are optional adapters or independent references.

## Problem
Reimplementing every crop, water, and radiative process risks duplicated equations and weak validation. Migrating wholesale to Julia SciML or JAX Diffrax would fragment the current CPU-first PyTorch workflow.

## Change
Define a common adapter contract and evaluate candidate libraries in isolated PoCs. Prioritize diffWOFOST, SALib, PCSE, and pyfao56; compare torchcrop experimentally; use PyProSAIL as an independent optical oracle. Keep torchode conditional on profiling. Other candidates remain optional reference tracks.

## Goals
- Preserve PyTorch as differentiable learning core.
- Make units, crop applicability, state mappings, uncertainty, and unsupported features explicit.
- Evaluate scientific value, numerical behavior, CPU runtime, RAM, license, and installation footprint.
- Keep optional packages optional and reproducible.

## Non-goals
No wholesale Julia/JAX migration, mass dependency installation, unvalidated physics promotion, assumption that WOFOST/LINTUL defaults represent sugarcane, or real-data training without existing authorization.
