# Design — Hybrid Scientific Computing Ecosystem

## Architecture
```text
Python orchestration → typed states/forcing/units
  ├─ PyTorch PHY + diffWOFOST (first PoC) + torchcrop? (experimental)
  ├─ PCSE / pyfao56 / AquaCrop-OSPy (independent references)
  └─ PyProSAIL / SCOPE / 6S (observation oracles)
                 ↓
        matched evaluation harness
```

The local physics engine remains the canonical PINN-specific interface. External packages are isolated behind adapters; similarly named state variables are not presumed equivalent.

## Candidate matrix

| Candidate | Role | Priority | Gate |
|---|---|---:|---|
| diffWOFOST | Differentiable WOFOST | P0 | source/tests, sugarcane suitability, state mapping, gradients, CPU |
| SALib | Global sensitivity | P0 | sourced ranges; pair with identifiability |
| PCSE | Crop-process reference | P1 | configuration and forcing validation |
| pyfao56 | FAO-56 water-balance reference | P1 | matched water-balance cases |
| torchcrop | Differentiable LINTUL-5 | P2 | maturity, tests, license, crop fit |
| torchode | Adaptive PyTorch ODE solver | P2 | only if integration bottleneck or stability need is measured |
| PyProSAIL | Optical oracle | P2 | HLS SRF convolution and identifiability |
| AquaCrop-OSPy | Crop-water reference | P3 | document missing crop/stress features |
| SCOPE/Py6S/SciML/Diffrax | advanced references | P3 | concrete experiment required |

## Adapter contract
Declare package/version/license/source; process and crop domain; states/parameters/units/bounds; forcing and provenance; outputs and truth status; numerical method; uncertainty; unsupported features; deterministic fixtures.

## PoC
Inspect official docs/source/tests/license → deterministic fixture → reference comparison → gradient/parameter recovery for differentiable candidates → CPU/RAM benchmark → adapter mapping → adoption decision. Core imports must not require optional dependencies. Fail closed on missing inputs and incompatible units.

## Acceptance
A candidate is not integrated merely because it is differentiable or popular. It must pass scientific and software contracts and provide measurable value.
