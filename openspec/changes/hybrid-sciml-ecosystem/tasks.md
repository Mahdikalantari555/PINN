# Tasks — Hybrid Scientific Computing Ecosystem

## Phase 0 — Evidence
- [ ] 0.1 Inspect source, tests, releases, license, and official docs for each candidate.
- [ ] 0.2 Record crop/process applicability and unsupported features.
- [ ] 0.3 Define common units/state/forcing contracts without changing equations.
- [ ] 0.4 Confirm CPU compatibility and optional-dependency strategy.

## Phase 1 — Differentiable engines
- [ ] 1.1 Evaluate diffWOFOST and sugarcane applicability.
- [ ] 1.2 Build deterministic adapter fixture and output mapping.
- [ ] 1.3 Check gradients and parameter recovery on disjoint draws.
- [ ] 1.4 Evaluate torchcrop under the same protocol if review passes.
- [ ] 1.5 Record CPU time, RAM, package footprint, and limitations.

## Phase 2 — References and sensitivity
- [ ] 2.1 Evaluate PCSE reference cases.
- [ ] 2.2 Evaluate pyfao56 water-balance cases.
- [ ] 2.3 Evaluate AquaCrop-OSPy only where its scope fits.
- [ ] 2.4 Add SALib Morris screening and selected Sobol analysis.
- [ ] 2.5 Pair sensitivity with profile/Jacobian/parameter-recovery diagnostics.

## Phase 3 — Solver and observation
- [ ] 3.1 Benchmark current integration before torchode.
- [ ] 3.2 Compare solver accuracy, gradients, runtime, and RAM.
- [ ] 3.3 Generate PyProSAIL oracle cases with documented HLS SRF convolution.
- [ ] 3.4 Keep emulator disabled until error, gradient, and identifiability gates pass.
- [ ] 3.5 Defer SCOPE/Py6S/SciML/Diffrax until needed.

## Phase 4 — Decision
- [ ] 4.1 Publish reproducible PoC report, including null results.
- [ ] 4.2 Adopt only packages passing scientific/software/license/CPU criteria.
- [ ] 4.3 Record rejected candidates and reasons.
