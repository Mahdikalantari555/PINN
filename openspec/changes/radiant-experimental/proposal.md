# RADIANT experimental implementation

**Status:** authorized for isolated research implementation by the owner request in this session; not admitted as the thesis core and not production code.  
**Claim ceiling:** design/software tests until synthetic twin acceptance; real-data reconstruction/stability only after owner-run R5; no field-stress/yield claim without independent Stage-3 labels.  
**Source spec:** `scratch/experimental_wcfm/SPEC_RADIANT.md` v0.1, read together with `PROPOSAL_RADIANT.md`, repository `AGENTS.md`, and `Research/39_Physics_Engine_Audit_Architecture_And_Plan.md`.

## Why
The current repository has useful but separate process kernels, temporal models and experiments. RADIANT is a proposed amortized state estimator with latent traits, process dynamics, sensor observation operators, event/contamination inference and self-supervised objectives. It must remain isolated under `scratch/experimental_wcfm/radiant/`, build on the new modular physics-engine contracts where compatible, and not rewrite established real-data experiments before their inputs and results can be reproduced.

## What changes
- Add a versioned config and a fail-closed token/data contract for irregular HLS/S1 observations and daily weather.
- Implement differentiable daily state dynamics, optical emulator interface (reference PROSAIL), Water Cloud Model, optional thermal branch, latent event/contamination heads, compact time-aware encoder, observation likelihoods, masking, model assembly, trainer, evaluation, anomaly calibration, outputs and manifests.
- Add a fully independent synthetic twin for identifiability and code smoke tests; synthetic metrics remain separate from real-data metrics.
- Add command-line `validate-config`, `make-twin`, `smoke`, `fit-emulator`, `train-twin`, `evaluate-real`, and `report` commands.
- Use explicit CPU budgets, seeds, data hashes and split manifests. Long/full training remains owner-run.

## Non-goals / safety boundary
- No modification of `train_real_pinn.py`, `pissm_full.py`, baseline result artifacts, canonical `cycles/`, real archive or `thesis_implementation/`.
- No data download. Cloudy-scene and cross-crop data remain optional absent inputs until separately supplied with provenance.
- METRIC/ETaDaily is prohibited in all RADIANT loaders, losses, tuning and validation. No LST claim from `lwir11`; thermal branch is disabled unless a valid documented input contract is supplied.
- No causal stress, biomass, LAI, soil-water, crop-type, yield or field-validated output claims from proxy-only or synthetic evidence.
- No full-size emulator training or long model training by the agent. Only deterministic unit and bounded smoke tests are run here.

## Prerequisites and current blockers
The current checkout lacks the owner's HLS zarr, weather tensors, S1 arrays and cloudy scenes. R5 real-data execution cannot pass its provenance gate until these are mounted. RADIANT's numeric training/kill thresholds and the thesis-vs-experimental promotion decision are still owner-controlled. The code will expose these as explicit config fields and fail closed for locked evaluation when they are unset; the owner request authorizes implementing the experimental software, not changing the claim ceiling or fetching new data.
