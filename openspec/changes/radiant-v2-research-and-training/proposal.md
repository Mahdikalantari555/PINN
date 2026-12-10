# Proposal — RADIANT v2

**Status:** design and research change; implementation/training tasks are gated.  
**Primary goal:** build the strongest scientifically defensible RADIANT variant supported by the actual observations and compute budget—not the largest or most complex network.  
**Scope:** isolated research package under `scratch/experimental_wcfm/radiant/`; no production promotion.  
**Current claim ceiling:** L2 relative to held-out satellite observations; L3 field validation remains unavailable without independent Stage-3 measurements.

## Problem

RADIANT v0.1 is a useful scaffold, not an accepted model. It has a compact time-aware Transformer, a differentiable daily process, optical/SAR observation branches, event and contamination heads, and training/evaluation plumbing. However, the existing status report explicitly records R0–R4 as incomplete and R5–R6 blocked. Several design assumptions are not yet supported by local data or verified physics.

Examples requiring scientific resolution include:
- The optical latent-to-observation route depends on official sensor response functions, acquisition geometry, and a validated PROSAIL emulator; none has passed its full gate.
- The current broad-band HLS observations cannot be assumed to identify every PROSAIL biochemical/structural parameter independently.
- The current S1 token path must be shown to carry VV/VH observations into the inference encoder, not merely identify the token as S1.
- Event semantics and discontinuities need explicit signs and independent synthetic recovery; unrecorded harvest/irrigation cannot be treated as known labels.
- Water storage, runoff, drainage, irrigation and surface-water states need a complete balance and invariant tests.
- Current parameter bounds and equations are literature-initialized, not locally calibrated.
- A Transformer or a differentiable equation does not guarantee better reconstruction, forecast skill, or physical validity.

## What changes

1. Conduct an evidence-led review of each RADIANT process and observation equation; create physics dossiers before code changes.
2. Audit and repair v0.1 defects with unit, conservation, limiting-case, sensitivity, identifiability, and reference tests.
3. Redesign the model as a modular asynchronous state-space estimator: daily process propagation plus observation-time likelihood/update, with separate optical and optional SAR encoders/operators.
4. Reduce latent state and parameter dimension to what the current sensors and forcing can constrain. Treat unidentifiable quantities as fixed priors, combinations, or explicitly unavailable.
5. Compare model families and physical-integration strategies under one locked benchmark rather than assuming the Transformer is optimal.
6. Improve synthetic truth generation so it is independent, parameter-randomized, and capable of measuring state/parameter/event recovery.
7. Add a fully reproducible owner-local real-data training workflow on the verified 32-farm archive, including chunking, checkpoints, early stopping, logs, manifests, baselines, held-out evaluation, and a report.
8. Preserve all prior RADIANT v0.1 code and results; integrate through versioned configs and adapters.

## Research questions

- RQ1: Which RADIANT latent states and physical parameter combinations are identifiable from HLS L30/S30 plus verified forcing?
- RQ2: Does a mechanistic daily process improve held-out reconstruction/forecasting over a capacity-matched data-only model?
- RQ3: Does explicit observation-time assimilation outperform one-shot sequence encoding?
- RQ4: Does the S1 branch add measurable information after proper modality encoding and acquisition geometry are verified?
- RQ5: Which process terms improve robustness, and which only add unidentifiable degrees of freedom?
- RQ6: How do results change with observation density, missingness, cloud contamination, temporal horizon, and farm holdout?
- RQ7: Can the selected model run reproducibly on the owner CPU workstation within a declared RAM/time budget?

## In scope

- Research and source review for every equation used by RADIANT.
- RADIANT-only code and tests under the experimental package.
- HLS L30/S30 adapter for the current 32-farm archive.
- Stage-1 forcing only when its local manifest, provenance, coverage, units, and hash validate.
- Stage-2 Sentinel-1 only when a separate manifest verifies VV/VH, units, incidence angle, orbit handling, and spatial/temporal alignment.
- CPU-first synthetic training, model selection, and owner-local real-data self-supervised training.
- Locked temporal and spatial evaluation, uncertainty, ablations, and reproducibility artifacts.

## Out of scope

- Changing the rejected PISSM-Full G2 verdict or using RADIANT to bypass it.
- Production detector/checkpoint promotion, canonical cycle/split changes, or edits to `thesis_implementation/`.
- Any access or writes to canonical data; input archive remains read-only.
- METRIC/ETaDaily as input, loss target, tuning signal, or validation truth.
- Calling `lwir11` LST or enabling a thermal branch without a valid corrected-LST/energy-balance contract.
- Claims of measured biomass, LAI, soil water, harvest/irrigation dates, crop stress, yield, or cross-region transfer from proxy-only/self-supervised evidence.
- Training on S1 or weather simply because code fields exist; each source must be verified and enabled explicitly.

## Success definition

RADIANT v2 is successful only if:
- Physical equations have traceable evidence dossiers and pass their mathematical/software contracts.
- Latent/parameter claims are restricted to identifiable quantities.
- The selected model beats the strongest matched baseline on preregistered held-out data with uncertainty intervals, or a negative/null result is documented honestly.
- Every run is reproducible from immutable manifests.
- The real-data training tasks are actually executed on the owner's machine and their artifacts reviewed.
- No gate, claim ceiling, or data boundary is bypassed.
