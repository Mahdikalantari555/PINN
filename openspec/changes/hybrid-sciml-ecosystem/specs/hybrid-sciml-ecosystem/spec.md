# Capability: Hybrid Scientific Ecosystem

## Requirement: Optional isolation
External scientific packages SHALL remain outside mandatory core dependencies.

## Requirement: Explicit contracts
Each adapter SHALL declare units, state/parameter mapping, crop/process validity, forcing, numerical method, and unsupported features.

## Requirement: Independent references
The system SHALL compare against independent models without treating simulated outputs as measured truth.

## Requirement: Differentiability checks
Differentiable adapters SHALL pass gradient checks and independent parameter-recovery tests before their gradients are used for training.

## Requirement: Sensitivity vs identifiability
Sensitivity SHALL be reported separately from identifiability; sensitivity indices alone SHALL NOT establish identifiability.

## Requirement: CPU acceptance
Adopted adapters SHALL report CPU runtime, peak memory, dependency footprint, and deterministic test results.
