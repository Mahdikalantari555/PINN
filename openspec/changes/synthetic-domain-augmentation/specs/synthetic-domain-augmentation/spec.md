# Capability: Synthetic Domain Robustness

## Requirement: Independent truth
Synthetic truth generation SHALL remain independent of the candidate model/process/observation implementation.

## Requirement: Domain coverage
The benchmark SHALL record parameter, weather, event, sensor, acquisition, and missingness domains and provide disjoint train/validation/test draws.

## Requirement: Transform semantics
Each augmentation SHALL declare whether it preserves latent state, labels, temporal semantics, and spatial alignment.

## Requirement: Physical coherence
Augmentation SHALL NOT independently alter variables whose physical/temporal relationship must be preserved, including weather and acquisition timelines.

## Requirement: Training isolation
Augmentation distributions SHALL be fitted only on training data. Validation/test data SHALL remain locked.

## Requirement: Sim-to-real acceptance
Synthetic pretraining SHALL be compared against real-only training on identical real held-out rows. Synthetic-only scores SHALL NOT be presented as real-world validation.

## Requirement: Claim boundary
Synthetic performance SHALL NOT be described as measured stress, biomass, LAI, soil water, or geographic transfer.
