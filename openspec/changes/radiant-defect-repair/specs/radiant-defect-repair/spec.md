# Capability: RADIANT Scientific Integrity

## Requirement: State semantics
Every state SHALL have one declared meaning, unit, bounds, temporal support, and transition equation.

## Requirement: Event transitions
Planting, harvest, partial removal, irrigation, flooding, and unknown events SHALL have distinct documented semantics and signed effects. Modeled live-biomass/residue transfers SHALL be accounted for.

## Requirement: Causal forecast
Forecast outputs SHALL depend only on observations and forcing available at the declared origin. Future reanalysis and later satellite acquisitions SHALL NOT enter the forecast path.

## Requirement: Process closure
The objective SHALL distinguish process-transition closure, conservation closure, and residual regularization. Residual magnitude alone SHALL NOT be called dynamics or conservation loss.

## Requirement: Ordered parameters
Physical ordering constraints such as wilting point below field capacity SHALL be enforced by construction.

## Requirement: Modality consumption
A modality SHALL count as fused only when its actual values and validity/geometry metadata are consumed by a modality-specific or justified shared encoder.

## Requirement: Independent review
Training or metric reporting SHALL be blocked while a HIGH integrity finding remains open or independent review is not READY TO TRAIN.
