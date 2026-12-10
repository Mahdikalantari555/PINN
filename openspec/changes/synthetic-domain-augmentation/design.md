# Design — Synthetic Domain Randomization and Augmentation

## Three distinct layers
1. **Observation augmentation:** noise, contamination, QA/missingness, acquisition dropout; latent state is fixed.
2. **Representation augmentation:** alternate spatial/temporal views for self-supervised learning.
3. **Process/domain randomization:** new coherent crop, soil, weather, management, sensor, and observation worlds.

Each transform declares target-preservation semantics, masks, seed, parameter distribution, and valid domain.

## Simulator expansion
- Multi-year/multi-cycle trajectories; variable planting/harvest, senescence, ratoon/regrowth and partial removal only when agronomically supported.
- Correlated weather regimes and extremes, not independent daily noise.
- Sourced crop/soil/initial-state/management distributions.
- Independent HLS L30/S30 observation operators; S1 only after validated forward model.
- Sensor response, spatial resolution/mixed pixels, geometry, atmospheric residuals, reflectance scaling, empirical revisit gaps, cloud/shadow and QA errors.
- Multiple process formulations or discrepancy families to reduce single-simulator bias.

## Safe first augmentation
- Synchronized flips/right-angle rotations across bands, masks, QA, and targets.
- Spatial crops/windows with farm/block identity retained.
- Empirically calibrated noise, cloud/shadow contamination, acquisition and sensor dropout.
- Masked-band/token, temporal-block, and leave-one-sensor-out objectives.
- Timestamp jitter only within documented acquisition tolerance.

## Experimental augmentation
- Sat-SlideMix and Sat-CutMix using one shared spatial mask across aligned dates/modalities. CutMix is not label-preserving for every target.
- Sat-Trivial-style constrained policies.
- Phenology-aware time warping only when weather/management are transformed coherently; disable for calendar-time forecasting.
- Cross-sensor perturbation only from documented response/calibration/geometry/noise distributions.

## Avoid by default
Generic color jitter or arbitrary independent band scaling; temporal shuffling; independent weather/satellite timeline shifts; mixing dates/sensors without metadata; generator-only variables as inference features.

## Sim-to-real protocol
Split real data first; augmentation fits only training. Use disjoint synthetic parameter/weather/event domains. Test state/event/parameter recovery. Compare real-only, synthetic-only, synthetic-pretrain + real-finetune, and mixed training on identical real held-out rows. Ablate augmentation families separately. Report temporal, within-estate spatial, sensor, cloud/missingness, and phenology slices. 32 farms in one contiguous estate do not establish geographic transfer.

## Acceptance
Adopt only if preregistered real held-out skill, robustness, or data-efficiency improves without unacceptable calibration/subgroup regression. More synthetic samples or higher synthetic test scores alone are insufficient.
