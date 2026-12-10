# Tasks — Synthetic Domain Randomization and Augmentation

## Phase 0 — Audit
- [ ] 0.1 Inventory simulator equations, observation transforms, weather, events, masks, and sensor metadata.
- [ ] 0.2 Compare synthetic and real observation/acquisition distributions without tuning on locked test data.
- [ ] 0.3 Define recovery metrics and simulator validity boundaries.

## Phase 1 — Simulator
- [ ] 1.1 Add disjoint parameter/weather/management domains.
- [ ] 1.2 Add multi-cycle and event diversity from sourced agronomic assumptions.
- [ ] 1.3 Add HLS sensor-specific observation operators and QA/missingness distributions.
- [ ] 1.4 Keep SAR simulation disabled until its forward model and inputs are validated.
- [ ] 1.5 Add independent simulator-family/structural-discrepancy tests.

## Phase 2 — Augmentation
- [ ] 2.1 Implement synchronized geometric transforms.
- [ ] 2.2 Implement empirical noise, cloud/shadow, temporal and sensor dropout.
- [ ] 2.3 Implement Sat-SlideMix/CutMix as opt-in experiments with target semantics.
- [ ] 2.4 Implement constrained phenology-aware warping only for compatible tasks.
- [ ] 2.5 Add deterministic seeds and transform provenance.

## Phase 3 — Evaluation
- [ ] 3.1 Freeze real splits before fitting augmentation distributions.
- [ ] 3.2 Compare real-only, synthetic-only, pretrain+fine-tune, and mixed training.
- [ ] 3.3 Ablate each augmentation family under matched budgets/seeds.
- [ ] 3.4 Report skill, calibration, subgroup robustness, data efficiency, runtime and RAM.
- [ ] 3.5 Document negative/null outcomes.
