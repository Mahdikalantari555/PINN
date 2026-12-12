# CPGNet implementation tasks

## M1 — Scientific specification and physics registry
- [x] Record system boundary, latent-state semantics and claim limits.
- [x] Create candidate RUE/APAR dossier with sources, units checklist and falsification tests.
- [ ] Independently review APAR/fAPAR operator for the MPC HLS archive.
- [ ] Approve a temperature-response function and validity domain.
- [ ] Establish defensible RUE bounds and proxy calibration from independent evidence.
- [ ] Complete independent scientific review; until then the kernel is not approved for real-data training.

## M2 — Synthetic laboratory
- [x] Build an independent NumPy generator separate from the PyTorch learner.
- [x] Simulate irregular intervals, observation gaps, missing weather, sensor offsets, harvest-like events, regrowth and synthetic growth anomalies.
- [x] Test deterministic generation, masks, finite outputs and causal-prefix invariance.
- [ ] Add parameter-recovery and uncertainty-coverage experiments across held-out simulator mechanisms.
- [ ] Expand event catalogue (cutting, harvest, dormancy, evergreen/weak seasonality) and test event-vs-anomaly separation.

## M3 — Model core
- [x] Sensor-aware masked encoder and interval-aware GRU transition.\n- [x] Read-only HLS L30/S30 Zarr group extractor with QA masks, ROI pixel chunk selection and same-day fusion.\n- [x] Sentinel-1 RTC linear Gamma-nought VV/VH array adapter with explicit metadata contract, quality masking and dB/ratio features.\n- [x] Array-level HLS/S1 chunk adapter with same-day fusion semantics and single application of interval forcing.
- [x] Latent state proxies, phenology head and anomaly ranking output.
- [x] Candidate differentiable process kernel with explicit units and no silent physical defaults.
- [x] Data-only and cycle-free / cycle-aware / cycle-dependent comparator modes.
- [x] CPU unit tests for shapes, masks, gradients, missing forcings, irregular intervals and causal prefix.
- [x] Static physics audit and C1–C5 runtime contract in CI (run 48879644353: 0 findings; 19 tests passed).\n- [ ] Independent read-only physics-auditor review and scientific approval.

## M4 — Benchmark
- [x] Four-way synthetic comparison and five-seed exploratory report.
- [ ] More seeds and confidence intervals / paired comparisons.
- [ ] Ablate weather, SAR, process residual, phenology head, uncertainty and loss weights.
- [ ] Compare against existing A1/A2 baselines under a shared split protocol.

## M5 — MPC archive adapter and evaluation
- [ ] Add path/ROI orchestration, Stage-1 weather manifest loader and Sentinel-1 RTC file reader; run the full read-only adapter on the owner's actual archive.
- [ ] Verify units, quality masks, time alignment and missing modality handling on real archive.
- [ ] Keep 2025 sealed; fit all preprocessing and thresholds on training/validation years only.
- [ ] Run diagnostic evaluation after explicit G1 authorization.
- [ ] Archive acceptance and scientific claim review.

## M6 — Cross-crop transfer
- [ ] Acquire independent crop domains with verified crop identity and suitable ground truth / expert evidence.
- [ ] Leave-one-crop-domain-out evaluation. No crop-universal claim before this gate.
