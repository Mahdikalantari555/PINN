# Design — RADIANT experimental

## Decisions

1. **Isolation:** package under `scratch/experimental_wcfm/radiant/`; no imports of project external data readers unless through an explicit adapter. Keep RADIANT output/config/manifests separate from `scratch/results/gapfill/` and the synthetic crop-growth demo.
2. **Runtime:** CPU PyTorch, float32 neural states with float64 NumPy reference kernels where useful, deterministic seeds, one BLAS/torch thread by default. Chunk by pixel sequence; no all-estate daily tensor in memory.
3. **Token contract:** each valid acquisition is a dated token carrying sensor identity, reflectance/features, QA bits and source IDs. Fmask nodata is excluded; cloud/shadow pixels remain as contaminated observations. Same-day L30/S30 must be represented as distinct sensor tokens or explicitly paired, never double-counted as independent validation rows.
4. **Weather:** daily causal `Rs,Tmin,Tmax,Tmean,P,ET0,u2` with units, validity masks and provenance. No fabricated VPD. VPD is absent unless RH or vapour pressure is supplied by an approved source.
5. **Latent state:** `B,Cab,Cw,theta_root,theta_surface,f_water,R_brown`; `LAI_green` is an algebraic transform of biomass/SLA. Latent values use smooth bounded transforms; invalid/unavailable channels use masks, not zero-fill as truth.
6. **Parameter identifiability:** use informative bounded priors; diagnose parameter/product identifiability on independent twin seeds. Freeze parameters or report identified combinations when the preregistered correlation/recovery gate fails. Never claim physiological interpretation from non-identifiable latent states.
7. **Process integration:** daily Euler with documented units and substepping/configurable stability checks. Continuous process increment and discrete jumps are separate. Report residual-to-process ratio per epoch.
8. **Observation operators:** reference PROSAIL CPU implementation is optional, versioned, and used as a non-differentiable oracle to generate an emulator dataset; Torch emulator is differentiable and must satisfy SPEC error/gradient tolerances before RADIANT loss uses it. If the oracle is unavailable or tests fail, R0 blocks; no approximate reflectance formula is labelled PROSAIL. WCM is a separate differentiable SAR operator. Thermal is off by default.
9. **Inference:** compact time-aware encoder with elapsed-time encoding (S5/diagonal state-space or GRU-D fallback). Static traits, daily state, event intensities and per-token contamination are separate outputs. `causal_nowcast` and free-running `true_forecast` are distinct paths.
10. **Objectives:** masked Student-t observation likelihood, weak-constraint process residual, trait KL/prior, sparse event penalty, bounded residual penalties, and future-token forecast loss. Each term is independently switchable and logged. No METRIC-derived inputs or labels.
11. **Synthetic twin:** independent randomization of traits/weather/events/noise/missingness; it shares units and public contracts but does not import/use model forward equations to create truth. Test seeds are disjoint from train/tuning seeds.
12. **Real evaluation:** locked temporal split 2020–23 train / 2024 validation / 2025 test plus a predeclared spatial field block. A same-day optical row cannot appear in multiple splits. Current 32 farms are one contiguous estate; results are estate-scale only. Full metrics on train are disallowed except labelled diagnostics.
13. **Uncertainty/anomaly:** report posterior/predictive uncertainty and an anomaly score only. Conformal calibration uses a separate spatial/temporal calibration block; no `field_validated` status before independent Stage-3 data.
14. **Artifacts:** each command writes config, commit SHA, dirty status, source/data hashes, split manifest, environment, seed, timing, parameter count, checkpoint/report paths, and validation status. Real data stay read-only and outputs remain git-ignored.

## Dependency graph

```text
HLS/S1 acquisition tokens + QA + scene provenance       causal daily weather
                     │                                             │
                     ├─ solar geometry / sensor SRF                ├─ GDD, APAR forcing
                     ├─ PROSAIL reference → optical emulator        ├─ temperature / water forcing
                     ├─ WCM(VV,VH,incidence)                        └─ daily process graph
                     └─ optional TOA-BT observation (thermal off)              │
                                 │                                             ▼
                         encoder over irregular tokens ──> static traits φ + initial state + event/contamination posteriors
                                                                            │
                                             daily differentiable process + discrete state jumps
                                                                            │
                                     optical/SAR/optional thermal observation operators
                                                                            │
                       masked observation likelihood + dynamics + KL + sparsity + forecast objectives
                                                                            │
                 twin identifiability gates → smoke → owner-run training → locked real-data evaluation
```

## Failure policy
Missing provenance, unsupported bands/units, missing causal weather, invalid split, metric/ETaDaily column, cloud scenes absent for cloud-real claims, invalid incidence angle for WCM, or unmet emulator gate cause an explicit `BLOCKED` status. Optional branches may be disabled only in a declared ablation/config; no silent substitution.
