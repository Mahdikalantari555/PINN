# CPGNet: Crop-Agnostic Physics-Guided Growth Modeling and Anomaly Detection

- Status: model core and synthetic harness implemented; candidate physics kernel is not approved for MPC training; real-data integration/validation remain open.
- Decision: dual output (latent phenology + growth anomaly); hybrid physics/data-driven learning.
- Target branch: `research/cpgnet-crop-agnostic-pinn`
- Scope: a new research track. Do not replace or alter the existing A1/A2, WISE, RADIANT, or PISSM paths.

## 1. Motivation and research question

Can a compact, crop-identity-free temporal state-space model infer vegetation development from irregular multi-sensor observations, while using defensible process knowledge to constrain state evolution and detect deviations from expected growth?

The model must not require an externally extracted growth-cycle boundary as an input. It may infer continuous phenological state internally. This is **cycle-independent**, not an assumption that phenology is irrelevant.

The initial MPC archive (32 KSC farms, 2020–2025 HLS L30/S30, Sentinel-1 and weather) is suitable for software integration and within-domain diagnostics. It does not establish cross-crop generalization. Crop-agnostic behavior must remain a hypothesis until evaluated on independently identified, genuinely different crop domains.

## 2. Proposed architecture

### 2.1 Data path

1. Sensor-specific observations and quality metadata: HLS optical bands/indices, Sentinel-1 features, weather forcings.
2. A sensor-aware observation encoder that respects masks, per-sensor uncertainty, acquisition gaps and sensor identity.
3. An interval-aware latent state transition that propagates state over the actual elapsed time between observations.
4. A differentiable, replaceable process-model interface. Physical kernels are enabled only after their evidence dossiers pass review.
5. Observation update / reconstruction heads and two task heads:
   - continuous latent phenological representation and optional transition descriptors;
   - uncertainty-aware growth-anomaly score from predictive innovations and physical/dynamical residuals.

No crop name, fixed calendar, precomputed cycle anchor, or future observation may be required by the primary inference path.

### 2.2 Latent state (initial hypotheses, not established physical quantities)

Let (z_t = [b_t, v_t, \phi_t, q_t]), where:

- (b_t): bounded latent vegetation-development / biomass-related proxy. It is **not biomass in physical units** without independent calibration.
- (v_t): local rate of change of the latent vegetation state.
- \(\phi_t\): continuous latent phenological coordinate / development state; it is not forced into one monotonic annual cycle.
- (q_t): environmental-response / unresolved-process representation. It must not be labelled soil-water status or a measured water-stress variable.

Identifiability is a central risk: these states may be confounded with sensor, canopy structure, management and weather. The implementation must test identifiability and may reduce, reparameterize or remove states that cannot be recovered.

### 2.3 Temporal dynamics

Use a small interval-aware GRU/state-space baseline first. The transition receives elapsed time and forcing summaries and produces a prior state distribution (mean and uncertainty). Sparse satellite acquisitions are observation updates, not the physical integration clock.

Do not introduce a neural ODE, Mamba or Transformer in the first implementation. Consider continuous-time integration only if irregular-cadence experiments demonstrate a measurable need and the numerical formulation is specified.

### 2.4 Physics interface and RUE candidate

A candidate growth-process relation for research is:

\[
\Delta B_t = RUE_t\, APAR_t\, f_T(T_t)\, f_W(W_t) - S_t.
\]

This equation is **not approved for implementation as written**. Before use, the team must resolve:
- state units and time interval (including whether the latent state can be related to biomass);
- APAR/fAPAR derivation and the limitations of using vegetation indices as proxies;
- RUE units, domain, priors and identifiability;
- temperature response source, units and validity domain;
- water limitation: direct soil/plant water observations are absent from the current archive, so a learned (q_t) cannot be presented as measured (W_t) or true water stress;
- senescence, harvest, cutting, disturbance and regrowth as explicit sinks/events rather than a blanket non-negative-growth constraint.

The first physics kernel may be a restricted radiation/temperature growth component only if a Research/physics_registry dossier documents authoritative sources, dimensional derivation, inputs, validity domain, uncertainty, identifiability and falsification tests. If inputs are unavailable or unidentifiable, the kernel must be disabled or the model must fall back to a clearly labelled empirical prior; never silently invent constants or proxies.

## 3. Observation and objective design

The model should predict a distribution for each available observation at its acquisition time, conditioned only on information available up to that time for causal scoring. Missing/cloudy observations contribute no observation likelihood; masks and quality weights must be explicit.

The candidate objective is:

\[
\mathcal{L}=\lambda_{obs}\mathcal{L}_{obs}
+\lambda_{phys}\mathcal{L}_{phys}
+\lambda_{dyn}\mathcal{L}_{dyn}
+\lambda_{phen}\mathcal{L}_{phen}
+\lambda_{reg}\mathcal{L}_{reg}.
\]

This is a loss decomposition, not a licence to add arbitrary penalties:
- Observation: uncertainty-aware likelihood over valid sensor observations; avoid treating correlated indices as independent evidence.
- Physics: residual of an approved process kernel only.
- Dynamics: interval-aware transition consistency and calibrated uncertainty.
- Phenology: weak regularization against implausible rapid state oscillations, without forcing one cycle, fixed stages, monotonicity or crop-specific calendars.
- Regularization: complexity and parameter constraints justified by identifiability and synthetic recovery.

Weights must be selected using training/validation data only, with sensitivity analysis and ablations. No held-out-year tuning.

## 4. Phenology representation

The primary representation is continuous and crop-identity-free. Growth, plateau, decline, harvest-like discontinuities and regrowth should emerge from state trajectories and their derivatives / transition uncertainty. Discrete labels are optional downstream interpretations, not mandatory model classes.

A cycle-free comparator has no phenology head or explicit cycle input. A cycle-aware model has a learned latent phenology representation. A cycle-dependent comparator may consume externally derived anchors only as a controlled benchmark, never as the required production input.

## 5. Anomaly definition

The primary causal anomaly signal should combine standardized predictive innovation with approved process/dynamics residuals and predictive uncertainty. Keep signed residuals and component scores for auditability. Do not equate a large residual with a specific stressor or causal diagnosis.

The score must distinguish:
- observation outliers / sensor artifacts;
- unexplained growth-state deviations;
- expected management events such as harvest where independently recognizable;
- uncertainty caused by sparse or poor-quality observations.

Spatial context is deferred to a second phase so that temporal and physical contributions can be isolated first.

## 6. Research and implementation stages

### M1 — Scientific specification and evidence registry (G0)
- Define system boundary, temporal/spatial scale, observed/forcing/latent/derived/unavailable variables.
- Research APAR/fAPAR, RUE, temperature response and relevant observation operators from primary sources and independent validation/manuals.
- Create one dossier per physical kernel in `Research/physics_registry/`.
- Perform dimensional analysis, identifiability review, data compatibility and claim-boundary review.
- Independent scientific review must approve or reject each kernel before code implementation.

### M2 — Independent synthetic laboratory (G0)
- Build an independent simulator (not reusing the model equations/code as the sole source of truth).
- Generate controlled growth, variable cycle lengths, multiple cycles, regrowth, harvest/cutting, environmental limitation, observation noise, sensor offsets, irregular cadence, cloud gaps and missing weather.
- Include non-crop vegetation / evergreen-like and weak-seasonality counterexamples where feasible.
- Test latent-state recovery, event timing, uncertainty calibration and anomaly detection across held-out simulator mechanisms and parameter ranges.
- Prevent inverse crime: generator and learner must not share identical parameterization and implementation.

### M3 — Minimal CPGNet core (only after M1 review)
- Implement sensor-aware masked observation encoding, interval-aware state transition, uncertainty head, phenology head and anomaly head.
- Implement only physics kernels with reviewed dossiers.
- Keep a data-only / physics-disabled mode and deterministic CPU tests.
- Add shape, unit, mask, gradient, numerical stability, causal-prefix and missing-modality tests.

### M4 — Controlled benchmark
Compare under identical splits and budgets:
1. data-only cycle-free state-space baseline;
2. hybrid cycle-free model;
3. hybrid cycle-aware model;
4. cycle-dependent comparator using external anchors;
5. existing empirical A1/A2 baselines where comparable.

Ablate physics, weather, SAR, phenology head and uncertainty separately. Report parameter count, CPU/RAM, convergence, sensitivity to loss weights and multiple random seeds.

### M5 — MPC diagnostic evaluation (G1 authorization required)
- Use the existing read-only archive contracts and never commit owner data or generated run outputs.
- Keep 2025 sealed as the final temporal holdout; fit scalers, thresholds and parameters on training years only.
- Report per-farm and per-pixel coverage, sensor/cadence strata, calibration, failure cases and event diagnostics.
- Compare to baselines without claiming stress accuracy or operational early warning.
- Archive acceptance remains NOT_EVALUATED until an explicit owner/scientific review.

### M6 — External crop-domain transfer (future)
Requires independent data with verified crop identities and suitable labels or expert-reviewed evidence. Use leave-one-crop-domain-out evaluation. Until then, describe the method as crop-identity-free / crop-agnostic by design, not proven crop-universal.

## 7. Evaluation protocol

Synthetic:
- anomaly AUPRC, recall at fixed false-positive rate, detection delay;
- phenology-state recovery and transition/event F1;
- uncertainty coverage/calibration;
- parameter/state recovery and physical constraint violations.

Real archive:
- temporal and farm-held-out predictive skill;
- predictive innovation calibration and stability;
- anomaly ranking stability under sensor/cadence/missingness strata;
- expert review and independent event evidence where available;
- CPU time, peak RAM, parameter count.

Reconstruction loss or a small physics residual alone is not evidence of anomaly skill or physical validity.

## 8. Scientific and operational guardrails

- Maintain the repository's current L2 claim ceiling and G0–G3 gates. This proposal does not authorize G2 promotion, G3 deployment, causal water/salinity attribution or replacement of existing approved paths.
- Follow `skills/physics-research-first/SKILL.md` and `skills/physics-integrity-audit/SKILL.md`.
- Candidate process-kernel code may exist only as an explicitly labelled research/synthetic scaffold with a registry dossier; it must not be enabled for real-data training until independent scientific review, dimensional validation and archive-specific forcing approval are complete.
- Do not tune on 2025 or use future observations for causal scores.
- Keep model code, data contracts and research baselines modular; do not alter A1/A2, WISE, RADIANT or PISSM in this change.
- Do not call the latent state biomass, crop stage, water status or stress cause unless independently calibrated/validated.

## 9. Implementation status\n\nThe CPGNet model core, synthetic generator, four architecture modes, CPU tests and candidate RUE/APAR kernel are implemented under `cpgnet/`. See `Research/44_CPGNet_Implementation_Report.md`, `Research/physics_registry/cpgnet_rue_apar_candidate.md`, and `tasks.md`. The anomaly head now scores prequential innovations from the prior state before assimilating the current observation. The candidate physical kernel requires explicit units/configuration and remains disabled for production until scientific review.\n\n## 10. Acceptance criteria for this proposal

This proposal is ready to move into implementation only when:
1. M1 dossiers and independent review resolve the chosen physical kernel(s), units and data compatibility.
2. M2 synthetic tests demonstrate recovery under an independent generator and expose known non-identifiability/failure cases.
3. A documented benchmark/split protocol preserves the 2025 holdout and current claim ceiling.
4. A minimal CPU-friendly model has deterministic tests for masks, irregular time gaps, causal-prefix invariance, missing modalities and numerical stability.
5. Physics-integrity audit and independent auditor pass before any training or scientific report.

Until these gates pass, CPGNet is a research proposal, not an implemented or validated model.
