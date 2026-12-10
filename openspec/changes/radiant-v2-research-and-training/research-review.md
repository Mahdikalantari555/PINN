# RADIANT v2 — Literature Review and Model-Selection Rationale

**Review date:** 2026-12-10  
**Status:** targeted architecture review, not a systematic review. Sources below were opened/inspected; equation-specific implementation still requires primary manuals/papers and physics dossiers.

## 1. Evidence from recent literature

### 1.1 Hybrid crop prediction: integration must be explicit and benchmarked

Li and Hu (2026) reviewed 143 studies on integrating scientific knowledge and machine learning for crop prediction. They distinguish hybrid coupling (cascade, surrogate, transfer, residual) from knowledge-guided ML (architecture/loss). Their review notes that fewer than one quarter of studies benchmarked integrated approaches against physical and/or pure-ML baselines. This supports a controlled factorial benchmark rather than an assumed benefit from adding a physics loss.

- Li, J., & Hu, Q. (2026). *Beyond data-driven: Integrating scientific knowledge and machine learning for crop prediction*. European Journal of Agronomy, 180, 128261. https://doi.org/10.1016/j.eja.2026.128261

### 1.2 Remote-sensing/crop-model assimilation: asynchronous observation handling is central

Huang et al. (2024) review Bayesian data-assimilation methods for combining remote-sensing observations with crop growth models. Their framing supports separating process prediction from observation updates and selecting assimilation methods according to observation cadence, uncertainty, and application. RADIANT should therefore not treat irregular satellite acquisitions as if they were daily measurements.

- Huang, J., Song, J., Huang, H., Zhuo, W., Niu, Q., Wu, S., Ma, H., & Liang, S. (2024). *Progress and perspectives in data assimilation algorithms for remote sensing and crop growth model*. Science of Remote Sensing, 10, 100146. https://doi.org/10.1016/j.srs.2024.100146

### 1.3 PROSAIL inversion: more parameters do not imply more information

Arpa et al. (2026) analyze PROSAIL inversion landscapes and show how spectral noise and mixing can shift parameter retrieval, with plateau-like regions contributing to practical instability. Their discussion recommends data-centric information complementarity rather than relying only on optimizer/model changes. For RADIANT, HLS broad-band reflectance must not be treated as enough to freely estimate a large vector of leaf/canopy parameters. Use sensitivity/profile diagnostics, informative priors, low-dimensional parameterization, and report only identifiable combinations.

- Arpa, L., van Bodegom, P. M., Hoos, H. H., & Baratchi, M. (2026). *Characterising the ill-posedness of PROSAIL inversion for biophysical parameter retrieval*. European Journal of Remote Sensing, 59(1). https://doi.org/10.1080/22797254.2026.2632518

### 1.4 Crop-model integration: model selection and validation matter more than model size

Mgana et al. (2026) discuss crop growth model integration, calibration, sensitivity, uncertainty, and data integration. This reinforces an incremental process model with explicit calibration and uncertainty rather than a single highly parameterized network.

- Mgana, A. S., Huo, A., Zhao, Y., Joshi, P. R., & Firaouni, A. (2026). *Advancing crop growth modeling: Challenges, model integration, and pathways for improved decision support*. Ecological Modelling, 512, 111415. https://doi.org/10.1016/j.ecolmodel.2025.111415

## 2. Internal evidence that must constrain the design

Read together with:
- `AGENTS.md` — staged data contract, G0–G3 rules, CPU budget, claim ceiling, and Physics Integrity Gate.
- `ARCHITECTURE.md` — component inventory and defect register.
- `openspec/changes/radiant-experimental/implementation-status.md` — v0.1 gate status.
- `Research/34_Physics_Integrity_Fix_Plan.md` — prior physics implementation failure modes.
- `Research/35_Validation_Ladder_Rebuilt_FA.md` — L1/L2/L3 claim definitions.
- `Research/39_Physics_Engine_Audit_Architecture_And_Plan.md` — reusable process-kernel audit.
- `skills/physics-research-first/SKILL.md` — mandatory evidence dossier.

The v0.1 code is a scaffold. Eleven software tests, compile checks, or a one-epoch plumbing smoke do not establish physical correctness, parameter recovery, or real-data performance.

## 3. Architecture decision

**Preferred candidate to test:** a low-dimensional, hierarchical, asynchronous process state-space model with:
1. A small daily mechanistic process core (radiation interception, RUE-like biomass increment, temperature response, senescence; water balance only when required forcing and assumptions are validated).
2. Separate observation-time likelihoods/operators for HLS L30 and HLS S30. A validated optical RTM/emulator is one candidate, not an unconditional dependency for all data-only baselines.
3. A separate optional S1 branch, enabled only after Stage-2 provenance and geometry validation, with explicit VV/VH features entering the encoder and a separately tested WCM observation likelihood.
4. A compact temporal encoder (GRU-D/GRU, TCN/SSM, and small Transformer candidates) that infers initial state/low-dimensional parameters and optionally proposes observation updates.
5. A bounded, low-capacity discrepancy term, with a no-residual ablation and residual-to-process diagnostics.
6. Sparse event/jump inference kept separate from smooth daily process dynamics. Unknown events remain unknown; semantic event names are not field labels.
7. Explicit filtering (causal nowcast), smoothing (retrospective reconstruction), and free-running forecasting interfaces.

This is a research candidate, not a predetermined winner. The model family must be selected by the same data splits, target rows, compute budget, and baselines.

## 4. Why not a giant Transformer or unconstrained 15-parameter inversion?

- The archive has a limited number of farms and irregular acquisitions; model capacity should be justified by ablation and data-efficiency curves.
- HLS broadband observations provide fewer independent spectral constraints than a high-dimensional PROSAIL parameter vector. Fitting every leaf biochemical and structural parameter is not justified without identifiability evidence.
- A pooled sequence embedding used for all daily events may blur event timing. Event timing needs local temporal evidence and synthetic recovery tests.
- A token tagged as S1 but containing no VV/VH signal is not sensor fusion. Each modality needs a real observation path.
- A residual network can erase the process model unless its magnitude and contribution are bounded, logged, and ablated.
- Future weather from reanalysis is not a forecast issued at the forecast origin. Forecast tasks need weather forecast products with issue-time provenance; otherwise call the task a forcing-conditioned reconstruction/proxy, not an operational forecast.

## 5. Required benchmark arms

At minimum compare under identical masks/splits:
- Persistence and calendar interpolation.
- Small data-only MLP/GRU baseline.
- GRU-D or TCN/SSM sequence baseline.
- Small Transformer baseline.
- Process-only simulator/observation model where a valid observation operator exists.
- Data-only encoder + learned observation head.
- Physics as features/priors only.
- Physics in objective only.
- Hybrid differentiable process + learned inference.
- Full RADIANT v2 with optional modality branches.

The goal is to estimate the incremental contribution of each physical component, not merely rank model families.

## 6. Research hypotheses and falsification

| Hypothesis | Expected evidence | Falsification / negative result |
|---|---|---|
| H1: process dynamics improve gap reconstruction | lower held-out error and better uncertainty/calibration than matched data-only model | no paired improvement or worse subgroup errors |
| H2: observation-time update helps irregular cadence | improved held-out likelihood/forecast skill as missingness increases | no gain over one-shot encoder |
| H3: S1 adds independent information | paired improvement with S1 branch, same rows/splits, valid geometry | no gain, unstable gain, or no incremental signal |
| H4: physical constraints improve sample efficiency | better learning curves at 10/25/50/100% training data | no improvement or worse calibration |
| H5: learned event jumps recover disturbances | independent twin event timing/size recovery without harvest false positives | event head confuses cloud/noise with physical jumps |
| H6: latent parameters are recoverable | low profile correlation and stable parameter recovery on unseen twin draws | confounding or seed-dependent posterior; freeze/reparameterize |

## 7. Interpretation

A successful real-data self-supervised run can support claims about reconstruction of withheld satellite observations and internal consistency on the held-out protocol. It cannot, without independent field measurements, validate absolute biomass, LAI, root-zone moisture, harvest/irrigation events, crop stress, or yield. A strong held-out NDVI/reflectance score is not a physiological validation.
