# Hybrid Scientific Computing, Synthetic-Domain Robustness, and CPU Acceleration

**Status:** research synthesis and design recommendations only. No code, model, dependency, or data changes are authorized by this document.  
**Branch:** `main`.  
**Evidence boundary:** current synthetic results are not evidence of real-world crop-model skill.

## Executive decision

Adopt a **hybrid ecosystem**. Keep Python + PyTorch as the differentiable core; use external crop/water/radiative models through optional adapters or as independent references. Evaluate diffWOFOST first, torchcrop second, PCSE/pyfao56 as independent references, SALib for sensitivity screening, PyProSAIL as an optical oracle, and torchode only if profiling or numerical requirements justify it. Keep SciML/Diffrax as research comparators, not migrations. Use fast-anything to port only measured pure CPU hot paths to Rust. Rebuild synthetic data around domain coverage and independent validation before trusting architecture comparisons.

## 1. Current repository assessment

The current main branch contains a partial physics engine, a separate synthetic experiment package, and experimental RADIANT code. Existing physics-research-first, physics-integrity-audit, G0–G3, and staged-data rules remain authoritative.

### Synthetic twin: independent but narrow

Inspection of `scratch/experimental_wcfm/radiant/simulator.py` confirms that the twin does not import candidate RADIANT physics/model code to generate truth. That is valuable. Its current domain is nevertheless simplified:
- short single-season trajectories and smooth sinusoidal seasonal weather;
- limited stress/event patterns;
- reflectance generated from a hand-designed saturating fAPAR proxy rather than sensor-specific radiative transfer;
- random L30/S30 sensor IDs but shared reflectance-generation logic;
- simple cloud spectral mixing while reflectance masks remain valid for all generated acquisitions;
- no complete real-archive representation of HLS QA, sensor differences, SAR, management uncertainty, or multi-year variation.

It is suitable for software smoke tests and limited twin recovery, not for claiming real-world generalization. The weak synthetic results should be read as evidence about this simulator/model pairing, not as a final verdict on physics-informed learning.

### Confirmed RADIANT defects / open contracts

Current source inspection identifies:
1. State name `f_water` conflicts with its flood-memory-like implementation.
2. Planting currently reduces live biomass by about 90%, without a defensible crop-cycle reset contract.
3. Canopy removal adds residue but does not subtract the removed fraction from live biomass.
4. Forecast methods mask later observations but can still expose the full weather sequence; future reanalysis is not admissible forecast forcing.
5. The current `dynamics` loss penalizes learned residual magnitude; it is not process-transition closure or conservation.
6. `theta_wp` and `theta_fc` are independently bounded and can violate physical ordering.
7. Some process inputs/configuration (e.g. `fapar_k`, Tmin/Tmax, wind) need a consumed-input audit; unused variables must not imply represented processes.
8. A sensor embedding alone is not a VV/VH modality encoder.
9. The optical physical loss must remain blocked until geometry, SRF, and emulator gates pass.

Physical equation changes require dossiers, dimensional analysis, identifiability, and falsification tests before implementation.

## 2. Candidate scientific ecosystem

| Library | Intended role | Decision | Caveat |
|---|---|---|---|
| PyTorch | Differentiable learning core | Keep | CPU/thread behavior must be benchmarked |
| diffWOFOST | Differentiable WOFOST | First PoC | WOFOST defaults may not represent sugarcane without adaptation |
| torchcrop | Differentiable LINTUL-5 | Secondary experimental PoC | Audit maturity, tests, license, crop applicability |
| PCSE | WOFOST/LINGRA/LINTUL reference | Use as independent reference | Not differentiable by default |
| pyfao56 | FAO-56 ET/water-balance reference | High-value reference | Not a differentiable training core |
| AquaCrop-OSPy | Crop-water reference | Optional | Not official FAO implementation; some crop/stress features are not covered |
| torchode | Adaptive batched PyTorch ODE solver | Benchmark only | Do not replace daily integration without measured need |
| SALib | Morris/Sobol/FAST global sensitivity | Adopt for screening | Sensitivity is not identifiability |
| PyProSAIL | PROSPECT+SAIL oracle | Use as reference generator | Fortran-backed interface, not a differentiable PyTorch model |
| SCOPE / Py6S | Canopy energy/radiative transfer and atmosphere | Later-stage references | Higher integration cost; only if observations support them |
| SciML / Diffrax | Advanced solver/sensitivity ecosystems | Research comparator | No wholesale Julia/JAX migration |
| TorchGeo | Geospatial ML utilities | Evaluate if needed | Infrastructure, not physics |

### Integration architecture

```text
Python experiment orchestration
          |
Typed states / forcing / units / provenance
          |
+---------+----------------------+------------------+
|                                |                  |
PyTorch differentiable PHY   Independent engines  Observation oracles
diffWOFOST / torchcrop?      PCSE / pyfao56        PyProSAIL / SCOPE / 6S
                             AquaCrop-OSPy
          |                                |
          +---------- matched evaluation --+
```

Every adapter must declare package/version/license, supported crop/process domain, state and parameter mapping, units, forcing requirements, numerical method, uncertainty, and unsupported behavior. Core imports must not require optional libraries. Never assume that similarly named states across crop models are equivalent.

**Priority:** diffWOFOST → SALib → PCSE/pyfao56 → torchcrop → torchode (only after profiling) → PyProSAIL oracle/emulator gate. Keep other candidates optional. Do not add every package to base requirements.

## 3. Synthetic data and augmentation

Keep three categories separate:
- **Observation augmentation:** noise, contamination, QA/missingness, acquisition dropout; latent state stays fixed.
- **Representation augmentation:** alternate spatial/temporal views for self-supervised learning.
- **Process/domain randomization:** new coherent crop, soil, weather, management, sensor, and observation worlds.

### Safe initial candidates
- Synchronized flips and right-angle rotations across every band, mask, QA layer, and target.
- Spatial crops/windows while retaining farm/block identity.
- Empirically calibrated observation noise, cloud/shadow contamination, revisit gaps, and sensor/channel dropout.
- Masked-band, masked-token, temporal-block, and leave-one-sensor-out objectives.
- Timestamp jitter only within a documented acquisition tolerance.

### Experimental candidates
- Sat-SlideMix and Sat-CutMix with one shared spatial mask across all dates/modalities. CutMix is not label-preserving for every regression target.
- Sat-Trivial-style constrained transform policies.
- Phenology-aware time warping only when weather and management timelines are transformed coherently; disable for calendar-time forecasting.
- Cross-sensor perturbations only from documented SRF, calibration, geometry, and noise distributions.

### Avoid by default
- Generic RGB color jitter and arbitrary per-band scaling of physical reflectance.
- Independent temporal shuffling or independently shifted weather/satellite timelines.
- Mixing dates/sensors without preserving metadata.
- Feeding generator-only variables unavailable at inference.

Hopkins et al. (AAAI 2025) found geometric transforms generally more beneficial than generic color transforms across their satellite tasks and reported promising Sat-SlideMix, Sat-CutMix, and Sat-Trivial results. These are candidates, not guarantees for crop time-series regression. https://hutchinson-lab.github.io/files/Hopkins_AAAI_2025.pdf

### Expand and validate the synthetic world

Add multi-year and multi-cycle trajectories, diverse planting/harvest/partial-removal patterns where agronomically supported, correlated weather regimes and extremes, sourced crop/soil parameter distributions, sensor-specific spectral response and spatial resolution effects, geometry/atmospheric residuals, empirical revisit and QA distributions, and structural discrepancy across simulator families. Keep S1 simulation disabled until its forward model and metadata are validated.

Before pretraining:
1. Keep truth generation independent of candidate model code.
2. Use disjoint parameter, weather, management, event, and simulator-family splits.
3. Test state/parameter/event recovery before claiming the simulator is informative.
4. Compare synthetic observation/acquisition distributions with real archive diagnostics (not as latent-state validation).
5. Compare real-only, synthetic-only, synthetic-pretrain + real-finetune, and mixed training on identical real held-out rows.
6. Ablate augmentation families separately.
7. Never fit augmentation distributions or thresholds using locked validation/test data.

The 32 KSC farms are within one contiguous estate. A farm-block holdout is within-estate validation, not geographic transfer. Use temporal and spatial blocking with an autocorrelation-aware embargo. Safonova et al. review transfer, self-supervised/process-aware learning, and spatial cross-validation as complementary small-data strategies. https://doi.org/10.1016/j.jag.2023.103569

## 4. Rust acceleration: fast-anything

The upstream fast-anything skill was inspected: https://github.com/EL4CTEO/fast-anything/tree/main/skills/fast-anything. Its workflow is profile → port → verify → enable → benchmark → report. It explicitly discourages wholesale rewrites.

1. Profile representative owner-local commands for synthetic generation, preprocessing, training/evaluation, and lab experiments.
2. Run `fast-anything scan -- <representative command>` with synthetic/sanitized inputs.
3. Select only pure functions with material self-time (the skill uses 2% as a screening floor); skip I/O/native-library dominated work.
4. Port one function at a time using PyO3 + maturin; use Rayon only for independent CPU work.
5. Keep Python implementation intact and reversible.
6. Replay recorded calls with `fast-anything verify <id>`; resolve every mismatch before enabling.
7. Run whole-workload `fast-anything bench` with A/A noise control and `fast-anything report`.
8. Keep only reproducible end-to-end improvements; otherwise disable.

Potential hotspots after measurement: scalar Python loops in preprocessing/QA, simulator loops, repeated indexing/aggregation, and CPU metrics. Do not default-port PyTorch/autograd, vectorized NumPy, storage/decompression, or functions dominated by third-party native calls. A differentiable physical kernel needs an exact custom-autograd and gradient-parity contract before any Rust port is considered.

Rust integration rules:
- one coarse-grained array/chunk call, not one call per pixel;
- contiguous typed buffers and explicit dtype/shape/stride;
- release Python during Rust-only work using PyO3's detach mechanism;
- bound Rayon workers and avoid nested BLAS/OpenMP/PyTorch oversubscription;
- benchmark release builds and document floating-point tolerances;
- do not commit sensitive recorded real-data calls.

References: PyO3 parallelism https://pyo3.rs/main/parallelism ; Rayon https://docs.rs/rayon/latest/rayon/

## 5. Acceptance

Every package, augmentation, or Rust port needs a matched baseline, exact versions/config/seeds/data/split hashes, tests, runtime and peak RAM, CPU thread settings, and a list of unsupported/skipped checks. Accept only measurable scientific validity, real held-out skill, robustness/data-efficiency, or end-to-end CPU/RAM improvement. A larger dependency graph or higher synthetic score is not sufficient.

## Research references

- Hopkins et al. (2025), *Data Augmentation Approaches for Satellite Imagery*. AAAI. https://hutchinson-lab.github.io/files/Hopkins_AAAI_2025.pdf
- Safonova et al. (2023), *Ten deep learning techniques to address small data problems with remote sensing*. https://doi.org/10.1016/j.jag.2023.103569
- diffWOFOST https://wur-ai.github.io/diffWOFOST/ ; https://github.com/WUR-AI/diffWOFOST
- torchcrop https://pypi.org/project/torchcrop/
- PCSE https://pcse.readthedocs.io/en/stable/
- AquaCrop-OSPy https://github.com/aquacropos/aquacrop
- pyfao56 https://github.com/kthorp/pyfao56
- torchode https://torchode.readthedocs.io/en/latest/
- SALib https://salib.readthedocs.io/en/main/
- PyProSAIL https://pyprosail.readthedocs.io/en/latest/
- SCOPE https://github.com/Christiaanvandertol/SCOPE
- Py6S https://py6s.readthedocs.io/en/latest/
- PyO3 https://pyo3.rs/main/parallelism ; Rayon https://docs.rs/rayon/latest/rayon/
- fast-anything https://github.com/EL4CTEO/fast-anything

## Recommended sequence

**Repair RADIANT semantics → improve and validate synthetic world → compare external process engines → evaluate augmentation and sim-to-real transfer → profile CPU workloads → port only verified hot paths to Rust.**

Do not start with a large model, a large dependency set, or a Rust rewrite. First make the simulator and model falsifiable, then measure each added component.
