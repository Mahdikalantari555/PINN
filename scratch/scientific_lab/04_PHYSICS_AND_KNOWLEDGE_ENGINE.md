# 04 — Physics and Knowledge Engine

## 1. Purpose

The Physics and Knowledge Engine is a reusable collection of process kernels, observation operators, constraints, empirical relations, and expert knowledge. It is not synonymous with a PINN and must be usable by statistical models, neural networks, hybrid models, simulators, and discovery methods.

## 2. Physics component taxonomy

### Process kernels

Represent state transitions or fluxes:

- Radiation interception: PAR, fAPAR, APAR.
- Thermal development: GDD and temperature response.
- Growth: RUE, biomass accumulation, allocation where supported.
- Water: precipitation/infiltration, root-zone storage, depletion, stress coefficients.
- Phenology: emergence, development, senescence, harvest/reset.
- Energy: ET0/ETa-related components when required and defensible.
- Soil/canopy processes only where parameterization and observations support them.

### Observation operators

Map latent physical states to sensor observations:

- Canopy/biomass/LAI to vegetation indices or reflectance (with explicit approximations).
- Radiative transfer operator such as PROSAIL only with correct spectral response and acquisition geometry.
- SAR backscatter observation model such as WCM only with verified input conventions and calibration.

An observation operator is not the same thing as a process equation. NDVI is a nonlinear observation index, not biomass or fAPAR.

### Constraints and priors

- Parameter bounds and ordering.
- Non-negativity and conservation constraints.
- Smoothness or monotonicity only where physically justified.
- Phenological event rules.
- Prior distributions and parameter ranges with provenance.

### Empirical knowledge

- Crop-specific coefficients.
- Literature-based response curves.
- Expert rules and qualitative constraints.
- Calibrated relationships.

Every empirical relation must state its domain and calibration status. Do not label an empirical heuristic as a universal physical law.

## 3. Initial module roadmap

| Module | Key concepts | Priority |
|---|---|---|
| Radiation | PAR, fAPAR, APAR | P0 |
| Thermal | GDD, temperature response | P0 |
| Growth | RUE, biomass dynamics | P0 |
| Observation | index and reflectance operators | P1 |
| Phenology | cycle phase, senescence, harvest/reset | P1 |
| Water | root-zone balance, Ks, soil moisture | P1 |
| Energy | ET0/ETa and energy balance | P2 |
| SAR | WCM and radar observation | P2 |

Priority is implementation order, not a statement that the module is already validated.

## 4. Process contract

Each process module must declare:

- module_id, version, name, description.
- inputs with units, shape, temporal/spatial support.
- outputs with units, shape, temporal/spatial support.
- parameters, units, bounds, and parameter dependencies.
- validity conditions and missing-data behavior.
- equations and assumptions.
- domain of applicability and calibration evidence.
- backend implementations and numerical tolerances.
- deterministic behavior.
- uncertainty representation or explicit unsupported status.
- diagnostics, invariants, and tests.
- scientific references or provenance.

The contract should be machine-readable and usable for GUI rendering, validation, experiment composition, and documentation.

## 5. Backend strategy

- Keep a simple reference implementation (NumPy or pure Python) for transparent numerical checks.
- Add PyTorch implementations only where differentiability or batched acceleration is required.
- Do not require all modules to depend on PyTorch.
- Test numerical parity across implementations over valid and boundary inputs.
- Test gradients with finite-difference checks and gradient sanity tests.
- Keep device selection and precision policy outside physical equations.

## 6. Units, constraints, and numerical safety

- Use explicit SI or declared domain units; never rely on implicit unit assumptions.
- Validate dimensional consistency where possible.
- Encode dependent parameter constraints structurally (e.g., wilting point must be below field capacity).
- Validate state bounds at every transition where appropriate.
- Define behavior for NaN, missing, negative, and out-of-domain values.
- Avoid silent clipping that hides model defects; if clipping is physically justified, report its frequency and magnitude.
- Ensure time-step and integration conventions are explicit.
- Test mass/energy balance where the model claims to conserve them.

## 7. Physics integration strategies

The platform must distinguish these strategies:

**A — Physics-informed features:** derive process variables and provide them to a learner.

**B — Physics-informed objective:** add process residuals, constraints, or priors to the training/evaluation objective.

**C — Hybrid differentiable process:** infer parameters, states, or corrections with a learner and advance states through a process model.

**D — Data assimilation:** update latent states sequentially as observations arrive, with explicit observation likelihood/update equations.

A fifth optional category may be used for process-model-only or simulator baselines. Experiments may combine strategies, but must record each active pathway separately.

## 8. Calibration and uncertainty

Separate fixed literature parameters, calibrated parameters, inferred parameters, and free neural parameters. Record parameter provenance and uncertainty. Use profile likelihood, posterior approximation, bootstrap, or sensitivity methods where appropriate. A parameter estimate is not meaningful if it is unidentifiable under the available observations.

## 9. Existing code integration

Audit and reuse existing implementations before creating duplicates, especially:

- `scratch/pissm_growth_core.py`
- `scratch/water_balance.py`
- `scratch/physics_engine/`
- `scratch/experimental_wcfm/radiant/`
- `scratch/pinn_eta.py`
- `scratch/pinn_gapfill.py`

These paths are integration candidates, not assumed-correct implementations. Every imported kernel must pass the new contracts and tests. Keep legacy entry points operational until a replacement is validated.

## 10. RADIANT audit gate

Before RADIANT is used for scientific claims, re-check the current implementation for:

- Whether it performs sequential assimilation or only amortized initial-state estimation.
- Whether actual Sentinel-1 inputs reach the encoder path.
- Biomass-to-LAI unit conversion.
- Ordered soil-water parameter constraints.
- Correct biomass/residue transitions during canopy removal or harvest.
- Unused configuration parameters.
- Calendar-aware DOY and correct sensor geometry.
- PROSAIL spectral/geometry metadata.
- Correct target/state indexing and group filtering.
- Per-observation evaluation rather than aggregate scalar metrics.
- Independent simulator and observation-operator validation.

These are audit targets, not claims about the current HEAD. Verify each against code and tests before editing.

## 11. Scientific validation ladder

1. Unit and dimensional tests.
2. Boundary and invariant tests.
3. Numerical parity and gradient checks.
4. Controlled synthetic recovery tests.
5. Parameter identifiability and sensitivity tests.
6. Real-data matched baseline comparisons.
7. Independent reference validation where available.
8. External transfer evaluation.

Passing a lower level does not imply passing a higher one.


## 5. Mandatory research-first workflow

Every process kernel, observation operator, physical prior, and physics-informed loss must have a source-backed evidence dossier before implementation. The required workflow is defined in [`skills/physics-research-first/SKILL.md`](../../skills/physics-research-first/SKILL.md).

The dossier must document:
- Equation, symbol definitions, sign conventions, and dimensional analysis.
- Authoritative sources actually inspected and independent validation.
- Observed, forcing, latent, derived, proxy, and unavailable variables.
- Parameter units, bounds, priors, calibration status, and identifiability.
- Validity domain, initial/boundary conditions, discretization, stability, and uncertainty.
- Falsification tests: limits, invariants, monotonicity, conservation, reference parity, and sensitivity.

**Hard rule:** an unknown is not a value. If data, metadata, units, geometry, SRFs, or identifiable constraints are missing, the physical branch stays disabled or is explicitly labelled as an unvalidated hypothesis. A gradient test does not validate the physics.
