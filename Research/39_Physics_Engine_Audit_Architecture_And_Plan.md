# Reusable Physics Engine: Existing-Work Audit, API, and First-Slice Plan

**Date:** 2026-12-10  
**Status:** pre-implementation audit/design was delivered before code; a deliberately limited engine API/kernel scaffold was added afterward. No real-data experiment has been changed or run.  
**Scope:** reuse-first audit for a model-agnostic, CPU-first process library, anchored to the current 32-farm archive and existing HLS/ET experiments.  
**Evidence boundary:** repository reports and source were inspected. The operational data and their ignored result artifacts are not mounted in this checkout, so their historic metrics have not been reproduced in this environment.

## 1. Executive decision

Build the engine as small composable process functions with explicit units, configuration, validity checks, and uncertainty metadata; do not replace the existing NumPy growth core, FAO-56 water bucket, ET emulator, or NDVI experiment. The first complete real-data vertical slice should be **Experiment B (ETaDaily emulation)**, reusing `scratch/pinn_eta.py`: its target, split, process prior, baselines, LOFO protocol, and S1 ablation are already documented, and its parameters are already calibrated using training rows only. Its claim remains emulation of a METRIC-derived product, **not independent actual ET**. Re-run the original protocol exactly before testing an engine-backed alternative.

Experiment A is the next slice. Its target is a direct HLS-derived observed index and its baseline is strong, but its common E1 evaluation is a two-sided, neighbour-based reconstruction—not an online forecast. A separate forward-only forecasting protocol must be specified before comparing forecast models. The reported true LOYO reconstruction currently has zero usable rows and is not evidence of LOYO generalization.

**Execution gate:** this workspace does not contain the real archive or source tables/tensors needed by either experiment. `find` found no operational `.zarr`, `field_timeseries.csv`, `tensor.npz`, or `etric_eta_target.csv` under `/home/user`, `/mnt`, `/data`, or `/workspace`. Only small synthetic-experiment outputs are available. Consequently, exact reproduction, parameter fitting, and real-data evaluation cannot truthfully be run here. Do not substitute the synthetic benchmark or invent data. Obtain/mount the approved read-only inputs before starting the vertical-slice run.

## 2. Audit of reusable components

| Component | Existing implementation and reuse value | Current limitations / integration work |
|---|---|---|
| Radiation, PAR, fAPAR, APAR | `scratch/pissm_growth_core.py`: `par_from_rs`, `beer_lambert_fapar`, `apar`; documented `PAR=0.48 Rs`, `fAPAR=1-exp(-k LAI)`. Unit tests in `scratch/test_pissm_growth_core.py`. | NumPy-only; constants are literature-initialized and uncalibrated. No shared typed input/output contract or uncertainty object. No LAI is observed in current HLS archive. |
| Temperature response and thermal time | Growth core: `gdd`, `accumulated_gdd`, `temperature_response`; `scratch/local_tools/stage1_tensor.py` builds and provenance-checks daily forcing. `scratch/train_real_pinn.py` has separate NumPy/Torch fT and daily integrators. | Duplicate equations and constants between NumPy and Torch paths. Stage-1 forcing availability/provenance is recorded but its tensor is absent here. Keep daily forcing causal and respect the 2025-10-01 forecast boundary. |
| RUE / biomass dynamics | Growth core: `potential_biomass_increment`, `biomass_increment`, `biomass_step`; real-PINN RHS in `scratch/train_real_pinn.py`. | No independently measured biomass or LAI; RUE cannot be identified from NDVI alone without strong assumptions. The real-PINN ODE has L1-only evidence and is not a reusable engine API. |
| VPD limitation | Growth core: saturation vapour pressure, `vpd_from_t_rh`, `vpd_status_limitation`; Stage-1 report says RH/VPD may be absent from the verified causal forcing. | VPD response threshold is a placeholder, not locally calibrated. Must be unavailable/fail-closed when the required input is absent; never infer plant water status directly from VPD. |
| Water limitation | Growth core: `water_limitation` and interval propagation for `Ta/Tp`; `scratch/water_balance.py`: FAO-56 root-zone depletion, effective precipitation, Ks, explicit irrigation metadata. | `Ta/Tp` is not measured. The bucket's default rainfed/unknown-irrigation case is not ground truth; water-balance forcing currently uses indicative Kc and defaults. Parameter uncertainty and unknown irrigation must propagate to downstream models. |
| Phenology / harvest / senescence | Growth core: `senescence_rate`, `phenology_phase_mask`, `gated_biomass_step`, harvest-first decision; temperature GDD and the separate `scratch/cycle_reset.py`/PISSM state-space research. | Cycle/harvest labels are absent; phenology thresholds are not independently calibrated. Do not feed inferred cycle boundaries as ground truth. Existing PISSM-Full was rejected at G2; the fallback and gates in `Research/23_` remain authoritative. |
| Canopy observation operator | Existing HLS work computes NDVI/SAVI/NDMI and compares L30/S30 observations; `scratch/pissm_growth_core.py` contains fAPAR, not a calibrated mapping from latent biomass/LAI to HLS reflectance/NDVI. | NDVI is a bounded nonlinear index, not biomass or fAPAR. A PROSAIL-like inverse is not implemented or validated. Treat observed-index reconstruction as the first direct endpoint; do not label it biomass. `lwir11` is TOA brightness temperature, not LST. |
| ET / energy balance | `scratch/pinn_eta.py`: train-fold `Kc(SAVI)` + offset baseline, bounded MLP residual, physical ET envelope, matched ridge/Kc baselines, 2025 holdout, LOFO and S1 ablation. `scratch/etric_target_provenance.json` explicitly declares METRIC ETaDaily target-only. | Target is a model-derived METRIC product, not independent ET. No valid LST/energy-balance observations are available as inputs; therefore do not claim a Penman–Monteith energy-balance engine or true ET accuracy. Existing inputs exclude METRIC products and thermal channels. |
| Differentiable backend | PyTorch equations in `scratch/train_real_pinn.py` and ET/NDVI residual models; synthetic hybrid in `scratch/synthetic_experiment/models.py`. | Physics is separately copied into models; not module-composable. Synthetic candidate physics is experimental and performed poorly; it is not real-data evidence. Keep its independent simulator unchanged and separate. |
| Calibration / uncertainty | Growth core has interval arithmetic, partial pooling, bootstrap-t helpers; experiment scripts fit Kc and feature scaling from training data. | No generic parameter registry, optimizer/calibrator interface, identifiability diagnostic, or posterior object. Avoid calibrating unidentifiable combinations; report profile/paired bootstrap intervals and parameter correlations. |
| Data and split utilities | HLS-derived `field_timeseries.csv`, verified Stage-1 tensor, S1 features and METRIC target were used by existing scripts. Reports include input hashes and split conventions. | Those ignored data/artifacts are absent from this clone. The 32 fields are contiguous within one estate; LOFO is an estate-scale holdout, not independent geographic validation. S1 is Stage 2 and must remain provenance-gated; its measured contribution was negative/no measurable gain. |

### Existing real-data evidence to preserve verbatim (not re-certified here)

- **NDVI reconstruction:** the requested `MAE=0.02026`, `R²=0.9792` is associated in `done.md` with the separate E1b/local-regression comparison and its calendar-global baseline. It must not be silently merged with the later E1 holdout table, which records calendar MAE `0.0191635`, RMSE `0.027650`, R² `0.9815` on 3,519 2025 held-out neighbour pairs, thermal-AGDD MAE `0.019134`, and LOFO ridge MAE `0.02117 ± 0.00324`. The scripts/protocols differ; use their original artifacts and hashes for reproduction.
- **True LOYO gap-fill:** `done.md` says the attempted true LOYO yielded zero valid rows because the existing neighbour algorithm requires within-season neighbours and cross-year gaps exceed 60 days. Do not cite the earlier non-excluding “LOYO” results.
- **ETaDaily emulation:** 2025 holdout (reported n=1,984): MLP hybrid MAE `1.26 mm/day`, R² `0.833`; ridge MAE `1.39`, R² `0.805`; Kc prior MAE `2.03`, R² `0.51`. Reported 12-field LOFO means are `1.31` (model) vs `1.92` (prior). These are emulation scores against METRIC-derived targets only.
- **Sentinel-1:** the existing ET ablation shows no measurable gain; the NDVI S1 experiment was also reported as negative. Do not promote S1 as a beneficial feature without a fresh, paired, identical-split ablation.

The numbers above are transcribed from repository reports (`done.md`, `Research/30_`, `scratch/etric_target_provenance.json`); original ignored metrics/prediction artifacts are not in this workspace. Re-running their exact evaluation is therefore a prerequisite, not an action completed by this audit.

## 3. Proposed Physics Engine API

Keep the low-level physical kernels pure and deterministic. Use a thin adapter for NumPy and PyTorch so the NumPy version remains the reference implementation and Torch gradients are tested against it. Do not require every process module to import Torch.

```python
@dataclass(frozen=True)
class Quantity:
    values: ArrayLike
    unit: str
    valid: ArrayLike                 # explicit mask; no silent imputation

@dataclass(frozen=True)
class Parameter:
    name: str
    value: float
    unit: str
    bounds: tuple[float, float]
    prior: Distribution | None       # mean/sd or interval; optional
    source: str                      # literature / fixed / calibrated

class ProcessModule(Protocol):
    name: str
    requires: Mapping[str, UnitSpec]
    provides: Mapping[str, UnitSpec]
    parameters: Sequence[Parameter]
    def evaluate(self, inputs: Mapping[str, Quantity], params, *, backend) -> Mapping[str, Quantity]: ...
    def validate(self, inputs, outputs) -> None: ...
```

Shared wrappers:

- `PhysicsGraph(modules, connections).evaluate(forcing, state, parameters, backend="numpy") -> ProcessOutput`; validate units, shape, masks, domain constraints and causal time alignment at graph construction/evaluation.
- `ParameterSet` is immutable per run; `ParameterEstimate` records estimate, prior, uncertainty, fit split, optimizer, convergence and identifiability diagnostics.
- `Calibrator.fit(objective, train_split, priors, bounds, method)` operates on training folds only; initial methods: bounded SciPy least-squares/profile grid and bootstrap. No mandatory Bayesian dependency. Calibration objective and parameter observability are explicit.
- `ObservationOperator` maps physical state to the actual target (e.g., NDVI proxy or ETaDaily) and declares whether it is empirical, physically derived, or product-emulation. It must not treat a derived target as independent ground truth.
- `PhysicsStrategy` protocol for `features`, `loss_terms`, `pretrain`, and `calibrate`; each strategy can be enabled independently. Generic trainer receives an architecture/model factory, feature contract, objective terms and split manager—no task-specific model rewrite.
- `EvaluationBundle` stores immutable split manifest, target provenance, metrics (MAE/RMSE/R²), paired deltas and CIs, data-efficiency curves, calibration diagnostics, run time/memory and hashes.

All modules return validity masks and validity/uncertainty diagnostics. Physical constraints use unit-aware contracts and bounded parameters; clipping is not a substitute for rejecting invalid units or impossible inputs.

## 4. Proposed dependency graph

```text
Observed forcing (daily, provenance + units)
  ├─ Rs ──> PAR ──> fAPAR(LAI/state) ──> APAR ──> RUE ──┐
  ├─ Tmin/Tmax/Tmean ─> GDD/AGDD ─> phenological state ─┤
  │                         └─> fT(T) ───────────────────┤
  ├─ T + RH ─> VPD ─> fVPD ──────────────────────────────┤
  ├─ ET0 + rain + [irrigation, if observed] + soil priors ─> water bucket ─> fW ─┤
  └─ radiation + humidity + wind + temperature ─> ET0 / ET process (only when contracts supported)
                                                             │
                          senescence(age, phase) ────────────┤
                          harvest/reset (observed or latent, separate) ─> state transition
                                                             ▼
                                     latent canopy / biomass / water state
                                         ├─ canopy observation operator ─> HLS reflectance/VI
                                         └─ ET observation/product operator ─> ET target

Train-only calibration ─> ParameterSet + uncertainty ─> any selected module graph
PhysicsStrategy (A loss | B pretrain | C features | D calibration)
    + compact model (Ridge | MLP | GRU | lightweight SSM)
    ─> identical farm/time splits ─> paired evaluation against matching baseline
```

Dependency rule: a module may depend only on declared upstream quantities. The target, future observations, validation/test statistics, crop-cycle boundaries, and model-derived ET targets must not leak into forcings or parameter fitting. In the initial HLS data, only weather/indices are observed; LAI, biomass, irrigation, soil water, crop coefficients and actual ET are not independently known.

## 5. Mapping current experiments to the common engine

| Existing experiment | Engine adaptation | Matched baseline/protocol to preserve | First comparison after reproduction |
|---|---|---|---|
| `scratch/gapfill_experiment.py`, `gapfill_local.py`, `gapfill_leyo.py` (Experiment A) | HLS/Stage-1 data adapter; direct observed-index operator; optional AGDD and fT features; train-only calibration of any phenology parameters. Keep reconstruction and forecast objectives distinct. | Reproduce E1/E1b scripts, fixed seed, max-gap rule, exact year/field rows, calendar/persistence/AGDD baselines, 2025 holdout, LOFO; explicitly mark two-sided interpolation noncausal. Fix/replace invalid LOYO with a separately preregistered forward-chaining forecast. | Baseline → Ridge/MLP/GRU/SSM → physics features → loss → synthetic pretraining → combined, with paired identical row masks. Do not calibrate RUE to NDVI as though biomass were observed. |
| `scratch/pinn_eta.py` (Experiment B; first vertical slice) | Reuse `build_dataset`, `fit_kc`, target provenance and lightweight model. Move PAR/APAR and process prior components behind a composable engine facade; keep ET0×Kc(SAVI) as the existing prior initially. Track fitted Kc coefficients and intervals. | Exact 2025 holdout, same n=1,984 rows/masks, train-only preprocessing and Kc fit, seed/epoch selection, Ridge and Kc prior, 12-field LOFO, paired bootstrap, S1-off arm. Target remains METRIC ETaDaily only. | One engine-backed Kc/RUE/water-independent prior feature or residual at a time; no use of LST/METRIC inputs. Accept only paired measurable improvement over corresponding non-physics model; otherwise retain baseline and diagnose. |
| `scratch/train_real_pinn.py` / PISSM | Reuse equation reference and validation harness only; no promotion of PISSM-Full. | `Research/23_` G2 rejection/fallback, frozen gates and Stage-1 causal contract. | Later, only after independent diagnosis of current L1 limitations and a newly authorized evaluation protocol. |
| `scratch/synthetic_experiment/` | Preserve as a separate synthetic domain generator and optional pretraining source; expose generator interface after a real-data protocol exists. | Its source fingerprints, scenarios and synthetic-only claim boundary remain separate. | Pretraining followed by real fine-tuning compared against the same real-only model and split; synthetic test accuracy is never a real-data metric. |

## 6. Prioritized implementation plan

1. **P0 — Reproduction gate (before changes to experiment models):** mount approved immutable inputs; verify archive/tensor/target hashes, 32 field IDs, source and split boundaries; recreate ignored E1b/E1 and ET artifacts in a new output directory; check reported metrics and row counts against historical reports. Resolve E1 protocol naming/metric mismatch; use 12-field ET LOFO. If reproduction fails, diagnose before proceeding.
2. **P1 — Minimal engine core for one slice:** introduce unit-checked `Quantity`, parameter/config objects, a NumPy reference kernel and optional Torch adapter for only the processes needed by the ET vertical slice (ET0 and Kc/ETa observation prior; no unsupported energy-balance closure). Add source equations, input masks, parameter intervals and parity/gradient/domain tests. Preserve current scripts as wrappers while matching baseline outputs.
3. **P2 — Complete Experiment B workflow:** identical train/validation/2025 holdout and 12-fold LOFO; train-only calibration; compare existing baseline, pure ML, engine-derived features, physics loss, pretrain+fine-tune and combined one at a time. Include data-efficiency curves, paired bootstrap CIs, parameter identifiability/profile plots, uncertainty calibration, CPU time/memory and a provenance-rich report. Clearly label target as METRIC-derived emulation.
4. **P3 — Acceptance decision:** physics-backed variants must have a prespecified paired improvement over their matched non-physics model on the same held-out rows and must not regress on LOFO/uncertainty without an explained trade-off. If not, report a negative result and retain the simpler model.
5. **P4 — Experiment A:** after ET vertical slice, adapt the engine to direct HLS index reconstruction; separately preregister causal forecast splits. Add physical features/loss only when identifiable from available forcing and observable target. Assess data efficiency and missingness.
6. **P5 — Expand modules only with use cases:** water bucket, VPD, phenology, senescence and canopy operators become engine modules when their data contracts and uncertainty are testable. Defer real biomass/LAI inversion, soil-water calibration, actual ET/energy balance and field stress claims until corresponding independent observations exist.

## 7. Scaffold status after the required audit deliverable

After this audit was presented, `scratch/physics_engine/` was added as an explicitly partial scaffold: unit/mask-aware `Quantity` and parameter contracts, ordered graph validation, NumPy/Torch kernels for PAR/fAPAR/APAR, fT, VPD/fVPD, RUE increment and empirical ET0×Kc(SAVI), bounded SciPy calibration with local uncertainty diagnostics, independent strategy protocols, and split guards. Eight unit tests use analytical parity and deterministic software fixtures. Existing research scripts and historic results were not modified or claimed reproduced. Water balance, phenology, senescence, canopy inversion, generic trainer, and task adapters remain deferred.

This is **not** the requested complete vertical slice: there is no real-data calibration, training, holdout comparison, or scientific report from a new run. Exact real-data reproduction is blocked until approved input tables/tensors and target artifacts are mounted. The final acceptance criterion (measurable improvement on real-data holdouts) is therefore open.

## 8. Preconditions and stop rules

- Required read-only files are missing here: `scratch/results/local_run/timeseries/field_timeseries.csv`, `scratch/results/local_run/stage1_tensor/tensor.npz`, S1 features (if used), and `scratch/results/gapfill/etric_eta_target.csv`; source HLS/METRIC archives are not mounted either. Existing metrics in reports are evidence records, not a substitute for source data or protocol reproduction.
- Keep all data/results in the existing ignored `scratch/results/` convention; do not commit source data. Use `.venv` and CPU-first execution.
- `lwir11`/relative BT is not LST. OPTRAM-like moisture proxies and synthetic labels are not ground truth. METRIC is a target-only model product, never independent validation ET.
- LOFO across the 32 contiguous fields measures within-estate transfer, not geographic independence. All outputs remain relative until independent field measurements are available.
- If a required input/provenance check fails, stop the affected experiment rather than silently dropping fields, filling unavailable channels, or falling back to synthetic data.
