# RADIANT scientific validation gate protocol

**Branch:** `feat/radiant-validation-completion`  
**Status:** implementation strengthened; scientific acceptance is not implied by code presence or CI.

## Gate A — PROSAIL and HLS/Sentinel spectral response

The optical pipeline is implemented in `radiant.optical_validation.run_optical_validation`.

1. Supply a provenance-bearing `SpectralResponse` for each sensor/band set. The repository does not fabricate official HLS/Sentinel SRFs.
2. The runner creates independent Latin-hypercube train, validation and test designs. The test split must contain at least 100,000 oracle samples.
3. PROSAIL spectra are interpolated onto the SRF wavelength grid and integrated by wavelength-weighted trapezoidal integration; non-integer wavelength grids are supported.
4. The emulator RMSE gate requires every band RMSE <= 0.01 on the untouched test split.
5. The gradient gate requires correlation >= 0.95, sign agreement >= 0.95 and relative MAE <= 0.20 against central finite differences of the PROSAIL oracle. Per the owner decision of 2026-12-12 the sign sub-criterion is evaluated only on eligible entries whose |reference derivative| >= 1e-3; the excluded count/fraction is persisted and reported. The 0.95 threshold itself is unchanged (it is not a threshold lowering).
6. The optical loss remains locked unless both gates pass.

**Not yet demonstrated:** no official sensor SRF files or 100k PROSAIL oracle run were available in this repository session. The CI test uses a deterministic fake oracle to test integration mechanics, not PROSAIL accuracy. Therefore Gate A remains **NOT PASSED** until a real report with official SRF provenance is committed.

## Gate B — model-level parameter identifiability

The new `radiant.identifiability` module provides:
- central finite-difference Jacobians for a caller-supplied RADIANT forward operator;
- scale-aware SVD rank, condition-number, sensitivity and parameter-collinearity reports;
- bounded nonlinear least-squares parameter recovery with a post-fit identifiability report;
- a RADIANT process-forward fit against independent synthetic-twin fAPAR, initialized from the twin's first-day biomass and root-zone water.

Acceptance requires full column rank, condition number <= 1e6, no weak parameter directions, and recovery errors within pre-registered parameter-specific tolerances on independent observations. The forward operator and observation provenance must be archived with the report.

**Synthetic finding:** the fAPAR-only Beer–Lambert subproblem is rank-deficient for SLA and extinction coefficient because it sees their product only. In contrast, the coupled RADIANT process fit can reach full local rank under the controlled forcing because SLA also affects canopy coefficient/ET feedback. This is conditional local identifiability, not proof of global or field identifiability.

**Not yet demonstrated:** this repository session did not execute a recovery against an independently observed RADIANT/HLS dataset. The existing independent-twin oracle recovery uses known soil/stress/event covariates and is not neural parameter recovery. Gate B remains **NOT PASSED** until an actual model-forward fit and independent evidence are supplied.

## Gate C — biomass/residue and water conservation

The daily process now reports a complete stock-flow ledger:
- continuous growth and senescence transfer;
- residue decomposition;
- explicit biomass/residue stock-cap outflows;
- canopy removal, residue return and exported biomass;
- event-stage stock-cap outflows;
- final biomass/residue closure residual;
- root-zone infiltration, irrigation, ET, drainage, runoff, storage capacity and water closure residual.

The independent scalar auditor reimplements growth, senescence, residue decay, harvest/export, stock clipping, ET, infiltration, drainage and runoff equations independently; it does not trust candidate diagnostic flux or closure-error fields. CI executes adversarial cases near stock caps and with harvest/irrigation events, plus a six-year rollout that checks daily continuous, event, total biomass/residue and water closure.

Acceptance tolerance is 5e-4 in the software test units, reflecting float32 stock/flux arithmetic at the model's upper state bounds. This verifies bookkeeping and numerical closure, not the agronomic correctness of provisional harvest fractions, RUE, ET or crop partitioning. Gate C **PASSED as a software conservation contract** in CPU CI run 48614994277; crop-specific parameter calibration remains a separate scientific task.

## Gate D — independent audit

`scratch/audit/radiant_independent_audit.py` is an adversarial scalar-ledger implementation with deliberately difficult cap/event cases. It is intentionally separate from the model module and is run in CI.

This is an internal executable cross-check, **not an external independent human review**. A reviewer who did not implement RADIANT must still complete the review record below before the scientific implementation can be marked accepted.

### External reviewer record (must be completed by reviewer)

- Reviewer identity and affiliation:
- Reviewer has no implementation role in this branch: yes/no
- Reviewed commit SHA:
- Environment and command:
- Inputs/SRF hashes:
- Reproduced CI and local test results:
- Findings and severity:
- Required corrections:
- Verdict: ACCEPT / ACCEPT WITH CONDITIONS / REJECT
- Signed date:

## Status at the training-readiness review (2026-12-12)

Implementing agent's own record; the external reviewer record above is still to be completed by a reviewer who did not implement this branch.

| Gate | State | Evidence and limits |
|---|---|---|
| A — PROSAIL and SRF | **pass** for all five sensors | R0 v3 at unchanged thresholds, n_test 100,000; NBAR submanifold pass. Sign agreement on the NBAR submanifold 0.951–0.958 against 0.95: little margin. The five runs share one design and differ by SRF only (two sensor families). Details: `radiant_hls_observation_v1.md` |
| B — parameter identifiability | **full rank, practically weak** | `identifiability_check.py`, `radiant_identifiability_2026-12-12.json`. fAPAR-only subproblem: rank 1 of 2, not identifiable. Coupled process fit: rank 3 of 3 in 6 of 6 runs (condition 64–761), but SLA stops on its upper bound in 6 of 6 and k_ext in 4 of 6, with an fAPAR misfit of 0.64–1.03 times the observed standard deviation. Trait values are not recovered parameters |
| C — biomass, residue and water conservation | **pass** | `scratch/audit/radiant_independent_audit.py`: `PASS_INTERNAL_ADVERSARIAL_AUDIT`, largest deviation 2.44e-4 against 5e-4 |
| D — independent audit | **outstanding** | Internal checks only so far: static physics rules applied to every touched RADIANT file (no open finding), 186 tests in the local mirror of the CI workflow (112 RADIANT package, 62 aux and Stage-1, 12 FAO-56), evidence hashes 40 of 40 |
| Stage-1 weather and ET0 | **pass** | u2 contract verified, ET0 consistent with FAO-56 Eq. 6 on 32 of 32 fields (`stage1_wind_u2_v1.md`, `stage1_fao56_et0_crosscheck_v1.md`) |
| Split | **not locked** | Polygon-measured proposals exist; `owner_authorized=false`, `locked=false`. Between-farm dependence is not organised by distance (`radiant_split_proposal_v2.md`) |
| Training objective | **two defects found and fixed** | Since `c401061` the masked-observation term compared zeros with the observation, and a hidden token's reflectance reached the contamination head (ARCHITECTURE RAD-10, RAD-11). Model version `radiant-0.2-experimental` |
| Real-data training and matched baselines | **wired, not run** | `run_real_training.py` and `run_matched_baselines.py` refuse an unlocked split. No real-data metric exists |

Consequences for claims:

- Twin results produced between `c401061` and this fix used a masked term that did not reconstruct hidden tokens. They do not describe the registered pretext and should not be quoted as such.
- The optically decoded observation is an emulator of PROSAIL-SAIL. A residual between prediction and observation is not evidence that the physical operator is wrong.
- Nothing in this section changes the claim policy below.

## Claim policy

- CI PASS means the software contracts and regression tests pass.
- It does not imply PROSAIL oracle accuracy, parameter identifiability, crop-model validity, field skill, or real-data performance.
- No RADIANT real-data training, locked holdout evaluation, or scientific closeout is authorized by this protocol.
