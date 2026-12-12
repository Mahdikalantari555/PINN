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

## Claim policy

- CI PASS means the software contracts and regression tests pass.
- It does not imply PROSAIL oracle accuracy, parameter identifiability, crop-model validity, field skill, or real-data performance.
- No RADIANT real-data training, locked holdout evaluation, or scientific closeout is authorized by this protocol.
