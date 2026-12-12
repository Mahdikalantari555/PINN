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

**Record of the independent review of 2026-12-12.** The block above was completed by the auditor in section 7 of `radiant_auditor_review_2026-12-12.md` (commit `c579ff6`). It is transcribed here verbatim by the implementing agent, who had no part in it; the report is the authority where the two differ.

> - Reviewer identity: independent physics-auditor subagent; no implementation role in this branch; no stake in its outcome.
> - Reviewed commit SHA: `11018530f55363af510dd544349dfc88eaacfbe0` (tree `acf5f385de1a729cbf817019a300c04d15d24636`), branch `feat/radiant-training-readiness`, ten commits on `main` `201658f`, of which `5fcf5b0` was ignored as instructed.
> - Date: 2026-12-12.
> - Environment: Fedora, `geo` micromamba env at `/home/mahdi/micromamba/envs/geo/bin/python -X utf8`, Python 3.11.18, torch 2.15.0+cu132 on CPU, numpy 2.4.6, `OMP_NUM_THREADS=1`.
> - State of the tree: HEAD `1101853`, clean, from the start of the review until 13:57:50 +0330, when another session switched the working tree to `main` (`201658f`). All prescribed commands were run before that under `1101853` and again afterwards from a `git archive 1101853` export, with identical results. No git state was changed by the reviewer; no tracked or untracked file was added or changed in the repository (`git status` clean at the end). The only writes inside the repository directory were ignored Python bytecode caches from the test runs; all outputs went to `/tmp/opencode/radiant_audit/`.
> - Commands: the eight prescribed commands (section 5), the package-level application of `audit_source`, and auditor probes under `/tmp/opencode/radiant_audit/`: `leak_test.py` (output equality and exact Jacobians for hidden reflectance), `nan_loss_probe.py` (RA-H1), `bands_mode_crash.py`, `step_probe.py`, `step_timing.py` (RA-H2 and timing), `gate_probe.py` (verdict, lock and decoder-hash gates), `split_check.py` (embargo recomputation), `dep_check.py`, `r0_check.py`, `et0_check.py`, `weather_check.py`, `ident_check.py`. The HEAD regression tests were also run against a `git archive c401061` export.
> - Hashes verified: farms file `6c6918e05dec681926befbe7876e6ab841b7032b41d9b852ab0bc74f7eecbb43` equals `geometry_sha256` in all three proposals; proposals `8d80c60aaadcbc06…` (A), `6648b2aa82cb013e…` (B), `84bb9092c35f4f11…` (C); R0 checkpoints L8 `c196ed47802c97ee…`, L9 `19128d09f5cd411d…`, S2A `371604fb4f20db0f…`, S2B `36fa7f277dd097f2…`, S2C `518d5bf749dca3dd…`; R0 reports `2b73068a96776718…`, `71907b5a179bd6b1…`, `f7ac93f15406da17…`, `96587723c356f703…`, `4bb4a58eb56b9a5d…`; SRF files `db47d6611cb7b889…`, `a3deedcd45d40c1c…`, `1bd66d24d2b82b9f…`, `78c7e329ea7cbb55…`, `91524e8586b3443b…`; weather batch manifests `archive_era5` `2cc9b4564b5c0fc6…`, `archive_era5_land` `1bd623f3a7cf7377…`, `archive_ecmwf_ifs` `41637fe1e63af685…`, `previous_runs_ecmwf_ifs` `f22e5cadad19fa63…`; 128 payload hashes of the earlier archive and 160 of the new one.
> - Results reproduced: 112 + 69 + 12 tests; static audit counts; scalar ledger (2.44e-4); evidence hashes 35 of 35 plus five by hand; ET0 PASS 32 of 32; weather PASS; R0 and NBAR criteria from the recorded numbers; split geometry from the polygons; dependence statistics from pair values.
> - Findings: HIGH 2 (RA-H1 objective NaN on real chunks, RA-H2 band-masking context refused), MEDIUM 6, LOW 14.
> - Required corrections before a real run: RA-H1, RA-H2, RA-M1; then a loss-only smoke on every train and validation chunk in all four masking modes, and a fresh verdict on the corrected commit.
> - Required before any reported comparison: RA-M2 recorded and measured, RA-M4 interpolation baseline, RA-M5 and RA-M6 hardened.
> - Verdict: NOT READY (RADIANT training readiness on commit 1101853).

## Status at the training-readiness review (2026-12-12)

Implementing agent's own record, with the outcome of the independent review of 2026-12-12. The reviewer record above is the auditor's.

| Gate | State | Evidence and limits |
|---|---|---|
| A — PROSAIL and SRF | **pass** for all five sensors | R0 v3 at unchanged thresholds, n_test 100,000; NBAR submanifold pass. Sign agreement on the NBAR submanifold 0.951–0.958 against 0.95: little margin. In entries: L8_OLI and L9_OLI pass by one eligible entry (1,072 of 1,127 agree, 1,071 needed), S2B by three, S2A by four, S2C by eight; on the full domain by 25–26 entries (auditor RA-L3). Do not rerun to hunt for a pass. The five runs share one design and differ by SRF only (two sensor families). Details: `radiant_hls_observation_v1.md` |
| B — parameter identifiability | **acceptance not met**: full rank, practically weak | `identifiability_check.py`, `radiant_identifiability_2026-12-12.json`. fAPAR-only subproblem: rank 1 of 2, not identifiable. Coupled process fit: rank 3 of 3 in 6 of 6 runs (condition 64–761), but SLA stops on its upper bound in 6 of 6 and k_ext in 4 of 6, with an fAPAR misfit of 0.64–1.03 times the observed standard deviation. Trait values are not recovered parameters |
| C — biomass, residue and water conservation | **pass** | `scratch/audit/radiant_independent_audit.py`: `PASS_INTERNAL_ADVERSARIAL_AUDIT`, largest deviation 2.44e-4 against 5e-4 |
| D — independent audit | **NOT READY** on `1101853` | Independent physics-auditor review of 2026-12-12: 2 HIGH, 6 MEDIUM, 14 LOW (`radiant_auditor_review_2026-12-12.md`). Blocking before a real run: RA-H1 the objective is NaN on every real chunk (invalid tokens carry NaN reflectance, multiplied by a zero weight); RA-H2 band masking can strip every band of a token and the context is then refused; RA-M1 the run manifest lacks learning rate, patience, epoch limit, command line, input paths and peak memory. None is fixed. Internal checks before that review: static physics rules applied to every touched RADIANT file (no open finding), scalar-ledger audit PASS, 205 tests (113 RADIANT package, 80 aux and Stage-1, 12 FAO-56; 200 pass in a clean checkout and 5 are skipped there because they read the owner-local SRF files), evidence hashes 40 of 40 in the committed report, which the auditor's rerun reproduces as 35 of 35 plus 5 by hand (RA-L1). The verdict covers `1101853` only, not the three later commits of the branch |
| Stage-1 weather and ET0 | **pass** | u2 contract verified; ET0 consistent with FAO-56 Eq. 6 on 32 of 32 fields (`stage1_wind_u2_v1.md`, `stage1_fao56_et0_crosscheck_v1.md`). The 32 fields share three temperature series, one wind series and one precipitation series, so the independent evidence is three series; bias and RMSE are the binding criteria (the correlation criterion alone would pass the wrong wind contract); the rule's pre-specification is the implementing agent's attestation, which git cannot confirm (auditor RA-L8) |
| Split | **not locked** | Polygon-measured proposals exist; `owner_authorized=false`, `locked=false`. Between-farm dependence is not organised by distance (`radiant_split_proposal_v2.md`) |
| Training objective | **two defects found and fixed** | Since `c401061` the masked-observation term compared zeros with the observation, and a hidden token's reflectance reached the contamination head (ARCHITECTURE RAD-10, RAD-11). Model version `radiant-0.2-experimental` |
| Real-data training and matched baselines | **wired, not run, and unable to train as reviewed** | `run_real_training.py` and `run_matched_baselines.py` refuse an unlocked split. The auditor showed that the objective is NaN on a real-shaped chunk and that band masking produces a refused context (RA-H1, RA-H2): the dry run builds an inventory and never calls the model or the loss. No real-data metric exists |

Consequences for claims:

- Twin results produced between `c401061` and this fix used a masked term that did not reconstruct hidden tokens. They do not describe the registered pretext and should not be quoted as such.
- The optically decoded observation is an emulator of PROSAIL-SAIL. A residual between prediction and observation is not evidence that the physical operator is wrong.
- The real-data training path must not be handed over for a run before RA-H1, RA-H2 and RA-M1 are fixed and the corrected commit has a fresh auditor verdict.
- Nothing in this section changes the claim policy below.

## Claim policy

- CI PASS means the software contracts and regression tests pass.
- It does not imply PROSAIL oracle accuracy, parameter identifiability, crop-model validity, field skill, or real-data performance.
- No RADIANT real-data training, locked holdout evaluation, or scientific closeout is authorized by this protocol.
