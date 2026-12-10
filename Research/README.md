# PINN — Physics-Guided Growth Anomaly Detection (Research Notebook)

**Subject status:** EXPLORATORY — opened 2026-12-05 at the owner's request. No experiment
defined in this package has been run. Nothing in this package is a decision.
**Relationship to other subjects:** `CropStress/` stays the active primary subject and
`SSL_Proposal/` the frozen historical record. This package holds (a) a review of an external
"physics-informed self-supervised" proposal, (b) full-text notes on two papers, and (c) the
basis for a small set of controlled experiments that would test the proposal's one untested
claim. It does not edit `CropStress/01_Open_Questions_Register.md`.
**Companion implementation:** `../../thesis_implementation/` (`src/ssl_anomaly/physics_hybrid/`,
`docs/findings/29_physics_hybrid_v2_fixed.md`).

**Data contract (owner decision 2026-12-06):** the only data source of this repository is `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`. **Revision (owner, 2026-12-06, supervisor consultation): staged contract — Stage 0 = the zarr alone; Stage 1 = declared weather extension; Stage 2 = declared Sentinel-1 extension (see `../AGENTS.md`). Documents below that say S1/weather are simply out predate the revision and are kept as record.**
Documents written before that date mention other sources; each carries a correction block dated
2026-12-06.

---

## Why the folder is called PINN and the documents say "physics-guided"

The folder name is the owner's choice. The documents call the method family **physics-guided**
or **process-constrained**, for two reasons. First, nothing here solves or penalises a
differential equation: the relations involved are an empirical crop-coefficient curve
(FAO-56) and a light-use-efficiency canopy model, which Willard et al. (2022) class as
hybrid / residual modelling rather than physics-informed learning in the PINN sense.
Second, no equation residual exists to enforce on the data: the relations involved are empirical
growth relations, and the evapotranspiration products an ET constraint would need are not part of
this repository's data.

## Documents

| File | Purpose | Status |
|---|---|---|
| `01_Review_of_Physics_Informed_SSL_Proposal.md` | What the external proposal says, the reviewer's verdict, the project evidence that bears on it, and the data facts checked on 2026-12-05 | Written 2026-12-05; owner has not decided |
| `02_Paper_Notes_AgriPINN.md` | Full-text note on Shi et al. (2026), *Smart Agricultural Technology* 15:102539 | Peer-reviewed; supervised biomass regression; limited transfer |
| `03_Paper_Notes_DatePalm_Preprint.md` | Full-text note on Mujeeb (2026), SSRN 6889918, with a verification log of what was checked in the PDF | Unreviewed preprint; **do not cite as evidence** |
| `04_Experiment_Basis.md` | Question, hypotheses, arms, readouts, statistics, decision rules and compute for the experiments that would settle the open claims | **Suspended 2026-12-06** under the single-source data contract (it needs the 490-field archive); design record only, nothing implemented |
| `05_Design_Spec_Soft_Phenology_Residual_Anomaly.md` | First full design specification; retained as the v1 review record | **Superseded 2026-12-05** by reviewer critique; nothing implemented |
| `06_Design_Spec_v2_Identifiable_Physics_Guided_Baseline.md` | Revised specification: segment-based HSMM, prior/posterior phenology split, latent biomass state, spatial context as readout only, daily dynamics with sparse observations, two calibration outputs, and a small identifiable M0 baseline first | Written 2026-12-05; OPEN, design only, nothing implemented |
| `07_Technical_Review_v2.md` | Independent adversarial review of v2 on identifiability, probabilistic correctness and archive estimability; findings F1–F5, C1–C5, D1–D8 | Written 2026-12-05; review only, **v2 not approved for implementation** |
| `08_Phenology_Module_Acceptance_Gate.md` | Records the owner's proposal that exact cycle extraction is not a prerequisite; AC-01–AC-20, a repaired Causality Invariance Test, three capability levels, phased plan, and seven review corrections R1–R7 | Written 2026-12-05; design record only, gate not passed, no implementation |
| `00_Knowledge_Source_PI_SSL_GRU_Vision.md` | Owner PI-SSL-GRU vision captured as knowledge source, reconciled with current data availability | Captured 2026-12-05; background only, not an approved spec |
| `09_Research_Question_Prompt.md` | Handover prompt for data-constrained M0 design plus external LLM answer | Written 2026-12-05; answer recorded, not validated |
| `10_LLM_Handover_Prompt_PINN_M0.md` | Handover prompt requiring non-deferred PINN M0 with S1 + scaled `lwir11`; includes external LLM answer | Written 2026-12-05; answer recorded, not validated |
| `11_Synthesis_M0_Review_And_Decision.md` | Critical synthesis of answers against review/gates/data reality; M0 candidate accepted with revisions, not execution-approved | Written 2026-12-05; research-only decision record |
| `12_Early_Warning_Proposal.md` | Design proposal for a staged Physics-Informed State-Space Early Warning model (pre-visual red-edge/SWIR/thermal cues, irregular-$\Delta t$ single-date coherence, causal nowcast vs true forecast risk, optional Stage-1 IMW `LST → CWSI_LST`) | Written 2026-12-06; `[design-only]` proposal, not execution-approved |
| `13_External_Search_Literature_Log.md` | Curated log of external literature searches with exact URLs/DOIs (PGML/PINN, continuous-time state-space & SDE/Kalman, robust dual-filter CST+SPRT, HLS thermal / IMW LST, Open-Meteo, Khuzestan sugarcane phenology & SWIR harvest separation) | Written 2026-12-06; reference log only |
| `14_PISSM_Mathematical_Formulation.md` | Frozen `[design-only]` continuous-time 3-state `PISSM` equations (`B, φ, s` + causal cycle vigor `α_{f,c}`), irregular-`Δt` dynamics, `Stage0/1`, 57 dual-sensor L30/S30 handling, dual-filter 1-date `CST+SPRT`, harvest/fallow gates, two-level spatial aggregation, `D1` table, `EnKF` comparator note, CPU worker plan & OpenSpec sync checklist | Written 2026-12-06; `[design-only]`, `G0` approved |
| `15_Evaluation_Protocol_And_Preregistration.md` | Owner-frozen pre-registration values (`2026-12-06`), `R1–R7`/`F1–F5`/`C1–C5` & provenance audit, analytical `D1` scale-invariance proof, sparse likelihood calculus, staged pixel/zonal tensor schema, and falsifiable `LOFO/LOYO` + injection/ablation/gate (`G0–G5`) protocol | Written 2026-12-06; `FROZEN BEFORE EXECUTION` (`G0` approved, `G1` pending) |
| `16_Local_Zarr_QC_Report.md` | Direct read-only zarr QC (`§A`): fmask bits/water behaviour, `lwir11` seasonal BT + `2-px` erosion counts, `57` dual `L30/S30` band offsets, and `Δt`/`valid_frac` distributions — reproducible via `cycles/local_zarr_qc.py` | Written 2026-12-07; measured on local zarr, no fabrication, no diagnostic execution (`G1` still pending) |
| `17_OpenSpec11_Sibling_CrossCheck.md` | Requirement-by-requirement comparison of the sibling `physics-hybrid-growth-anomaly-study` spec against this change's `external-capability-delta.md`: agreements kept/strengthened and four deprecated assumptions that must not transfer | Written 2026-12-07; `[design-only]` documentary cross-check, read-only, no cross-repo edit |
| `18_Stage1_Weather_Fetch_Plan_and_G1_Request.md` | Declared Stage-1 sources/contracts (`ERA5-Land/IFS` `w_{≤t}`, `Previous Runs` `IFS HRES` `1–7 d` from Mar 2024), provenance-first fetch procedure, owner open questions, and the read-only `D2–D8` G1 authorization request | Written 2026-12-07; `[design-only]` plan — no data fetched in sandbox |
| `19_Open_Questions_Tentative.md` | Living open-questions register: owner tentative answers Q1–Q5 (2026-12-07, all non-definitive/revisable), Q6–Q8 still open; stays open permanently | Created 2026-12-07; `OPEN`/`TENTATIVE` |
| `20_G1_Authorization_2026-12-07.md` | Records owner's explicit **G1 Option A grant** (2026-12-07): read-only Stage-1 fetch + D2–D8 diagnostics + signed G2 report; no G2/G3 implied; L2 ceiling unchanged | `G1` granted; **not executed in sandbox** |
| `21_G2_Feasibility_Report.md` | Full 32-field D2–D8 diagnostics (2026-12-08 regenerated evidence, frozen thresholds): D2/D3/D5-G4/D7-D8/G5 FAIL; D4/D6/AC-16 PASS(owner-ratify) | Superseded morning report kept for record |
| `22_Stage1_Weather_Fetch_Report.md` | Stage-1 weather fetch record (Open-Meteo ERA5/ERA5-Land/IFS + Previous Runs), 32/32 fields verified, git-ignored outputs | Done 2026-12-07; not G2 evidence |
| `23_G2_Owner_Decision_2026-12-08.md` | **Owner G2 verdict: `PISSM-Full` NOT ADMITTED** on this estate; all FAIL gates rejected; D4/D6/AC-16 machine comparisons ratified; mandated fallback **`DOY/AGDD + OU → A2`** (`15_` §5.5); `G3` FORBIDDEN; thresholds untouched; L2 ceiling | Decision recorded 2026-12-08 |
| `24_APSIM_Deep_Dive.md` | Deep research on APSIM (architecture, sugarcane port, validation boundary = calibration population, licence = custom non-commercial GUGL): process reference & synthetic-storyline generator only; any use owner-gated and post-Stage-3; no code/gates changed | Design-only; grants nothing |
| `25_Physics_Informed_Sugarcane_Growth_Model_Spec.md` | Owner-attached Technical Research Specification (2026-12-08), verbatim: physics-informed growth-state/dynamic model (Layer 1 observation -> Layer 2 physics-informed growth modeling -> Layer 3 flexible applications); core independent of downstream tasks; includes capability map, limitations, ablation design | Design-only; anchors thesis re-scope; grants nothing |
| `26_Weather_And_Architecture_Plan_2026-12-08.md` | Plan: weather per ERA5 cell (multi-point Open-Meteo), causal VPD/dew point, Ahvaz dew-point bias correction; two-scale state-space architecture and ablations | Plan only; no code changed |
| `27_LitReview_Hybrid_MultiOutput_Crop_Models.md` | Lit review: differentiable/hybrid crop models with many outputs from one physical state; recommended CPU-only sugarcane design | [F]/[A]/[M] evidence labels; [M] numbers need PDFs |
| `28_LitReview_Crop_Generic_Transfer.md` | Lit review: one model across sugarcane, rice, wheat, canola; crop parameter priors; transfer evaluation (`crop_params/` holds WOFOST yaml + AquaCrop defaults) | Priors, not constants |
| `29_LitReview_PixelDate_Stress_LabelFree.md` | Lit review: expected-vs-observed pixel×date stress, Khuzestan/Amirkabir CWSI work, label-free evaluation protocol E1–E7 | Synthesis is a proposal |
| `34_Physics_Integrity_Fix_Plan.md` | 2026-12-09 review: root cause, fix steps F0–F10 for defects D1–D13 (ARCHITECTURE.md §6), twin identifiability test, retraining rule | Plan; model code unchanged |
| `42_Stage0_Pixel_Level_Audit_HLS_S1_FA.md` | 2026-12-10 read-only pixel-level audit of the 996-scene MPC archive behind the Stage-0 zarr: array contract, grid mismatch (143 scenes at 29.9055 m), `lwir11` unit chain, Fmask/AOT decoding, physical ranges, S1 RTC verification, deviations D1–D10, reproduction commands | `[data-contract]`; grants no L1/L2/L3 claim and authorises no S1 use |

*Table 1. Contents of the package. Source: this repository.*

Documents `00`, `01`, `04` to `11`, `../AGENTS.md`, `../todo.md` and the openspec change carry a
*Data contract correction (2026-12-06)*.

## Evidence at a glance

**External evidence.** The numbers below are results of the 490-field Landsat study in
`../../thesis_implementation/` (finding 29 and related). That archive is not part of this
repository's data (owner decision 2026-12-06): nothing here is derived from the zarr or can be
reproduced from it. The numbers are kept because design decisions in this package rest on them.

Every number below is an **L2** result: synthetic perturbations on the real archive, no stress
ground truth. "AUPRC" is mean average precision over four perturbation families; "lift" is
that mean minus the chance level (mean positive rate 0.0751).

| # | Statement | Value | Source |
|---|---|---|---|
| E1 | Hybrid arm beats the pure causal GRU | AUPRC 0.0927 vs 0.0794; Δ +0.0133, 95 % t-interval over 3 seeds [+0.0038, +0.0228] | `summary.json` of run `8e99f51c`; finding 29 |
| E2 | Hybrid arm against the strongest simple baseline | 0.0927 vs 0.0914 (`E1_gdd_phase`); Δ +0.0013, larger in 2 of 3 seeds | `summary.json`, computed 2026-12-05 |
| E3 | Early-warning family (gradual growth stall, 216 events) | event detection 0.116 (hybrid, delay 65 d) vs 0.565 (`E1_gdd_phase`, delay 39 d) | `summary.json`, computed 2026-12-05 |
| E4 | Soft physics loss | hybrid − no-loss ablation = 0.0000; physics terms ≤ 0.2 % of the training loss | `summary.json`, computed 2026-12-05 |
| E5 | Offline (bidirectional) protocol | hybrid 0.1017 vs pure GRU 0.1036; tied | `summary.json` |
| E6 | Detection floor in the severity protocol | MDM80 above S6 for every deep arm; best detection 0.456 at S6/SAVI (≈ 6.1 × MAD) | findings 25 and 18 |
| E7 | Phenological delay | every causal arm at or below chance (lift −0.013 to −0.028) | `summary.json`, computed 2026-12-05 |

*Table 2. Evidence this package rests on. Sources: `../../thesis_implementation/data/studies/physics_hybrid_growth/real_v1/summary.json` (git `8e99f51c`), `../../thesis_implementation/docs/findings/25_patch_full_v2_fixed_protocol.md`, `../../thesis_implementation/docs/findings/18_severity_reanchor_results.md`.*

## Binding rules for this package

1. **No number without an artifact.** Each value names the file it came from. Numbers that
   exist only in a session record are labelled as such.
2. **Claim ceiling L2.** Synthetic sensitivity is not stress detection. The word "stress" is
   not used for any output of these experiments.
3. **No ET-family variable exists in the data.** `LST`, `ETa` and `CWSI` are not in the zarr, so
   no arm of this repository can use them. The external 490-field study excluded them by design
   (`thermal_and_eta_inputs: excluded_by_design_anti_circularity`); see `01_` §5.
4. **One openspec change per experiment**, in `../openspec/`, before any
   code. Long runs are handed to the owner as exact commands after unit tests and `--smoke`.
5. **OPEN stays OPEN.** Naming an experiment here is not a decision to run it or to make
   this line the thesis core.

## Open decisions for the owner

None of these is recorded anywhere else yet.

- **D1 — Scope.** Is the physics-guided line the thesis core, or one chapter beside the
  CropStress multi-method benchmark? `CropStress/` has been the active primary subject since
  2026-12-04.
- **D2 — Register.** Three questions belong in `CropStress/01_Open_Questions_Register.md` if
  the line is kept: (F1) does a soft process constraint add detection value without a
  structural anchor; (F2) is the hybrid's gain due to process physics or to cycle-phase
  conditioning; (F3) does the ET-consistency residual carry information not recoverable from
  vegetation indices and phase. F3 is withdrawn under the single-source data contract (no ET
   products in the zarr). F1 and F2 are **not** written to the register.
- **D3 — Minimum effect sizes** in `04_Experiment_Basis.md` §6 are proposals and must be fixed
  by the owner before any run.
- **D4 — Report corrections** in `thesis_implementation` that follow from this package
  (finding 29's headline and contrasts; the stale wall-time estimate in the runbook; the
  unchecked task 3.5 in the archived change). Listed in `01_` §11; not applied.

## Not in this package

- The original proposal text (pasted into chat on 2026-12-05, in Persian); only a summary is kept in `01_`.
- The two PDFs, which stay in `/home/mahdi/RS/Thesis/new_papers/` (PDFs are never committed here).
- Any result of Experiments X0–X3.
- Any data other than the zarr (owner decision 2026-12-06).
