# AGENTS.md — PINN (Physics-Guided Growth Anomaly, Research + Implementation)

Scope: `/home/mahdi/RS/Thesis/PINN` is the working repo for a physics-guided/process-constrained line on sugarcane remote sensing (Khuzestan, 32 fields). The thesis core (owner decision 2026-12-08) is **Physics-Informed Modeling of Sugarcane Growth Dynamics and Crop Condition Using Multi-Sensor Satellite Time Series and Meteorological Data**; early-warning/stress detection is only an optional Layer-3 application module (see `Research/25_` and `openspec/changes/physics-informed-growth-model/`). The earlier **stress detection** framing and the 2026-12-08 `G2` verdict (`PISSM-Full` not admitted; fallback A2) remain recorded and unchanged; per supervisor instruction this line explores what physics-based/process models can contribute to stress detection (and what they require). It is a **research notebook + future PINN implementation/experiments** (owner decision 2026-12-05). It is not `../thesis_implementation` (main `ssl_anomaly` codebase) and not `../thesis_research/SSL_Proposal` (frozen record). Read `/home/mahdi/RS/Thesis/AGENTS.md` for project-wide rules; this file adds PINN-specific constraints.

## Truthfulness Contract (Binding)

- **No fabricated results/claims.** Never invent metrics, labels, citations, data, or experimental outcomes. Unknown/missing = `absent`/`unknown`; cite artifact paths for every number.
- **Claim-level labeling.** Tag claims as `design-only`, `unvalidated`, or evidence level (L1-L3 per parent AGENTS; rebuilt definition in `Research/35_Validation_Ladder_Rebuilt_FA.md`). Do not call synthetic sensitivity "stress detection/diagnosis"; do not upgrade proxy evidence to ground truth.
- **Challenge weak premises before building.** Flag leakage, circularity, proxy-vs-truth gaps, train/test contamination, and agronomic/statistical mistakes explicitly (file:line, impact, fix). "PINN/physics-guided" here means process-constrained/residual (GDD/FAO-56/light-use style), not PDE-solving PINN and not "physical consistency" against model-derived products.
- **Reproducibility minimum.** For any produced result, record command, env, seed(s), data paths, git SHA, and output paths; prefer executable evidence over prose.

## Physics Integrity Gate (Binding, added 2026-12-09)

Added after the 2026-12-09 review found target leakage, locked stress factors, unit/time mismatch, a learnable physics gain and train-set scoring in `scratch/train_real_pinn.py` despite a passing gradient test (`Research/34_`). Applies in **both** execution profiles to any code that defines a model, a physics RHS, a loss or an evaluation.

1. **Run the gate before** handing the owner a training command, before committing model/loss/eval code, and before writing any metric to `done.md`/`MEMORY.md`/`Research/`: `python -X utf8 scratch/audit/physics_audit.py` (static rules R1–R8) and the model's pytest using `scratch/audit/physics_contract.py` (C1 target independence, C2 stress sensitivity, C3 units, C4 physics not gated, C5 split disjoint). Procedure: `skills/physics-integrity-audit/SKILL.md`.
2. **Open HIGH finding = stop condition** (same weight as the four stop conditions below). Waive only with `# audit-ok: R<n> <scientific reason>` on the line; convenience reasons ("smoke", "for now", "placeholder") are rejected.
3. **Independent review:** before training or reporting, invoke the read-only `physics-auditor` agent (`agents/physics-auditor.md`; copy to `.opencode/agent/`). Its verdict `READY TO TRAIN` is required; the implementing agent may not self-certify.
4. **A passing gradient test is not evidence of correct physics.** Never cite it as such.
5. **`ARCHITECTURE.md` is the architecture source of truth.** Update its component table, equations/units, data flow and Defect Register in the same commit as any model change; append to its change log. Code that disagrees with ARCHITECTURE.md is a defect.
6. **Every reported number** names its held-out split and the strongest baseline run in the same harness (for NDVI gap-fill: calendar interpolation, MAE 0.0191635, `done.md`).
7. Any new defect class found in review becomes a new audit rule with positive/negative tests.

## Physics Research-First Gate (Binding, added 2026-12-10)

Before an agent implements, modifies, or claims correctness for any physical equation, process, observation operator, physical prior, or physics-informed loss, it MUST read `skills/physics-research-first/SKILL.md`. This is a pre-implementation gate and applies to both Light and Heavy profiles.

1. Research primary/authoritative sources and independent validation; record sources actually inspected, equation/page/section, assumptions, and domain of validity.
2. Create/update `Research/physics_registry/<module>.md` with equation, symbol definitions, units, observed/forcing/latent/proxy status, parameter bounds and provenance, numerical method, uncertainty, identifiability, and falsification tests.
3. Perform dimensional analysis and define tests for bounds, limiting cases, signs/monotonicity, conservation/closure, numerical stability, reference parity, and identifiability before writing the kernel.
4. Unknown units, unsupported inputs, missing forcing, unidentifiable parameters, absent geometry/SRF, or unverified assumptions are blockers—not invitations to insert plausible constants. Keep an unvalidated hypothesis disabled and clearly labelled.
5. A gradient/autograd test proves only differentiability; it does not prove physical correctness or scientific validity.
6. Sensor observation operators must use verified product level, band/SRF, geometry, QA, polarization, and linear/log conventions. HLS L30/S30 and Sentinel-1 are not interchangeable inputs.
7. No physical implementation may bypass the existing G0–G3/data authorization rules. A task in an OpenSpec is not permission to access or train on real data.
8. The evidence dossier and tests must be reviewed before implementation; after implementation, the existing Physics Integrity Gate and independent `physics-auditor` verdict remain mandatory before training/reporting.

A missing dossier or failed scientific review blocks the physical change. This rule is intentionally stronger than a code review checklist: no agent may self-certify its own physical formulation. Until the diff-based CI/PR guard is implemented, this is a binding agent/reviewer rule rather than an unbypassable GitHub merge check; do not claim technical enforcement is active.

## Execution Profiles (Light by Default)

Added 2026-12-07 to keep rigor proportional to risk. The Truthfulness Contract above stays binding in **both** profiles; this section only controls how much process ceremony a task needs.

**Default = Light profile** for scratch work, synthetic experiments, plots/visual outputs, docs, lint/typo fixes, and small read-only QC scripts:
- Use reasonable judgment and sensible defaults; do not stop for style nits, harmless warnings, or cosmetic deviations. Log them and continue.
- Still required: real `pytest`/smoke for code behavior, no fabricated outputs/numbers, claim labels (`design-only`/`unvalidated`/evidence level), citation of artifact paths for numbers, smallest useful diff, outputs untracked.
- Gallery/HTML/manifest for local viewing is fine; it is never committed. A `PROJ`-warning or a known ±K BT aggregation note is logged, not fatal — only *silent* acceptance is forbidden.

**Heavy profile** for anything touching real data diagnostics or gates: Stage-1 weather fetch, Zarr diagnostics `D2–D8`, `G4/G5`, `Research/21_` feasibility report, and any wording implying model acceptance:
- Requires the recorded owner scope (`Research/20_`), a run manifest (command/env/seed/hashes), fail-closed aborts, no threshold lowering, full D2–D8 evidence before `G2`.

**Stop conditions (both profiles) — only these, everything else is warn-and-log:**
1. Integrity/provenance broken: hash mismatch, wrong input file, silent fallback/NaN-filling, unseeded nondeterminism in a claimed result.
2. Boundary violation: writes to `thesis_implementation/`, `cycles/`, Stage data, checkpoints/detectors/splits; production edits outside an authorized change.
3. Claim violation: synthetic called stress detection on real fields; `G1/G2/G3` implied without the recorded owner decision; L2 ceiling broken; Stage-1 forecast relabeled from 2020–2023 `0h`-stitched/reanalysis as `true_forecast_risk`.
4. Data contract violation: METRIC-as-input, LAI, Landsat ST_B10, upstream archive opened as a silent source.

**Scratch PR checklist (short):** (1) which user-visible problem does this solve? (2) what test proves it? (3) what is the claim boundary? (4) outputs untracked? (5) what was skipped/not checked? If these five are answered, the PR is acceptable to review; no extra ceremony needed.

## Data (Critical)

- **Staged data contract (owner revision 2026-12-06, superseding the earlier same-day single-source-only restriction).** The verified Stage-0 source is `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr` alone. Two declared extensions are admissible **when explicitly added with provenance before use** (source, resolution, coverage, units/scale, alignment — and labelled by stage in every output): **Stage 1 — weather** (daily Tmax/Tmin/Tmean, humidity/VPD, precipitation, radiation, wind; station network or ERA5-Land reanalysis) enabling thermal-time/AGDD forcing, FAO-56 ET0 and dual-Kc soil-water balance, and process-model drivers; **Stage 2 — Sentinel-1 GRD VV/VH** (event-time, per-orbit handling) for SAR structure/waterlogging features. Until an extension is actually added and verified it stays `absent` and no result may assume it. Still absent until separately declared: ready-made METRIC products as inputs (ETa, ETrF, CWSI, LST — model-derived products must never be both input and validation reference), the 490-field Landsat archive and its cycle tables, the raw MPC GeoTIFF archive and its `manifest.csv` as a silent data source, farm attribute tables (variety, age or ratoon class), and harvest/irrigation/ECe/biomass/yield labels. No validated cycle boundaries exist.
- **What the zarr holds:** HLS v2 L30+S30, EPSG:32639, 30 m, 100x164, 2020-01-05..2025-12-30; group `L30` 315 scenes (7 bands incl. `lwir11`), group `S30` 317 scenes (10 bands), 57 dual-sensor dates (575 unique dates). `data` is already sr_scaled reflectance, `lwir11` is stored verbatim, `fmask` is bit-packed HLS QA stored as float32 (cast to uint8 before bit tests; 255 = nodata). Scene metadata (`time`, `bands`, `item_id`, `cloud_fraction`, `scene_res`, `resampled_to_grid`, `status`) is inside the zarr.
- **Farm boundaries are the one auxiliary file.** The zarr is bbox-clipped, not polygon-masked, and its own attributes name the boundary geometry (`grid.roi`, with sha256). Use that file for geometry only; its attribute columns are not data of this repo.
- **Upstream provenance is not a data source.** The zarr attributes record where it was built from; that archive and its manifest must not be opened as a silent input. Declared Stage-1/Stage-2 extensions (weather, Sentinel-1) need their own provenance record and verification; they are not inherited from the zarr's upstream archive. (Revision 2026-12-06: the earlier withdrawal of the weather-extension option is superseded — see the staged data contract above.)

## Environment & Commands

- Use `geo` micromamba only: `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 ...` (Python 3.11.18). Never system Python. Machine is CPU-only (i7-12700H, 23 GiB RAM, no GPU); keep jobs CPU-friendly and bounded.
- No test/lint suite exists in this repo yet. If you add Python code, add `pytest` tests and run them in `geo` before claiming done; run smoke before any longer job.
- Verified local commands (run from `/home/mahdi/RS/Thesis`):
  - Cycle extraction smoke: `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/extract_cycles.py --smoke 3 --out-dir /tmp/opencode/pinn_smoke`
  - Full cycle extraction (~45 s, 32 fields, overwrites `PINN/cycles/` outputs): `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/extract_cycles.py`
  - Spatial coherence audit (read-only): `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/spatial_check.py`
- Long runs (>~2 min): do not launch yourself; after smoke passes hand the owner an exact command with cwd/env/args/expected time/output paths. Use `--resume` for resumable jobs.

## Engineering Discipline (Ponytail + Smart Parallelism)

Adapted from `DietrichGebert/ponytail` (`full` mode) and tailored to this CPU-only scientific workspace (`i7-12700H`, 23 GiB RAM):

- **Smallest complete change:** solve the verified task with the least new code. Skip unrequested abstractions, wrappers, config layers, boilerplate, or "for later" scaffolding; keep values in the native array/file form already used. Deletion beats addition. (Profile matters: Light tasks must not inherit the Heavy-profile ceremony — see Execution Profiles.)
- **Scope & root cause first:** before editing, read the task, callers, specs/gates, tests, and blast radius. When fixing a bug, inspect every caller and fix the root cause once in shared code.
- **Reuse before adding:** prefer existing repo helpers, Python stdlib, and already-installed `geo` packages (`numpy`, `scipy`, `xarray`, `zarr`, `pytest`); never add a dependency for a few lines.
- **Tests & explicit shortcuts:** every new non-trivial script/kernel/filter/parser must leave a fast `pytest` unit/smoke check runnable in `geo`. Any bounded approximation must carry a `# shortcut: <limit>, <upgrade trigger>` comment. Never cut trust-boundary validation, anti-leakage checks, data-contract guards, or data-loss protection.
- **Honest closing note:** end implementation/experiment replies with 1–2 lines stating what was skipped or not checked and any residual risk.
- **Living Memory & Task Ledger (`MEMORY.md`, `todo.md`, `done.md`):** keep `MEMORY.md` continuously updated whenever scope, data contracts, gates, architecture, or key decisions change. Keep `todo.md` **strictly for future/open tasks only** — whenever any item is completed (`[x]`), move it out of `todo.md` into `done.md` with its completion date and artifact path.
- **Agent & compute parallelism:**
  - *Agent workflow:* keep single-track or dependent steps in the main context; batch independent tool reads/searches together and launch `2+` parallel subagents only on genuinely disjoint tracks/files (never `1` subagent, never concurrent edits to the same file).
  - *Python/CPU execution:* vectorize pixel/time kernels in NumPy/SciPy first. Use worker pools (`ProcessPoolExecutor` over independent field/chunk partitions) only when vectorized runtime meaningfully benefits, pin `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` inside worker processes to prevent BLAS thread oversubscription, cap `max_workers` (`<= 6–8`), and chunk zarr reads within the 23 GiB RAM envelope.

## Repo Map & Boundaries

- `ARCHITECTURE.md` — living architecture record (components, equations+units, data flow, defect register, change log); see Physics Integrity Gate.
- `scratch/audit/`, `skills/physics-integrity-audit/`, `agents/physics-auditor.md` — physics-integrity gate (static audit, runtime contract, procedure, reviewer agent).
- `MEMORY.md`, `todo.md`, `done.md` — living project memory (always keep updated), future/open tasks (`todo.md` only), and dated completed-task ledger (`done.md`).
- `Research/` — design/review notes (`00`–`15`, `README.md`), including `12_Early_Warning_Proposal.md`, `13_External_Search_Literature_Log.md`, `14_PISSM_Mathematical_Formulation.md`, and `15_Evaluation_Protocol_And_Preregistration.md`. `Research/09_Research_Question_Prompt.md` is an older handover prompt kept consistent with the data constraint.
- `cycles/` — reproducible HLS 32-field extraction (`extract_cycles.py`, `detect_savi.py`, parquet/json/md/png outputs). Subset-specific; not the deployed v2 detector.
- `openspec/` — spec-driven research gates (`openspec/config.yaml`: no production implementation/detector/checkpoint changes in research gates; exact cycle extraction is not an M0 prerequisite).
- `Papers/` — local paper assets (PDFs/gitignored patterns apply). Do not cite unread/unverified papers as evidence.
- Reuse from `../thesis_implementation/src/ssl_anomaly/` only by explicit import/path; do not silently modify thesis_implementation or `../Data`. New PINN implementation code belongs here when it is PINN-specific; shared/production pipeline changes belong in thesis_implementation via its own openspec/tests.

## Scientific / Data Traps

- `cycles/` boundaries are **unvalidated** and spatial checks contradict reviewed examples (field 191 2022-11-01, field 192 2021-05-05). Never treat cycle tables as ground truth or stress labels; unresolved intervals are evidence, not cycles.
- HLS `lwir11` is sr_scale-recovered TOA brightness temperature (`BT_K = (raw / 0.0001) * 0.01 + 273.15`), **not LST**; no emissivity/atmospheric correction available. An energy-balance/CWSI route therefore requires derived LST plus Stage-1 weather — TOA BT alone, or a cohort-relative `ΔT` proxy, is not LST/CWSI evidence.
- Physics-based stress variables (e.g. `Ks`, ET deficit, canopy-temperature depression from FAO-56/AquaCrop/APSIM-style models or SEBAL/METRIC/TSEB) are **model-derived proxies**, not ground-truth stress labels. Never validate a model-derived product against itself or against products derived from the same forcing/model family (circularity); L3 (field) stress claims still require independent field evidence.
- 57 dual L30/S30 same-day observations must be collapsed/weighted, not double-counted; hold out both sensors together in splits.
- Zarr is bbox-clipped, not polygon-masked. Apply `Farms_subset.geojson` mask + 1 px erosion and `valid_frac`/Fmask rules before aggregation.
- S1-S4 states are VI-progress derivations, not observed phenology/stress. Candidate boundaries can be the anomaly signal, not segmentation truth.
- No ground-truth stress labels exist; evaluation must be honest about L2 ceiling (synthetic perturbation / leave-field-out / leave-time-out / spatial coherence), with circularity guards.
