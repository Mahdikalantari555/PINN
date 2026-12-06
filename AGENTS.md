# AGENTS.md — PINN (Physics-Guided Growth Anomaly, Research + Implementation)

Scope: `/home/mahdi/RS/Thesis/PINN` is the working repo for a physics-guided/process-constrained growth-anomaly line on sugarcane remote sensing (Khuzestan, 32 fields). It is a **research notebook + future PINN implementation/experiments** (owner decision 2026-12-05). It is not `../thesis_implementation` (main `ssl_anomaly` codebase) and not `../thesis_research/SSL_Proposal` (frozen record). Read `/home/mahdi/RS/Thesis/AGENTS.md` for project-wide rules; this file adds PINN-specific constraints.

## Truthfulness Contract (Binding)

- **No fabricated results/claims.** Never invent metrics, labels, citations, data, or experimental outcomes. Unknown/missing = `absent`/`unknown`; cite artifact paths for every number.
- **Claim-level labeling.** Tag claims as `design-only`, `unvalidated`, or evidence level (L1-L5 per parent AGENTS). Do not call synthetic sensitivity "stress detection/diagnosis"; do not upgrade proxy evidence to ground truth.
- **Challenge weak premises before building.** Flag leakage, circularity, proxy-vs-truth gaps, train/test contamination, and agronomic/statistical mistakes explicitly (file:line, impact, fix). "PINN/physics-guided" here means process-constrained/residual (GDD/FAO-56/light-use style), not PDE-solving PINN and not "physical consistency" against model-derived products.
- **Reproducibility minimum.** For any produced result, record command, env, seed(s), data paths, git SHA, and output paths; prefer executable evidence over prose.

## Data (Critical)

- **Single data source (owner decision 2026-12-06): `/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`, and nothing else.** Do not read, list as an input, or depend on any other data: METRIC products (ETa, ETrF, CWSI, LST, LAI, Rn/H/LE/G), the 490-field Landsat archive and its cycle tables, weather or ERA5 of any kind (temperature, ET0, VPD, radiation, precipitation), Sentinel-1 VV/VH, the raw MPC GeoTIFF archive and its `manifest.csv`, farm attribute tables (variety, age or ratoon class), or harvest/irrigation/ECe/biomass/yield labels. No validated cycle boundaries exist.
- **What the zarr holds:** HLS v2 L30+S30, EPSG:32639, 30 m, 100x164, 2020-01-05..2025-12-30; group `L30` 315 scenes (7 bands incl. `lwir11`), group `S30` 317 scenes (10 bands), 57 dual-sensor dates (575 unique dates). `data` is already sr_scaled reflectance, `lwir11` is stored verbatim, `fmask` is bit-packed HLS QA stored as float32 (cast to uint8 before bit tests; 255 = nodata). Scene metadata (`time`, `bands`, `item_id`, `cloud_fraction`, `scene_res`, `resampled_to_grid`, `status`) is inside the zarr.
- **Farm boundaries are the one auxiliary file.** The zarr is bbox-clipped, not polygon-masked, and its own attributes name the boundary geometry (`grid.roi`, with sha256). Use that file for geometry only; its attribute columns are not data of this repo.
- **Upstream provenance is not a data source.** The zarr attributes record where it was built from; that archive and its manifest must not be opened. Weather is not an extension that can be declared: that option was withdrawn on 2026-12-06.

## Environment & Commands

- Use `geo` micromamba only: `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 ...` (Python 3.11.18). Never system Python. Machine is CPU-only (i7-12700H, 23 GiB RAM, no GPU); keep jobs CPU-friendly and bounded.
- No test/lint suite exists in this repo yet. If you add Python code, add `pytest` tests and run them in `geo` before claiming done; run smoke before any longer job.
- Verified local commands (run from `/home/mahdi/RS/Thesis`):
  - Cycle extraction smoke: `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/extract_cycles.py --smoke 3 --out-dir /tmp/opencode/pinn_smoke`
  - Full cycle extraction (~45 s, 32 fields, overwrites `PINN/cycles/` outputs): `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/extract_cycles.py`
  - Spatial coherence audit (read-only): `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/spatial_check.py`
- Long runs (>~2 min): do not launch yourself; after smoke passes hand the owner an exact command with cwd/env/args/expected time/output paths. Use `--resume` for resumable jobs.

## Repo Map & Boundaries

- `Research/` — design/review notes (`01`-`09`, `README.md`). `Research/09_Research_Question_Prompt.md` is the LLM handover prompt; keep it consistent with the data constraint.
- `cycles/` — reproducible HLS 32-field extraction (`extract_cycles.py`, `detect_savi.py`, parquet/json/md/png outputs). Subset-specific; not the deployed v2 detector.
- `openspec/` — spec-driven research gates (`openspec/config.yaml`: no production implementation/detector/checkpoint changes in research gates; exact cycle extraction is not an M0 prerequisite).
- `Papers/` — local paper assets (PDFs/gitignored patterns apply). Do not cite unread/unverified papers as evidence.
- Reuse from `../thesis_implementation/src/ssl_anomaly/` only by explicit import/path; do not silently modify thesis_implementation or `../Data`. New PINN implementation code belongs here when it is PINN-specific; shared/production pipeline changes belong in thesis_implementation via its own openspec/tests.

## Scientific / Data Traps

- `cycles/` boundaries are **unvalidated** and spatial checks contradict reviewed examples (field 191 2022-11-01, field 192 2021-05-05). Never treat cycle tables as ground truth or stress labels; unresolved intervals are evidence, not cycles.
- HLS `lwir11` is sr_scale-recovered TOA brightness temperature (`BT_K = (raw / 0.0001) * 0.01 + 273.15`), **not LST**; no emissivity/atmospheric correction available.
- 57 dual L30/S30 same-day observations must be collapsed/weighted, not double-counted; hold out both sensors together in splits.
- Zarr is bbox-clipped, not polygon-masked. Apply `Farms_subset.geojson` mask + 1 px erosion and `valid_frac`/Fmask rules before aggregation.
- S1-S4 states are VI-progress derivations, not observed phenology/stress. Candidate boundaries can be the anomaly signal, not segmentation truth.
- No ground-truth stress labels exist; evaluation must be honest about L2 ceiling (synthetic perturbation / leave-field-out / leave-time-out / spatial coherence), with circularity guards.
