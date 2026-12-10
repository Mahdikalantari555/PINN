# PINN Agent Skills

Curated skills for this repository's scientific workflow. Skills load on demand; package examples are guidance, **not installation requests**.

## Local authoritative skills
- `physics-research-first`: research, derivation, evidence dossier and falsification gates before physical changes.
- `physics-integrity-audit`: static/runtime audit after implementation and before training or metric reporting.
- `fast-anything`: profile → record → port → replay-verify → enable → whole-workload benchmark. Use synthetic/sanitized call records only.

## Curated upstream skills

| Skill | PINN use |
|---|---|
| `remote-sensing` | HLS/Landsat/Sentinel optical/SAR products, QA, compositing |
| `geospatial-analysis` | CRS, GeoJSON, raster grids, masks, zonal statistics |
| `scientific-computing` | NumPy/SciPy/Numba/xarray numerical workflows |
| `scientific-data-management` | Zarr/Parquet metadata, chunking, provenance |
| `ml-for-science` | Leakage-aware evaluation, grouped/time CV, calibration |
| `reproducible-research` | Seeds, environment capture, pipeline and artifact reproducibility |
| `experiment-design` | Minimal falsifiable experiments, controls, baselines, run diagnosis |
| `benchmark-and-baseline-selector` | Minimal vs suggested baselines for a precise claim |
| `reproducibility-audit` | Verify whether results can actually be regenerated |

Sources and license texts are retained under `skills/_licenses/`: SciAgent Skills (MIT), jurgendn/agent-skills (MIT), EL4CTEO/fast-anything (MIT OR Apache-2.0). Upstream content keeps its original attribution/frontmatter.

## PINN routing
1. Equation/state/forcing/observation operator/physics loss → read both local physics skills first.
2. HLS/S1 ingestion and sensor semantics → remote-sensing + geospatial-analysis.
3. Zarr schema/chunking/provenance → scientific-data-management.
4. Model comparisons or synthetic-to-real claims → experiment-design + benchmark selector + ml-for-science + reproducibility-audit.
5. CPU bottleneck → scientific-computing first; fast-anything only after representative profiling.

## Constraints
- These skills never override `AGENTS.md`, `ARCHITECTURE.md`, OpenSpec, G0–G3, owner authorization, or staged-data rules.
- No dependency is installed or added to core just because a skill mentions it.
- Do not use cloud APIs, external data, or GPU-only workflows by default. PINN is CPU-first and data access is gated.
- Verify current APIs, versions, license, product level, units and sensor metadata before adapting examples.
