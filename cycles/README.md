# PINN/cycles — HLS 32-field growth cycles (SAVI-led)

Reproducible extraction from
`Data/Processed/satellite/hls_farms_subset_2020_2025.zarr` (L30+S30, 2020–2025,
32 fields in `Data/RoI/Farms_subset.geojson`). Built 2026-12-05 in the `geo`
environment. No R, no phenofit/TIMESAT.

**Data (owner decision 2026-12-06): the zarr above is the only data source.** Farm-boundary
geometry comes from the file the zarr attributes name; no other archive, weather or Sentinel-1
is read.

> **SUPERSEDED INTERPRETATION — owner review 2026-12-05.** The cycle boundaries
> below are **not validated** and two reviewed examples are contradicted by the
> spatial check (`spatial_check_191_192.md`): the 2022-11-01 dip in field 191 and
> the 2021-05-05 dip in field 192 are short, spatially shared dips that recover,
> not defensible cycle ends. Do **not** feed these tables to a stress model as
> ground-truth cycle structure. See `thesis_implementation/todo.md` §7 for the
> open Soft-Phenology + AnomalyDetection architecture decision; the full design
> specification is `thesis_research/PINN/05_Design_Spec_Soft_Phenology_Residual_Anomaly.md`
> (design only, OPEN). No detector, model, or commit has changed on this critique.

## Run

```bash
cd /home/mahdi/RS/Thesis
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/extract_cycles.py
# smoke (3 fields, full time axis):
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/extract_cycles.py \
  --smoke 3 --out-dir /tmp/opencode/pinn_smoke
```

Full run ≈ 45 s, 32 fields. Outputs are overwritten in place; `provenance.json`
records wall time, hashes, parameters and limits.

## Method

`detect_savi.py` is a **subset-specific** detector adapted from the reviewed
design in `ssl_anomaly.phenology.mini`. It reads the zarr only and is **not** any detector
deployed elsewhere; no cross-archive parity is claimed.

1. Hampel-free Whittaker smoothing (CV-tuned λ, separate for NDVI and SAVI) on
   one daily grid per field.
2. Boundary score = mean of the oriented z-scores of both smoothed indices:
   `-0.5·(z(NDVI) + z(SAVI))`. A high score is a greenness drop. SAVI is
   co-primary because it corrects the bare-soil background left by harvest.
3. Harvest candidates are score peaks (prominence ≥ 0.30; weak peaks ≥ 0.10 are
   kept as evidence only), ranked by score and separated by ≥ 120 **real** days.
4. **Rest handling:** a cycle starts at greenup, not at harvest, only when both
   indices stay within 0.06 of their post-harvest floor for ≥ 45 d and then rise
   together by ≥ 0.04 for ≥ 20 d. Rest days are excluded from cycle length.
   Without this, a long fallow inflated the interval past the 540 d cap and the
   whole cycle was dropped (e.g. field 186, 2022–2024).
5. Cycle length is measured greenup → harvest and bounded to 180–540 d.
   Intervals that fail the bound are kept in `unresolved_intervals_hls_32.parquet`
   and shown dotted on the panels — never silently deleted, never promoted.

L30 and S30 are merged onto one date axis; the 57 dual-sensor dates are averaged
per index, not double-counted. QA: HLS v2 Fmask `strict_cloud` (255, cloud,
adjacent cloud, cloud shadow invalid; snow kept), one-pixel polygon erosion,
`valid_frac ≥ 0.5`.

## Outputs

| File | Contents |
|---|---|
| `pngs/field_<fid>_<farm>.png` | One full-series panel per field (32): NDVI/SAVI observed + smoothed, shaded cycle windows with an **S1–S4 state ribbon** (within-cycle VI progress), hatched bare-soil rest, dotted unresolved intervals, dashed harvest boundaries, **date labels on the x-axis**. No lower panel. |
| `cycles_hls_32.parquet` | 159 rows (135 complete, 51 with rest): field, farm, consecutive `cycle_id`, original `candidate_id`, start/end dates, boundary dates, rest days, `start_source`, length, `kind`, `ratoon_no`, state-boundary dates, in-window counts. |
| `field_summary.parquet` | Per-field counts (cycles, complete, with rest, boundaries, weak, unresolved) and per-field smoothing λ. |
| `weak_candidates_hls_32.parquet` | 247 low-prominence peaks (evidence only; do not split cycles). |
| `unresolved_intervals_hls_32.parquet` | 76 rejected intervals (74 short, 2 overlong) with reason — evidence, **not** cycles. |
| `provenance.json` | Data/zarr hashes, QA rules, index formulas, SAVI-led parameters, `lwir11` audit, output hashes, limits. |
| `spatial_check.py`, `spatial_check_191_192.*` | Read-only spatial-coherence audit of fields 191/192: per-scene and trough-centred zone tables, figures, findings. |
| `spatial_check_zoom_191.*`, `spatial_check_zoom_192.*` | Scene-by-scene NDVI of the two owner-flagged dips against adjacent farms. |

## Spatial check (owner's decisive question)

Run `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/spatial_check.py`
(~1 min, read-only). It compares each suspect boundary's drop in the target
farm, adjacent farms, between-field gaps and the rest of the archive, at scene
resolution, and records L30/S30 agreement. Findings:

- **Field 191, 2022-11-01**: the dip occurs on the same S30 scene in all five
  adjacent farms and the farm recovers within 5–20 days; the neighbours' real
  asynchronous harvest is in December. Not a defensible cycle end. No L30 scene
  in the window, so the shared cause (haze/BRDF/weather/processing) is unresolved.
- **Field 192, 2021-05-05**: the dip is matched by the only active neighbour
  (191), both recover by mid/late May, and L30 + S30 agree — not a
  single-sensor artifact. Fits a temporary within-cycle dip better than harvest.

This is spatial evidence about the *scale* of a signal, not a stress or harvest
label. It does not change any cycle row.

## States

S1 establishment/growth (progress 0–0.25), S2 peak growth (0.25–0.60),
S3 maturity/senescence (0.60–0.85), S4 harvest/dormancy (0.85–1.0). These are
**VI-progress derivations**, not field-observed phenology and not stress labels.

## Thermal audit (documentation, not used in detection)

`lwir11` raw ≈ 0.10–0.80 is neither Kelvin nor raw DN; the archive applied
`sr_scale = 0.0001` to every float32 band. Recovered with the project's tested
recipe: `BT_K = (raw / 0.0001) * 0.01 + 273.15`. This is **top-of-atmosphere
brightness temperature, not LST**; conversion needs emissivity + atmospheric
correction, absent here. Full audit in `provenance.json`; note in the zarr guide
at `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr/README.md`.

## Limits

- Candidate boundaries are unvalidated against harvest records (no L4 claim); two reviewed boundaries are now contradicted by the spatial check above.
- A drop can be the anomaly to detect, not a cycle boundary. Hard cycle segmentation as a prerequisite is under review (Soft Phenology + Anomaly Detection, HSMM durations, Huber residual; see `thesis_implementation/todo.md` §7).
- Short 4–6-month oscillations in some fields (e.g. 185, 227) are shown as
  **unresolved**, not cycles: they may be within-cycle irrigation/stress
  responses. Lowering the 180 d floor needs agronomic confirmation — open question.
- Field medians hide asynchronous within-field harvest; patch/pixel work needed.
- This detector is not the deployed v2 detector; cross-archive comparison is not claimed.
