# Tasks (`stage1-tensor-after-fetch`)
- [x] 1.1 Confirm Stage-1 fetch manifests (archive era5/era5_land/ecmwf_ifs + previous-runs ecmwf_ifs) exist with SHA256 for all 32 centroids; abort otherwise. — verified 2026-12-07 (`Research/22_`), 32/32 hashes.
- [x] 1.2 Implement manifest verifier (paths, hashes, coverage, units) + pytest on a synthetic fixture manifest (pass + fail cases). — `scratch/local_tools/stage1_tensor.py::verify_fetch_manifests`, `scratch/test_stage1_tensor.py`.
- [x] 1.3 Build nearest-centroid daily driver grid (Tmax/Tmin/Tmean, precip, radiation, wind, ET0) with recorded CRS transforms. — `era5` full-coverage pass; causal RH/VPD **absent** (no fill); transforms recorded in fetch manifests.
- [x] 1.4 Compute Keating f_T (`Tb=9`, `Topt=32`, `Tceil=45`) and AGDD (`clip(Tmean−9, 0, 36)`); join acquisition dates; collapse 57 dual L30/S30 dates. — 575 obs dates/field, 57 dual/field (QA `tensor_qa.md`).
- [x] 1.5 Emit `tensor.npz` (untracked) + `tensor_manifest.json`; split labels `causal_nowcast_early` / `true_forecast_risk`. — 32 fields, 961 arrays; forecast boundary `2025-10-01T00:00` from verified manifest; `s_prior=NaN`.
- [x] 1.6 QA report: coverage table, Δt distribution on joined rows, dual-collapse audit; pytest green. — `tensor_qa.md`; 27 pytest passed with `RuntimeWarning` as error.
- [ ] 1.7 Hand off to `d2-d8-g2-report`; update root OpenSpec `tasks.md` only after review.
- [x] 1.8 Harden tensor input integrity: contiguous/unique daily and hourly axes, exact manifest bounds, variable lengths/units, cross-field forecast-boundary consistency, no duplicate date/sensor observations, finite complete forecast leads, bounded valid_frac, and hashed field-timeseries provenance. Synthetic tests run in CPU CI; the local extraction must be rerun once to emit csv_sha256 in run_manifest.json.


- [x] 1.9 Add a single-command local orchestrator for Stage-0 pixel audit, field time-series extraction, Stage-1 tensor assembly, and output hash/shape checks. — `scratch/local_tools/run_local_pipeline.py`; orchestration mock test added.
- [ ] 1.10 Owner runs the documented command on the real MPC archive and confirms the 996-scene scan, full Zarr/source comparison, 32-field extraction, and Stage-1 tensor QA. Mock/CI tests are not a substitute for this local run.

## Owner hand-off (run only after pulling latest main)

Activate the existing geospatial environment (must provide numpy, pandas, rasterio, geopandas, shapely, zarr, xarray, and pytest), then run from the repository root:

```bash
PYTHONPATH=scratch python -X utf8 -m local_tools.run_local_pipeline \\
  --archive "$HOME/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025" \\
  --zarr "$HOME/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr" \\
  --roi "$HOME/RS/Thesis/Data/RoI/Farms_subset.geojson" \\
  --weather-dir scratch/results/weather_stage1 \\
  --out-dir scratch/results/local_run \\
  --expected-fields 32
```

The weather directory must already contain the four verified batch manifests:
`archive_era5`, `archive_era5_land`, `archive_ecmwf_ifs`, and `previous_runs_ecmwf_ifs`. This runner does not call Open-Meteo or modify source data. Outputs are written under `scratch/results/local_run/`. Success summary: `local_pipeline_summary.json`. A successful run verifies input integrity only; it is not model training, stress detection, or scientific validation.


- [x] 1.11 Wire the Stage-0 fail-closed validator into the actual orchestrator; reject missing product scans, S1 provenance gaps, incomplete per-scene band comparisons, and absent Zarr comparisons before extraction. Preserve the Stage-0 JSON report even when validation fails. Add an integration test proving downstream extraction does not start after a failed Stage-0 gate.

- [x] 1.12 Enforce the audited HLS spatial contract before field-mask construction. Zarr exposes dimensions but no CRS/transform, so reject spatial-shape drift rather than silently applying the fixed EPSG:32639 affine to a changed grid. — `validate_zarr_grid`; regression test in `scratch/test_field_timeseries.py`.
- [x] 1.13 Validate the Stage-1 tensor manifest SHA-256, field membership, per-field observation/daily axes, and channel lengths before D2–D8 diagnostics; preserve optional RENDVI; verify that the CSV and its run manifest are exactly the inputs hashed by Stage-1. — `scratch/d2_d8_harness.py::load_tensor`, `validate_observation_pair`; regression tests in `scratch/test_d2_d8_harness.py`. Frozen G2 thresholds and the owner verdict are unchanged.
