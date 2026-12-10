# Stage-0 archive metadata inventory

The first local MPC validation step is deliberately read-only. Run from the repository root:

```bash
PYTHONPATH=scratch python -m synthetic_piml_lab.archive_audit /path/to/mpc_clear_farms_subset_2020_2025 --output reports/stage0-metadata.json
```

The inspector inventories STAC Item JSON and Zarr v2/v3 array metadata. It recognizes the public MPC collection identifiers `hls2-l30`, `hls2-s30`, `sentinel-1-rtc`, and `sentinel-1-grd`; unknown or missing collection identity is a blocker. SAS query strings are stripped from asset hrefs before reporting.

**Important boundary:** this is a metadata inventory, not a complete Stage-0 scientific audit. It does not read raster pixels or Zarr chunks, so it cannot report finite fractions, reflectance ranges, QA histograms, actual array scale/offset, nodata frequency, CRS/grid alignment, or S1 value units. It does not infer these from directory names. It must not be used to authorize model execution. A later pixel-aware audit requires representative local scenes and a verified reader/metadata contract.

No source files are modified. The optional JSON report is written only to the explicitly requested output path.
