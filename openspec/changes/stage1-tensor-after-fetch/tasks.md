# Tasks (`stage1-tensor-after-fetch`)
- [ ] 1.1 Confirm Stage-1 fetch manifests (archive era5_land + ecmwf_ifs; previous-runs ecmwf_ifs) exist with SHA256 for all 32 centroids; abort otherwise.
- [ ] 1.2 Implement manifest verifier (paths, hashes, coverage, units) + pytest on a synthetic fixture manifest (pass + fail cases).
- [ ] 1.3 Build nearest-centroid daily driver grid (Tmax/Tmin/Tmean, RH/VPD, precip, radiation, wind, ET0) with recorded CRS transforms.
- [ ] 1.4 Compute Keating f_T and AGDD; join acquisition dates; collapse 57 dual L30/S30 dates.
- [ ] 1.5 Emit `tensor.npz` (untracked) + `tensor_manifest.json`; split labels `causal_nowcast_early` / `true_forecast_risk`.
- [ ] 1.6 QA report: coverage table, Δt distribution on joined rows, dual-collapse audit; pytest green.
- [ ] 1.7 Hand off to `d2-d8-g2-report`; update root OpenSpec `tasks.md` only after review.
