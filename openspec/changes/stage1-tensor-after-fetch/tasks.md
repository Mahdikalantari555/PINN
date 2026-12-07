# Tasks (`stage1-tensor-after-fetch`)
- [x] 1.1 Confirm Stage-1 fetch manifests (archive era5/era5_land/ecmwf_ifs + previous-runs ecmwf_ifs) exist with SHA256 for all 32 centroids; abort otherwise. — verified 2026-12-07 (`Research/22_`), 32/32 hashes.
- [x] 1.2 Implement manifest verifier (paths, hashes, coverage, units) + pytest on a synthetic fixture manifest (pass + fail cases). — `scratch/local_tools/stage1_tensor.py::verify_fetch_manifests`, `scratch/test_stage1_tensor.py`.
- [x] 1.3 Build nearest-centroid daily driver grid (Tmax/Tmin/Tmean, precip, radiation, wind, ET0) with recorded CRS transforms. — `era5` full-coverage pass; causal RH/VPD **absent** (no fill); transforms recorded in fetch manifests.
- [x] 1.4 Compute Keating f_T (`Tb=9`, `Topt=32`, `Tceil=45`) and AGDD (`clip(Tmean−9, 0, 36)`); join acquisition dates; collapse 57 dual L30/S30 dates. — 575 obs dates/field, 57 dual/field (QA `tensor_qa.md`).
- [x] 1.5 Emit `tensor.npz` (untracked) + `tensor_manifest.json`; split labels `causal_nowcast_early` / `true_forecast_risk`. — 32 fields, 961 arrays; forecast boundary `2025-10-01T00:00` from verified manifest; `s_prior=NaN`.
- [x] 1.6 QA report: coverage table, Δt distribution on joined rows, dual-collapse audit; pytest green. — `tensor_qa.md`; 27 pytest passed with `RuntimeWarning` as error.
- [ ] 1.7 Hand off to `d2-d8-g2-report`; update root OpenSpec `tasks.md` only after review.
