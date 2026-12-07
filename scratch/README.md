# scratch/ — Preliminary PISSM Prototype (Synthetic, Design-Only)

**Status:** `[design-only]` `[synthetic]` — **NOT a G1 diagnostic, NOT real zarr results,
NOT stress detection on real fields.** Claim ceiling stays L2. No weather data fetched.
G1 remains NOT GRANTED (`Research/18_` §5, `Research/19_` Q6).

## Why this exists
The supervisor asked for a summary of the material before the next meeting. This folder
gives the owner an initial, runnable result to look at: does the PISSM pipeline
(3-state dynamics + Dual-Filter + spatial readout) work end-to-end on controlled
synthetic data, and do the frozen checks (AC-16, D2/D3-style recovery, FAR) behave
as designed? It is a **pipeline smoke test on synthetic ground truth**, not evidence
about Khuzestan sugarcane.

## What it does
- Generates synthetic pixel trajectories with known true `(B, phi, s)` under the
  `Research/14_` equations (Stage-0 form: `f_T = f_W = 1`, `s_prior` from scenario).
- Samples observations only at irregular acquisition dates (median ~7 d, gaps to 57 d,
  matching `Research/16_` QC) — no fabricated daily observations (`L_d = 1` otherwise).
- Fits the reduced parameter `kappa` (+ bounded per-field `alpha`) by grid search,
  checks parameter correlation (D2-style) and recovery bias / CI coverage (D3-style)
  across synthetic trials.
- Runs the AC-16 future-perturbation invariance test (`epsilon = 1e-6`).
- Runs a simplified Dual-Filter (`CST_stress` + cold-cloud veto + CUSUM + `>=2/8`
  spatial coherence) and reports FAR on controls and detection delay on stress scenarios.
- Writes `scratch/results/scratch_report.md` (supervisor-ready summary + tables).

## What it does NOT do
- Does not read the real zarr (not available in the cloud sandbox; local run after G1).
- Does not fetch Stage-1 weather (tentative plan: ERA5-Land + IFS, Open-Meteo ET0,
  nearest alignment — see `Research/19_` Q1–Q3, all tentative).
- Does not validate against field truth, METRIC, LAI, or Landsat ST_B10.
- Does not call synthetic sensitivity "stress detection" (`AGENTS.md`).

## Run it
Sandbox (venv with numpy):
```bash
python3 -m venv /tmp/venv-scratch && /tmp/venv-scratch/bin/pip install numpy pytest
/tmp/venv-scratch/bin/python scratch/pissm_scratch.py
/tmp/venv-scratch/bin/python -m pytest scratch/test_pissm_scratch.py -q
```
Local workstation (after G1, `geo` env):
```bash
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/pissm_scratch.py
```
Options: `--seed 42 --n-trials 20 --smoke` (smoke = 2 trials, fast).

## Minimal visual outputs (new)
`pissm_visualize.py` renders the smallest figure set worth showing a supervisor.
Nothing here is evidence on real fields.

Synthetic (default, works in the sandbox venv + matplotlib):
```bash
/tmp/venv-scratch/bin/pip install matplotlib
/tmp/venv-scratch/bin/python scratch/pissm_visualize.py --synthetic --seed 42 --n-trials 12
```
Deliverables in `scratch/results/figures/synthetic/`:
- `fig1_timeline_{control,gradual,shock}.png` — synthetic truth `(B, s)`, SAVI-derived `b`,
  observations with acquisition stems and alert markers
- `fig2_gap_histogram.png` — acquisition-gap distribution, `>45 d` marked
- `fig3_recovery_diagnostics.png` — κ recovery histogram, bias spread, κ–α scatter
- `fig4_alert_burden.png` — mean alert rate by scenario (controls vs stress arms)
- `synthetic_metrics.json` — machine-readable summary (generated locally; `scratch/results/figures/` is git-ignored)

Local (read-only, `geo` env, raw channels only — interpretation requires the G1 owner decision):
```bash
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/pissm_visualize.py \
    --zarr /home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr \
    --roi  /home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson \
    --fields 13,14 --max-fields 3
```
Deliverables in `scratch/results/figures/local/`:
- `local_timeline_<fid>.png` — per-field L30/S30 SAVI/EVI2, NDMI, S30 RENDVI, L30 BT (K), valid fraction
- `fig_local_gap_histogram.png` — L30 vs S30 Δt diagnostics
- `local_timeseries_field_<fid>_{l30,s30}.csv`, `local_summary.csv`

Local mode **does not fit or claim stress** on real fields; it renders raw channels
(2-px erosion, HLS fmask validity incl. nodata/cloud/adjacent/shadow/water/snow bits)
and gap diagnostics only. Full real-data fitting / D2–D8 stay gated behind G1.

## Local-ready note (Q5 tentative: synthetic + local-ready)
The estimator functions (`fit_kappa_alpha`, `causal_anomaly_at`, `dual_filter`) take
plain NumPy arrays `(dates, channels)` — the same shape the Stage-0 tensor
(`Research/15_` §4) will produce. After G1, replace `generate_synthetic()` with a
read-only zarr loader; the fitting / AC-16 / Dual-Filter code stays unchanged.

## Files
- `pissm_scratch.py` — prototype + report generator (vectorized NumPy, CPU-only)
- `pissm_visualize.py` — minimal synthetic figures + read-only local raw-channel figures
- `test_pissm_scratch.py` — fast pytest checks (AC-16, recovery, coherence, smoke)
- `test_pissm_visualize.py` — synthetic figure smoke tests + local-mode failure-path test
- `results/scratch_report.md` — generated initial results (committed snapshot)
- `results/figures/synthetic/` — generated figure/JSON output directory (git-ignored; regenerate with the command above)
