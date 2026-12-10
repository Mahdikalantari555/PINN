# scratch/ — Preliminary PISSM Prototype (Synthetic, Design-Only)

**Status:** `[design-only]` `[synthetic]` for synthetic results. As of 2026-12-07 the owner granted **`G1` Option A** (`Research/20_`) for read-only local-zarr diagnostics + Stage-1 fetch; nothing has been executed on real data in the sandbox yet. Claim ceiling stays L2; `G2`/`G3` are separate owner decisions. No weather data fetched in sandbox.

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

## Local tools for the owner workstation (`scratch/local_tools/`)
Added 2026-12-07 after the owner granted **G1 Option A** (`Research/20_`). Read-only; outputs go to git-ignored `scratch/results/local_run/` and `scratch/results/weather_stage1/`. **Not executed in the cloud sandbox** (no zarr, no Open-Meteo egress) — run these on the workstation `geo` env.

```bash
cd /home/mahdi/RS/Thesis/PINN
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/local_tools/run_local_pipeline.py \
    --steps inventory,timeseries,gap,scatter,bt --max-fields 3   # smoke first
# full 32 fields: drop --max-fields
# per-field fit after timeseries step:
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/local_tools/pissm_fit.py \
    --csv scratch/results/local_run/timeseries/field_timeseries.csv --field 13 --sensor L30
# gallery of generated outputs:
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/local_tools/figure_manifest.py \
    --out-dir scratch/results/local_run --title "PINN local run"
# Stage-1 fetch (G1 scope A): one audit month first
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scratch/local_tools/weather_fetch.py \
    --lat 31.3 --lon 48.7 --mode both --smoke
```

Tools: `inventory.py`, `field_timeseries.py`, `gap_validity.py`, `dual_sensor_scatter.py`,
`thermal_bt.py`, `weather_fetch.py` (fail-closed, SHA256 provenance; re-verify endpoints at fetch
time), `pissm_fit.py` (reduced Stage-0 shortcut; κ×α product-identifiable only — full
profile-likelihood refinement is the next step), `figure_manifest.py`, `run_local_pipeline.py`.

Claim level stays **L2**; tools are diagnostics, never production; no `thesis_implementation/` edits.

## Local-ready note (Q5 tentative: synthetic + local-ready; Light profile, 2026-12-07)
Scratch work uses the Light profile (`AGENTS.md` → Execution Profiles): real pytest/smoke, honest claim labels, no fabricated numbers, smallest useful diff, outputs untracked. Stop only on integrity / provenance / claim / boundary failures; everything else is warn-and-log. Heavy profile applies only to Stage-1 fetch and D2–D8 diagnostics on real data.

The estimator functions (`fit_kappa_alpha`, `causal_anomaly_at`, `dual_filter`) take
plain NumPy arrays `(dates, channels)` — the same shape the Stage-0 tensor
(`Research/15_` §4) will produce. After G1, replace `generate_synthetic()` with a
read-only zarr loader; the fitting / AC-16 / Dual-Filter code stays unchanged.

## Files
- `pissm_scratch.py` — prototype + report generator (vectorized NumPy, CPU-only)
- `pissm_visualize.py` — minimal synthetic figures + read-only local raw-channel figures
- `local_tools/` — local-workstation read-only inventory/timeseries/gap/scatter/BT/weather-fetch/fit/manifest tools (G1 Option A for real-data execution)
- `cycle_reset.py` — candidate crop-cycle/harvest-reset segmentation (`[design-only]`, unvalidated)
- `pissm_full.py` — full daily `(B, φ, s)` integrator + bounded fit scaffold (research-grade, not production)
- `test_pissm_scratch.py`, `test_pissm_visualize.py`, `test_local_tools.py`, `test_cycle_pissm_full.py` — pytest suites (22 passed in sandbox venv)
- `results/scratch_report.md` — generated initial results (committed snapshot)
- `results/figures/synthetic/` — generated figure/JSON output directory (git-ignored; regenerate with the command above)

## Improvements from the 2026-12-07 full run (`6082894` → `main`)

Implemented in `scratch/water_balance.py`, `scratch/pissm_full.py`, `scratch/cycle_reset.py`, `scratch/d2_d8_harness.py`:

- **FAO-56 root-zone water balance** (`water_balance.py`): daily depletion bookkeeping (`Dr` update, `Ks`, `s_prior = 1 - Ks`), USDA-SCS effective precipitation, indicative sugarcane `Kc` curve (normalized cycle progress), explicit irrigation slot (`irrigation_known=False` unless supplied). `s_prior` is STILL NaN in the tensor; harness computes it on the fly for tensor-based fits (`--forcing fao56|zeros`, default `fao56`, **rainfed upper bound since irrigation is unknown**).
- **Per-cycle fit rebasing** in D2/D5 (acq rebased to each cycle start — correct growth-from-reset dynamics).
- **Robust likelihood** (`likelihood="student-t"`, ν=5, IRLS) + soft `α ~ N(1.0, 0.15)` prior; `sigma_b` fixed at 0.033 (Research/16_ HLS QC residual scale) with t(0.975, dof) critical values for D3 CIs; `sigma_b=None` (MAD self-estimate) supported but NOT used by the gates (coverage erratic: 0.47–0.75).
- **D3 multi-point envelope** (4 cells, non-gated) + legacy side-by-side (normal fit) — reported, never gated.
- **D5/G4 two-class separation**: alerts in the 45 d post-confirmed-reset window are harvest-classed (excluded from stress FAR; `FAR_unmasked` reported too); controls require SAVI drop > threshold AND SWIR16 rise ≥ +0.08 when available; Fits use student-t + prior.
- **D7/D8**: student-t prefix fits; PISSM gated score kept as pre-registered unweighted causal residual (the stress-weighted variant is retained as non-gated diagnostic only — in rain-free synthetics it is a monotone time ramp and fails the phenology-shift negative arm 0.92 vs 0.05 budget; it may be used on real fields where `s_fao56` varies with actual rainfall). A2 comparator unchanged; thermal G5 branch unchanged.
- **AC-16** unchanged (ε ≤ 1e−6); **thresholds untouched**.

Honest outcomes on synthetic re-tests: bias still ≤ 1% in all configurations; coverage on the frozen single-point D3 cell is ~1.0 (over-covered, capped by the 0.98 upper bound) — the gate is **not satisfiable as posed** on a well-specified synthetic; reportable finding, fallback per frozen protocol if the owner agrees. Tests: `scratch/test_pissm_improvements.py` (12 tests, all synthetic).


---

## PINN Research Studio

The canonical Research Platform architecture and staged OpenSpec plan now live here:

- [Scientific Lab — complete architecture and research platform specification](scientific_lab/README.md)
- [OpenSpec change — scientific-research-studio](../openspec/changes/scientific-research-studio/)

The folder is a design/specification baseline, not a claim that the platform is already implemented.
