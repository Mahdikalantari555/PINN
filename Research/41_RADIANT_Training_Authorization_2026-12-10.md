# RADIANT Training Authorization Record — 2026-12-10

**Status:** owner authorization **RECORDED** for the fail-closed scope below (owner
selection in the project session, 2026-12-10). This record does **not** pass
R0–R6, does not grant `G2`/`G3` production status, and does not by itself
authorize a real-data training run (see Conditions precedent).

**Owner decisions recorded this session:**
1. Split protocol: **group+year disjoint** (`RadiantSplit`: farm/group disjoint,
   year disjoint, non-empty train/validation/calibration/test) — *not* a
   pixel-only split within the same fields/years. Per `Research/35_`, only a
   group/year-held-out evaluation can ever support an **L2 relative** claim;
   a pixel-only split within the same fields and period would be at most
   **L1 in-model** and is not adopted.
2. Action authorized now: **record this authorization + implement the
   `radiant train` CLI in fail-closed form** — gate checks and a blocked
   report only; **no real-data training** until every Condition precedent
   below is verified and recorded.

## Authorized now (2026-12-10)

- Read-only `real-preflight` (manifest paths + SHA-256 verification; no labels,
  no metrics) and synthetic `twin-smoke` in the `geo` environment.
- Implementation and tests of a fail-closed `radiant train` subcommand in
  `scratch/experimental_wcfm/radiant/cli.py` that verifies, in order:
  input file presence/hashes, this authorization record, the locked
  `RadiantSplit` manifest, official SRF presence, the `u2` weather-unit
  contract, and SAR-disabled status — and writes a blocked status report with
  **no training, no checkpoint, and no metric** while any gate is unmet.

## Conditions precedent to any real-data train/evaluate run

A real-data run remains **blocked** until all of the following are satisfied
and recorded (run manifest must cite this record plus each item's artifact):

1. **Physics-integrity gate:** `scratch/audit/physics_audit.py` reports zero
   open HIGH findings on the touched files, **and** an independent
   `physics-auditor` review by a reviewer who did not implement the change
   returns `READY TO TRAIN`. A clean static audit alone is not that verdict;
   external human sign-off is outstanding at the time of this record.
2. **R0 / optical operator:** official HLS (Sentinel-2 + Landsat) SRF files
   with provenance are present on disk and the PROSAIL/SRF emulator passes
   its held-out RMSE and gradient gates. Until then the optical physics loss
   stays locked (`training.py` refuses training without a gate-passed
   decoder) and no SRF file may be assumed.
3. **`u2` contract:** weather units must match the adapter contract exactly,
   including `u2` in `m s-1`. The Stage-1 tensor's `wind` is
   `wind_speed_10m_max` in **km/h** (Open-Meteo payload `daily_units`), which
   is **not** 2 m mean wind; using it as `u2` requires a derivation dossier in
   `Research/physics_registry/` (height/max-to-mean conversion) or a
   re-fetch. Until then the adapter must fail closed.
4. **SAR:** `sar_enabled` stays `false`. `s1_features.csv` carries no
   incidence-angle column; incidence must be extracted per scene/pixel from
   MTL metadata with per-orbit provenance before the WCM branch is enabled.
5. **Locked split:** a `RadiantSplit` manifest (group- and year-disjoint,
   calibration partition included, `owner_authorized=true`) with recorded
   SHA-256; embargo, cloudy-scene policy, and numeric kill/cloud-tolerance
   thresholds pre-registered (owner decisions still open).
6. **Baselines:** calendar climatology and persistence implemented and run
   under the **same** split/harness before any L2-relative comparison is
   reported. Neither baseline exists in the RADIANT package at record time.
7. **Run manifest:** every run records command, `geo` env, seed(s), epochs,
   git SHA, data paths + hashes, wall time, parameter count and memory;
   outputs go to untracked `scratch/results/radiant_real_train/`.

## Hard limits (unchanged)

- No `NFSLD`/`MLTRIC` inputs; `NetDVI` is not a training label; no METRIC
  products as inputs; no `LAI`; no Landsat `ST_B10`; `lwir11` is TOA
  brightness temperature, **not** LST — ET/CWSI routes stay blocked.
- Read-only on the HLS zarr and Stage-1/Stage-2 declared inputs; no writes to
  the zarr, `cycles/`, checkpoints/detectors/splits of production, or
  `../thesis_implementation/`.
- Claim ceiling today: **L1 in-model (synthetic only)**. A future
  group+year-held-out result would be **L2 relative** at most. **L3 field**
  remains blocked/absent (no independent field labels) and no
  stress/salinity diagnosis may be claimed at either level.
- `G1` (`Research/20_G1_…`, 2026-12-07) remains a diagnostics/fetch
  authorization only; this record supplements it for RADIANT and does not
  amend the `G2` verdict (`Research/23_`) or lift `G3`.

## Record

- 2026-12-10 — owner selected (session answers) split = group+year disjoint
  and action = "record authorization + fail-closed CLI"; recorded here by the
  agent. Supersede explicitly rather than editing silently if scope changes.
