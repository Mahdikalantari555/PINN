# 10 — LLM Handover Prompt: PINN M0 (No Deferral)

**Date:** 2026-12-05
**Status:** Ready to hand over. Owner answer pending.
**Purpose:** Self-contained prompt for another LLM to design a defensible PINN/process-constrained M0 research plan using only the HLS zarr (S1 was removed from the data on 2026-12-06).

## Context to give the LLM

You are helping with an MSc thesis (remote sensing / precision agriculture, Khuzestan, Iran). The target is sugarcane growth-anomaly detection. The owner wants the **PINN/process-constrained line not deferred**: M0 must be a small physics-guided/process-constrained model (not only an empirical baseline), while remaining scientifically honest.

### Hard constraints

- **No METRIC.** No ETa, CWSI_ET, CWSI_LST, ETrF, or METRIC LAI.
- **No ground truth.** No independent harvest dates, irrigation logs, soil salinity (ECe), biomass, yield, or field-management labels.
- **No validated cycle boundaries.** A 159-row cycle table exists from an earlier HLS subset pass, but spatial checks showed some boundaries are false; treat it as weak candidate evidence only, never ground truth.
- **No weather.** There is no weather or reanalysis data and no extension procedure; do not design a weather input.
- **Claim ceiling = L2.** Allowed: growth/trajectory anomaly sensitivity under controlled evaluation. Not allowed: confirmed water stress, salinity stress, disease, biomass, yield, or causal attribution.
- **Scientific honesty:** distinguish observation, derivation, model inference, and assumption. Do not fabricate data, labels, thresholds, or citations.

### Data actually available

1. **HLS farms subset zarr (ready-to-use)**
   - Path: `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr/`
   - Source: HLS v2.0 L30 (Landsat 8/9 harmonized) and S30 (Sentinel-2 harmonized), clipped to one rectangle covering 32 farms (`Data/RoI/Farms_subset.geojson`) plus 210 m buffer; not polygon-masked.
   - CRS/grid: EPSG:32639 (UTM 39N), 30 m, shape `(100, 164)`.
   - Date range: 2020-01-05 to 2025-12-30.
   - L30: 315 scenes, 7 bands `blue, green, red, nir08, swir16, swir22, lwir11` (thermal present).
   - S30: 317 scenes, 10 bands `blue, green, red, nir08, nir08a, rededge05, rededge06, rededge07, swir16, swir22` (no thermal).
   - 57 dates occur in both L30 and S30 (not independent observations).
   - Arrays: `data` (time, band, y, x) float32 surface reflectance already scaled (sr_scale=0.0001, do not scale again); `fmask` uint8 bit-packed HLS QA (255 nodata); per-scene metadata (`dates`, `item_id`, `cloud_fraction`, `resampled_to_grid`, `scene_res`, `status`).
   - Values are raw copies (NaN preserved, no smoothing/filling/interpolation). Indices are not stored.

2. **No second source (corrected 2026-12-06)**
   - The zarr above is the only data. There is no raw GeoTIFF archive, no Sentinel-1 and no `manifest.csv` to read.

3. **Owner-provided implementation notes (assume feasible, but verify in design)**
   - `lwir11` can be scaled/used (thermal handling must still be specified and unit-checked).
   - (Removed 2026-12-06: "Sentinel-1 can be added" is superseded; S1 is not in the zarr.)

## Research question

Design the best defensible **PINN/process-constrained M0** for this data, without deferring to a pure empirical-only model as the main proposal.

The design must use the HLS optical data of the zarr and include a clear role for L30 `lwir11` thermal. It must remain identifiable/estimable with no weather and no labels.

Please answer with this structure:

### 1. Problem formulation (L2-safe)
- Define the exact target: latent growth state / expected trajectory / anomaly residual.
- State what is being detected and what is explicitly not claimed.
- Define "PINN/process-constrained" here in a way that is defensible for this data (constraints/priors), not overstated.

### 2. Data contract
- Exact preprocessing: farm masking, 1 px erosion, `fmask` decoding/checks, valid-pixel fraction, per-field zonal aggregation.
- Index/feature set from L30/S30 (NDVI/SAVI/NDWI/NBR/EVI2 as needed) and how they are computed.
- L30 thermal contract: how `lwir11` is scaled/converted, QC, and used (brightness-temperature anomaly/constraint), with explicit unit checks.
- How to handle 57 L30/S30 same-day pairs (cross-calibration, merge rule, anti-pseudo-replication).
- Output table schema (field, date, sensor, features, QA/support, mask).

### 3. M0 model specification (required)
- Give equations/pseudocode for a small M0 with:
  - latent state (relative growth/greenness/structure state; no absolute biomass claim),
  - process constraints (bounds, smoothness, non-negative/regrowth/reset behavior, gap-aware uncertainty),
  - observation model for optical and thermal channels,
  - anomaly residual definition.
- List all parameters, which are fixed/learned, priors/bounds, and identifiability status.
- Provide the no-weather version only (there is no weather data).
- Explain how harvest/reset is handled without validated cycle labels.

### 4. Training/calibration/inference protocol
- How to fit/calibrate without labels and without leakage.
- Causal (nowcast) vs retrospective use; no future leakage.
- How uncertainty is propagated across irregular gaps.
- Computational budget (CPU-feasible) and stopping/diagnostic criteria.

### 5. Validation and acceptance gates (pre-registered)
- Synthetic perturbation protocol (reflectance-level injections), negative controls, and circularity guards.
- Splits: leave-field-out, leave-year-out/rolling-origin; how dual-sensor same-day observations are kept together.
- Metrics: FAR, MDM curve, detection delay, calibration/coverage, innovation/residual diagnostics.
- Propose G0-G5 gates with pass/fail logic (numbers may be placeholders but must be clearly marked as owner-pre-registered).

### 6. Risks and fallback
- Main identifiability/confounding risks (weather absent, small cohort, management vs anomaly, thermal ambiguity).
- What would make M0 invalid.
- Fallback only if M0 fails gates (simpler constrained baseline), while preserving the L2 claim boundary.

### 7. Minimal execution plan
- Step-by-step 2-week plan with stop/go criteria.
- Separate "must verify before modeling" checks from modeling steps.

## Required output format

- Use clear headings matching sections 1-7.
- Mark every key statement as **[O] observation**, **[D] derivation**, **[M] model inference**, or **[A] assumption to verify**.
- Include a final "Claims ledger / Not claimed" section.

## Answer space

### LLM answer

> **Data-contract correction (2026-12-06).** This answer was written for the 2026-12-05 prompt, which still allowed Sentinel-1. The owner has since fixed the data to the zarr alone, so every S1/VH element is out of contract and must not be used: the S1 clause of the proposed M0, the "Sentinel-1 contract" block, the `VH` observation equation and its parameters (`b`, `a_orbit`, `tau_v`, `sigma_S`), the S1 columns of the output table, the S1 injections and controls, the S1 items of the must-verify list and step 5, and the S1 mentions of the claims ledger. The structure state `v` then has no observer and drops out. The weather-extension block is out of contract as well. The text below is left as the record of what was answered, with tags at the affected blocks.

**Proposed M0:** a process-constrained latent-growth state-space model, with a deterministic regime-ordered growth reference and a mean-reverting deviation state. It uses an event-time multi-sensor likelihood: NDVI, cohort-relative `lwir11`, and S1 VH. It has an explicit reset hypothesis for harvest. Anomaly is the deviation of the data-informed state from an open-loop reference, not the filter's innovation, so a persistent drop is not absorbed as normal. Thermal and S1 enter the likelihood only if they pass pre-registered admission tests. Otherwise they stay as coupled diagnostic branches. Either outcome meets the "include S1 and thermal" requirement.

Tags: **[O]** observation, **[D]** derivation, **[M]** model inference, **[A]** assumption to verify.

---

## 1. Problem formulation (L2-safe)

**Target.**
- Latent state: relative canopy greenness, g = σ(z) ∈ (0,1). It is defined by normalization to cohort NDVI quantiles, so there is no absolute biomass, LAI, or yield meaning **[D]**.
- Expected trajectory: z_ref(age), the regime-ordered reference conditioned on the cycle's reset time **[M]**.
- Anomaly residual: the standardized negative deviation of the filtered state from that reference **[M]**.

**What is detected.** Field-level departures of the multi-sensor canopy trajectory below its phase-expected level, at a fixed false-alarm rate (FAR) **[M]**.

**Not claimed.** Water or salinity stress, disease, biomass, yield, and causation. Reset-explained drops are not reported as anomalies. A stress-driven total loss that reaches bare level is classified as a reset, which is a declared blind spot **[M]**.

**"PINN/process-constrained" defined here.**
- The objective is data NLL plus an ODE-residual penalty. The ODE is a growth/senescence process on logit-greenness: constant drift in the growth regime, zero at plateau, negative in senescence **[M]**.
- With a parametric solution instead of a network, the penalty is the OU-deviation prior of the state-space model (MAP-equivalent) **[D]**.
- The constraints are bounded state (logistic link), ordered regimes G→M→S→reset, bounded rates, and gap-aware variance.
- These are growth-dynamics priors, not crop physiology **[M]**.
- An optional tiny-MLP collocation variant can serve as a retrospective cross-check. It is not the causal path, since per-cycle optimization is leakage-prone **[A]**.

## 2. Data contract

**Masking and aggregation** (every check below is **[A]** until run)
1. Assert zarr shape `(100,164)`, dedupe dates, and inspect `status`, `cloud_fraction`, and `resampled_to_grid` **[O]**.
2. Rasterize `Farms_subset.geojson`, erode 1 px, and record `n_px` per farm. Thermal gets a larger erosion because TIRS is natively about 100 m resampled to 30 m **[A]**.
3. Decode `fmask`. Mask cirrus, cloud, adjacent, shadow, and snow, and treat 255/NaN as nodata. Check the water bit per farm before masking, since wet fields may be falsely flagged. Verify the bit layout against the HLS guide.
4. Compute each index per pixel, then take the zonal median.
5. Keep an observation only if `vf` (valid fraction) and `n_valid` clear thresholds set from their distributions alone, never from outcomes **[A]**.

**Features** (nir08 for both sensors) **[D]**
- NDVI = (nir−red)/(nir+red).
- SAVI = 1.5(nir−red)/(nir+red+0.5).
- EVI2 = 2.5(nir−red)/(nir+2.4red+1).
- NDWI (Gao) = (nir−swir16)/(nir+swir16).
- NBR = (nir−swir22)/(nir+swir22).

Only NDVI enters the likelihood. The others are diagnostic residual channels, which avoids double-counting highly correlated indices **[M]**.

**Thermal contract**
1. Unit check on `lwir11`. HLS thermal is brightness temperature with its own scale factor, not the 0.0001 reflectance scale **[A]**.
2. If field-level values sit around 0.2–0.6, the reflectance scale was wrongly applied. Rescale using the STAC/COG metadata.
3. Confirm a plausible seasonal cycle after correction.
4. Use only the cohort-relative anomaly ΔT = BT_f − median_{f'}BT on the same scene. This removes scene-wide offsets, and the linear-unit ambiguity is absorbed by the learned coefficient κ **[D]**.
5. Use zonal means only. Heavy-tailed noise.
6. Absolute temperature is never used. There is no air temperature or emissivity, so it is not LST or CWSI **[M]**.

**[OUT OF CONTRACT 2026-12-06: S1 is not in the zarr; this block does not apply]** Sentinel-1 contract (all unit and geometry checks are **[A]**)
1. Classify `vh.tif`/`vv.tif` values as DN amplitude, linear σ⁰, or dB. Check grid and resolution, and recover relative orbit and direction from the manifest or metadata.
2. If calibration is not applied, a fixed field position within one relative orbit has a constant calibration factor. A per-orbit intercept absorbs it exactly **[D]**.
3. Aggregate over eroded polygons at native resolution. Average linear power first, then convert to dB. Do no pixel-level speckle filtering.
4. Censor VH near the empirical noise floor (the low tail across the cohort, data-derived), since bare-soil VH is noise-limited **[A]**.
5. Do not resample to optical dates. Each S1 acquisition is an update at its own timestamp **[M]**.
6. The manifest has 996 rows, of which L30 plus S30 account for 632. If the manifest contains only those groups, about 364 S1 scenes remain **[D/A]**.

**57 same-day pairs**
1. Estimate the offset δ and the scatter of the paired difference on the field-level pairs.
2. Merge to one observation per field-date, as the offset-corrected mean.
3. Assign it the mean of the two variances. This assumes ρ=1, i.e. no variance reduction, which is conservative because pair data cannot separate the error correlation **[A]**.
4. Hold out both sensors together in every fold.

**Output table (long format)**
- **Keys:** `field_id`, `date`, `event_id`, `sensor_set`, `merged_flag`.
- **Pixel counts:** `n_px`, `n_valid`, `vf`, `cloud_fraction`.
- **Optical:** zonal `ndvi`, `savi`, `evi2`, `ndwi`, `nbr`, `pixel_mad_ndvi`.
- **Thermal:** `bt_raw`, `dT_cohort`.
- **S1:** [out of contract 2026-12-06] `vh_db`, `vv_db`, `vvvh_db`, `s1_npx`.
- **QA and support:** `qa_flags`, `support` (valid observations in window, max gap), `mask_hash`, `scale_hash`.

## 3. M0 specification

**State** (field f, cycle c, age a = t − τ_c) **[M]**

```
z_f(t) = z_ref(a; θ_c) + c(t) + u_f(t)           g = σ(z)
z_ref(a) = z0 + r·min(a, d_G) − s·max(0, a − d_G − d_M)     r, s ≥ 0
du = −λu dt + σ_u dW         Var(Δ) = σ_u²(1−e^{−2λΔ})/(2λ) → σ∞² = σ_u²/(2λ)
dv/dt = (g − v)/τ_v          (structure state; S1 sees v, a lagged g)
c(t) = leave-field-out median of concurrent cohort deviations (same date only)
```

**Observations** (ε_T and ε_S are Student-t) **[M]**

```
NDVI:  y = N0 + (N1−N0)·g + δ_S30 + ε_O,    Var = σ_O² + σ_pix²/n_valid
ΔT:    ΔT = u_f^T + κ(g − g̃_t) + ε_T,       κ ∈ [κ_min, 0]
VH:    [OUT OF CONTRACT 2026-12-06] VH_dB = a_orbit + b·v + ε_S,          b ≥ 0   (censored at noise floor)
diagnostic (not feeding g): [OUT OF CONTRACT 2026-12-06] VV, VV−VH with own intercepts and slopes
```

**Anomaly residual** **[M]**
- A1 (primary): m_k = û_k / sqrt(σ∞² + P_k), where û is the filtered field-specific deviation. The detector uses D_k = −m_k.
- A2: one-sided CUSUM, E_k = max(0, E_{k−1} + D_k − k_ref).
- A3 (diagnostic only): standardized innovation e_k and PIT.
- Why A1 and not A3: the reference is open-loop and fixed, and only τ_c and a field offset adapt per cycle. A persistent drop therefore stays visible instead of being learned as normal **[M]**.

**Parameters**

| Parameter | Status | Prior / bound | Identifiability |
|---|---|---|---|
| θ=(z0, r, d_G, d_M, s) | Cohort distribution, learned | r, s ≥ 0, bounded by cohort percentiles | Moderate; partly confounded with τ_c |
| τ_c (reset time) | Per cycle, latent | Grid + posterior | Moderate |
| λ, σ_u | Cohort, learned | Positive bounds | Good with varied gaps |
| N0, N1 | Fixed from pooled quantiles | — | By definition |
| σ_O, δ_S30 | Learned | Pairs anchor them | Good |
| κ, u_f^T, σ_T | Learned | κ ≤ 0 | Weak; admission-gated |
| b, a_orbit, τ_v, σ_S | [OUT OF CONTRACT 2026-12-06] | b ≥ 0, τ_v bounded | No observer: S1 is not in the zarr |
| Reset hazard, p* | Placeholder | Owner pre-registers | Not learnable without labels |

**Weather extension** **[OUT OF CONTRACT 2026-12-06: there is no weather data and no extension under the current data contract]**
- Replace age with accumulated thermal time. This needs Tmax/Tmin and a base temperature supplied by the owner, which I will not assert from memory.
- A rain flag inflates σ_S.
- This helps year-to-year effects only, since the area is smaller than one weather cell.
- The no-weather version remains the default, with c(t) absorbing common weather and atmosphere effects.

**Reset without validated labels** **[M]**
1. Each step runs a continue-vs-reset mixture. Reset means a jump to the bare level.
2. Declare reset only when a drop reaches the bare level and persists at least two observations, or one observation with coherent multi-channel evidence: lower VH [out of contract 2026-12-06] and higher ΔT.
3. A partial drop remains an anomaly.
4. Reset is declared late, so there is a pending state.
5. The 159-row cycle table only initializes τ_c and is compared descriptively. It never enters training or validation.

## 4. Training, calibration, and inference

**Calibration without labels**
1. Fit the sensor offsets and N0/N1 on calibration folds only.
2. Profile τ_c on a grid. Fit cohort parameters by trimmed marginal likelihood from the Kalman/UKF filter, iterating until the change falls below a pre-registered tolerance. Trimming guards against contamination, which costs sensitivity rather than creating false alarms **[A]**.
3. Test-fold fields and years are excluded from the parameters, the cohort reference, the quantile anchors, and the thresholds. Hold-out blocks carry a buffer (placeholder).
4. c(t) uses concurrent cohort observations only. This matches operational monitoring, and an ablation without c(t) is reported **[M]**.

**Causal vs retrospective**
- The nowcast path uses the online filter, online regime posterior, and no future data.
- The smoother and profile alignment are retrospective, diagnostics only, and labeled as such.

**Uncertainty**
- Gap growth follows the OU variance and saturates at σ∞².
- Phase uncertainty enters through the τ_c mixture, with scores under each plausible τ, weighted or worst-case.
- Scores whose gap exceeds a limit are "not assessable".

**Budget.** About 575 optical events per field [corrected 2026-12-06: optical only], 32 fields, a small τ grid, and a 2–3 dimensional UKF **[D]**. This should run in seconds to minutes on CPU **[A]**.

**Stopping.** Marginal-likelihood convergence, few parameters at bounds, and whitened innovations.

## 5. Validation and gates

**Injection.** Absolute NDVI/SAVI drops at reflectance level (red and nir modified so the zonal index drops by Δ), acute and persistent, at several onset phases. The index-drop-only family is a declared limitation **[M]**.

**S1 and thermal in injections.** *(The S1 part is out of contract since 2026-12-06; thermal was never perturbed either.)*
- They are not perturbed. Responses derived from the model's own links (b, κ) would be circular and are disallowed as evidence **[M]**.
- Optical-only injection is a conservative stress test, because S1 and thermal may disagree with the injected drop.
- Their real-data tests are the cross-sensor predictive check and real harvest events, which are weak coherence evidence only.

**Controls.** Zero-magnitude injection, phase-shuffle, S1/thermal shuffled across fields on the same date, and a reset-vs-anomaly confusion check (full drop → reset, partial drop → anomaly).

**Splits.** Leave-field-out, leave-year-out, and rolling-origin, with buffers.

**Metrics.** FAR, MDM curve, detection delay, predictive coverage, PIT, innovation whiteness, reset confusion, parameter stability.

**Gates** (all numbers are placeholders, owner-pre-registered)

| Gate | Test | Pass |
|---|---|---|
| G0 | QA, unit, and mask checks (thermal scale, [S1 units: out of contract 2026-12-06], `fmask`) | All resolved; coverage resolves a season |
| G1 | Identifiability: profile likelihood, few parameters at bounds | Fewer than X at bounds |
| G2 | Calibration: FAR, 80/95% coverage, PIT, whiteness | Within tolerance Y across folds |
| G3 | MDM curve and delay | Exists; censoring reported, not extrapolated |
| G4 | Controls | Null FAR nominal; shuffles show no gain; reset confusion < Z |
| G5 | Channel admission and M0 vs the empirical fallback | Thermal [and S1, out of contract 2026-12-06] enters the likelihood only if held-out cross-sensor prediction improves and MDM is not degraded by margin; otherwise they stay diagnostic |

## 6. Risks and fallback

**Main risks**
- Absent weather and a small cohort (about 32 fields) limit reference quality.
- Management vs anomaly: partial harvest or burn.
- Thermal ambiguity, because wet soil and irrigation timing mimic canopy effects.
- [Out of contract 2026-12-06] S1 soil-moisture and orbit effects, and S1 noise-floor and speckle limits.
- Persistent anomalies shifting the cohort reference.

**M0 is invalid if** κ and b are unidentifiable, reset vs anomaly confusion is high, calibration fails across folds, or it cannot beat its own fallbacks. In that last case claim only "no demonstrated advantage" **[M]**.

**Fallback ladder** (each rung keeps the L2 boundary)
1. Optical-only M0.
2. Reference plus OU deviation with DOY-based phase, no reset regime.
3. Empirical phase-aligned baseline.

## 7. Minimal 2-week plan

**Must verify before modeling** (all stop-gates)
1. Zarr integrity and reflectance scale.
2. `fmask` bits, including the water-bit check.
3. `lwir11` units and scale.
4. [Removed 2026-12-06: S1 is not in the zarr.]
5. [Removed 2026-12-06: the upstream manifest is not a data source.]
6. Pixel counts per farm.

**Modeling**
1. Build the zonal table and merge the 57 pairs. Go if the pair scatter is small relative to cohort spread.
2. Soft phase alignment on 32 × ~5 cycles. The cycle table has about 5 candidates per field **[D]**. Stop if alignment fails widely, and fall back to rung 2.
3. Optical-only M0: fit, calibrate, and freeze. Check G1 and G2.
4. Injection harness and controls. Check G3 and G4.
5. Add thermal under its admission test. [S1 removed 2026-12-06: not in the zarr.]
6. Run the real-data diagnostics: spatial coherence, QA proximity, L30-only vs S30-only agreement. [The S1 cross-sensor check is removed: out of contract 2026-12-06.]
7. Write up with the claims ledger. [Out of contract 2026-12-06: there is no weather data to decide on.]

Gate numbers and the severity ladder must be fixed in writing before step 4.

## Claims ledger / Not claimed

**Claimed (L2, subject to gates)**
- Observations: dataset facts above **[O]**.
- Derivations: indices, zonal aggregates, offsets **[D]**.
- Model inferences: field-level departures of the multi-sensor trajectory below its phase-expected level at a pre-registered FAR, and the detectable index-drop magnitude at that FAR **[M]**.
- Assumptions to verify: HLS bit layout and thermal scale, [S1 items out of contract 2026-12-06,] contamination level, reset logic **[A]**.

**Not claimed**
- Water or salinity stress, disease, biomass, yield, or causal attribution.
- That thermal [and S1, out of contract 2026-12-06] adds detection power, unless G5 shows it.
- That reset reflects harvest. It is a model state, not a validated event.
- That the 159-row cycle table is ground truth.

### Owner notes / decision

<!-- Write your decision here: accept / revise / reject; and whether M0 is approved for spec drafting. -->
