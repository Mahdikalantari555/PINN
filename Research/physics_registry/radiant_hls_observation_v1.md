# radiant_hls_observation_v1 — sensor SRF + HLS solar/view geometry

- Status: **researched** (inputs retrieved and validated; D-ANGLE-1 applied with conditions 2026-12-11)
- Owner / reviewer: implementing agent / original independent `physics-auditor` verdict **NOT READY** (2026-12-11); independent re-review of the remediation branch is pending
- Related model/task: RADIANT optical observation operator (`radiant.observations`, `radiant.model._optical_features`)
- Last reviewed: 2026-12-11

## Scientific question and system boundary

- Process / observable: surface reflectance in one HLS band, as produced by a
  canopy/soil state through PROSAIL and integrated over the sensor relative
  spectral response.
- Spatial and temporal scale: one 30 m pixel, one HLS acquisition date
  (2020-01-05 … 2025-12-30 in the archived subset).
- Control volume / boundary: the canopy–soil system at the pixel footprint;
  the atmosphere above is treated as already removed by the HLS surface
  reflectance product (LaSRC/6S processing), so this operator starts at the
  surface and never models atmospheric transmission.
- Intended output and claim ceiling: band reflectance used inside RADIANT as a
  differentiability-preserving physical constraint. Ceiling **L1 (in-model)** for
  the operator itself, **L2 (relative)** for emulator-vs-oracle agreement on the
  R0 split. No stress, salinity, water-status, or yield claim.

## Equation and derivation

Band integration (implemented in `prosail_reference`):

```
ρ_b(x) = ∫ R(λ; x) S_b(λ) dλ  /  ∫ S_b(λ) dλ
```

with `S_b` normalized to unit area in `SpectralResponse.__post_init__`, so the
denominator equals 1 by construction.

Relative azimuth used by the SAIL BRDF term:

```
ψ = |SAA − VAA| mod 360 ,   ψ ← min(ψ, 360 − ψ)      ⇒ ψ ∈ [0°, 180°]
```

- Symbols: `R` directional canopy reflectance from PROSAIL (`factor="SDR"`,
  `prospect_version="5"`); `S_b` relative spectral response of band `b`;
  `tts` = sun zenith = SZA; `tto` = view zenith = VZA; `ψ` relative azimuth.
- Sign conventions: azimuths clockwise from north; zeniths from the local
  vertical (nadir 0°, horizon 90°). The `ψ` fold makes the kernel independent of
  which angle is named first, which is correct for a symmetric BRDF kernel.
- Dimensional analysis: `S_b` is dimensionless, `dλ` carries nm in numerator and
  denominator, so `ρ_b` is dimensionless. Output bounded by the model domain,
  not by the integration.
- Initial/boundary conditions: none (no time integration). Non-negativity is
  enforced only on the SRF (`interpolate_to_grid` clips negative responses to
  0); the operator does not clip its output.
- Discrete events/discontinuities: none.

## Evidence

- Primary source for the product definition (HLS User Guide V2.0,
  `https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf`):
  - §4.4 "View And Illumination Angles Normalization", p. 19: "The L30 and S30
    are Nadir BRDF-Adjusted Reflectance (NBAR), surface reflectance normalized
    for a nadir view direction and a slightly adjusted solar zenith angle, using
    the c-factor technique by Roy et al. (2016, 2017)"; "during normalization,
    the view zenith angle is set to [0°] for all pixels, but the solar zenith
    angle is adjusted only by a trivial amount"; the per-tile/day NBAR solar
    zenith is the mean of the Landsat-overpass and Sentinel-2-overpass values at
    the tile-centre latitude.
  - §6.3 "The Sun And View Angles", p. 30, Table 8: SZA/SAA/VZA/VAA are
    `uint16`, scale factor **0.01**, fill **40000**, **30 m**. L30 angle data
    "is originally derived for the red band and is taken to represent all
    bands"; S30 angles are interpolated from a 5 km ESA grid using the 2nd
    red-edge band.
- Secondary/independent: HLS BRDF coefficients and c-factor implementation
  attributed to Roy et al. (2016, 2017), Ju et al. (2025) (via §4.4). The
  PROSAIL model is PROSPECT-5 + 4SAIL as implemented by `prosail` 2.0.5
  (`run_prosail(..., prospect_version="5", factor="SDR")`).
- Sensor SRFs: pyspectral RSR data deposit (Zenodo record 19373017),
  `https://zenodo.org/records/19373017/files/pyspectral_rsr_data.tgz`,
  sha256 `610b80fa4fd96e52e9c80c1822a4818a8047a6f505295d49002b346c0e94f9df`,
  which redistributes the published USGS (OLI) and ESA (MSI) response functions.
- **Provenance limitation (recorded, not hidden):** the primary SRF endpoints
  were unreachable from this workstation — `landsat.usgs.gov/.../OLI_SRF.zip`
  (404), `www.usgs.gov/media/files/...relative-spectral-response` (403),
  `sentinels.copernicus.eu/...S2-SRF...xlsx` (404 after redirect). The mirror is
  reproducible (archive and member SHA-256 in
  `scratch/radiant_aux/srf/srf_manifest.json`) but is **not** the primary file.
  If a primary source becomes reachable it must replace this and the R0 gate
  must be re-run.
- Sources inspected in full: HLS User Guide V2.0 (text extraction, §4.4 and
  §6.3 read directly). Sources inspected as metadata only: Roy et al. 2016/2017,
  Ju et al. 2025 (cited by the guide; the papers themselves were not opened).

## Inputs and outputs

| Variable | Role | Unit | Source/provenance | Validity/mask |
|---|---|---|---|---|
| PROSAIL state `x` (15 cols) | latent | mixed (see Parameters) | `sample_prosail_features` design draws | finite, within declared bounds |
| SRF `S_b(λ)` | fixed sensor property | unitless, 1 nm grid | `scratch/radiant_aux/srf/srf_{l8_oli,l9_oli,s2a_msi,s2b_msi,s2c_msi}.npz` | support 433–2356 nm |
| SZA | observed | degrees | `HLS.*.SZA.tif` | [0,90], fill 40000 excluded |
| SAA | observed | degrees | `HLS.*.SAA.tif` | [0,360] |
| VZA | observed | degrees | `HLS.*.VZA.tif` | [0,90] |
| VAA | observed | degrees | `HLS.*.VAA.tif` | [0,360] |
| `ρ_b` | output | dimensionless | this operator | model domain, not clipped |

## Parameters

| Parameter | Unit | Bounds/prior | Source | Status | Identifiability |
|---|---|---|---|---|---|
| n | – | 1–2 | design bound | not calibrated | weakly identifiable from 6 broad bands |
| cab | µg cm⁻² | 5–80 | design bound | not calibrated | identifiable in red/green only |
| car | µg cm⁻² | 2–20 | design bound | not calibrated | confounded with cab |
| cbrown | – | 0–1 | design bound | not calibrated | weakly identifiable |
| cw | cm | 0.002–0.05 | design bound | not calibrated | identifiable via SWIR |
| cm | g cm⁻² | 0.003–0.03 | design bound | not calibrated | weakly identifiable |
| lai | m² m⁻² | 0–8 | design bound | not calibrated | dominant control of NIR |
| lidfa | degrees | 20–70 | design bound | not calibrated | confounded with lai |
| hspot | – | 0.01–0.5 | design bound | not calibrated | only matters off-nadir |
| tts | degrees | 0–70 | angle layer in real use | observed | — |
| tto | degrees | 0–15 | angle layer in real use | observed | — |
| psi | degrees | 0–180 | derived from angle layer | observed | — |
| ant | µg cm⁻² | 0–20 | design bound | not calibrated | negligible for these bands |
| alpha | degrees | 30–60 | design bound | not calibrated | confounded with lidfa |
| soil_brightness (`rsoil`) | – | 0.5–2.0 | design bound (PROSAIL retrieval practice) | not calibrated | dominant at low LAI |

`sample_prosail_features` documents these as *emulator-design* draws, not
locally calibrated priors. No parameter set here is calibrated for Khuzestan
sugarcane; see `radiant_soil_water_params.md`.

**Soil parameterization defect and fix (2026-12-11).** The sampler and
`prosail_reference` previously passed a **scalar** as PROSAIL's `rsoil0`
argument. In `prosail` 2.0.5 `rsoil0` is *"the soil reflectance spectrum"*
(`prosail/sail_model.py`), so a scalar became a **flat grey soil** of that
reflectance at every wavelength — ~0.9 in the blue, which no soil has — and
drove NIR reflectance above 1 (34 of 120 000 values on 20 000 draws, seed 23,
max 1.107). Capping that scalar at 0.9 only reduced the frequency; it did not
fix the defect, and a counterexample at `rsoil0 = 0.895` still exceeded 1. The
parameter is now the PROSAIL soil **brightness factor**: PROSAIL builds the
spectrum as ``rsoil * (psoil*rsoil1 + (1-psoil)*rsoil2)`` with `psoil` fixed
at 0.5 (`SOIL_MOISTURE_MIX`). The standard dry/wet component spectra span
0.02–0.52 (450 nm: 0.222/0.025; 860 nm: 0.411/0.071), so at brightness 1.0 /
`psoil` 0.5 the soil peaks at 0.34. Over 6 000 random draws spanning every
bound the integrated reflectance max is 0.687, and over 4 500 draws × 5 sensors
no value leaves [0, 1] (observed range 0.0066–0.7756). The `[0,1]` target
check in `train_optical_emulator` is unchanged; the gate was never relaxed.

## Domain of validity and assumptions

- Crop/system: turbid-medium canopy (PROSAIL). Rows, furrows, row-direction and
  gap effects in sugarcane are **not** represented.
- Climate/soil/canopy: no local calibration; leaf/canopy parameter space is a
  generic design domain.
- Sensor/product/geometry: VNIR + SWIR bands of OLI (L8/L9) and MSI (S2A/S2B/S2C).
  **HLS products are NBAR (nadir view).** See D-ANGLE-1 below.
- Spatial/temporal resolution: 30 m, per acquisition; no temporal dynamics.
- Assumptions and known failure modes: horizontal homogeneity; Lambertian soil;
  BRDF shape from SAIL only; no adjacency effect; no terrain slope correction.

## Numerical implementation

- Integration: trapezoidal rule on a 1 nm grid (`np.trapezoid`, fallback
  `np.trapz`); each band's published response linearly interpolated onto the
  union grid, zero outside its support (`interpolate_to_grid`).
- Spectral sampling of PROSAIL output: `np.interp` from the model's 1 nm grid —
  exact, both grids are 1 nm.
- Angle resampling (`fetch_hls_angles.read_angle_on_grid`): the angle COG is
  window-read and bilinearly resampled onto the band grid; a separate
  nearest-neighbour pass carries the validity mask so nodata cannot become a
  plausible angle. Physical range check applied after resampling.
- Time step/stability: not applicable.
- Positivity/bounds: SRF responses clipped at 0; angle nodata (40000) and
  non-finite values invalidated; operator output not clipped.
- Tolerances: band-centre check 25 nm; nominal HLS-centre rejection 45 nm.
- Backend parity: not applicable (NumPy oracle; torch emulator is the thing being
  validated).

## Uncertainty and identifiability

- Observation uncertainty: HLS surface reflectance uncertainty is not carried
  into this operator (product QA is handled by the Fmask/adapter layer, not here).
- Forcing uncertainty: none (no forcing).
- Parameter uncertainty: unknown (generic design bounds).
- Structural/emulator uncertainty: the differentiable emulator approximates the
  PROSAIL+SRF oracle; the R0 gate bounds that approximation, not PROSAIL itself.
- Sensitivity/Jacobian: emulator-autograd vs finite-difference PROSAIL
  correlation is the R0 gradient gate (report in
  `scratch/results/radiant_r0_optical/`).
- Identifiable combinations: 6 broad bands cannot identify 15 parameters; the
  PROSAIL inverse problem is ill-posed and multimodal. This operator is used as a
  **forward** model only, never as an inversion reporting biophysical values.
- Frozen/removed parameters: `ant` and `alpha` are effectively non-identifiable
  here and are held at fixed values in `model._optical_features`
  (`ant=0`, `alpha=40`).

## Falsification and acceptance tests

Performed 2026-12-11 (scripts in `scratch/radiant_aux/`):

| Test | Result |
|---|---|
| Band-centre parity, SRF vs published | max abs Δ: L8 0.6 nm, L9 0.7 nm, S2A 17.4 nm (B12), S2B 3.7 nm, S2C 5.3 nm → **PASS** (25 nm tolerance). S2A B12 gap is a definitional difference between "published centre" and RSR centroid; no correction applied because the operator integrates the full RSR. |
| Wrong band map rejected | L8 numbering applied to the L9 file (B6=1.374 µm cirrus, B7=SWIR1, B8=SWIR2) raises `ValueError` → **PASS** (`test_build_srf_rejects_a_mismapped_band`) |
| SAA vs product metadata | SAA 155.37° vs `sun_azimuth = 155.349°` in the same item's `MTL.json` → Δ 0.02° **PASS** |
| SZA/SAA vs independent solar geometry (NOAA, from acquisition time + ROI centre) | 3 scenes, ΔSZA ≤ 0.11°, ΔSAA ≤ 0.41° → **PASS** |
| Relative-azimuth fold | `relative_azimuth(155.37, 275.33)=119.96`; (350,10)=20 → **PASS** (unit tests) |
| Oracle spectral plausibility | red 0.02–0.13, NIR 0.34–0.65; red-edge 0.19→0.36→0.43→0.47 at 704/740/781/864 nm; SWIR1 0.23 > SWIR2 0.13; L8 vs S2A agree on shared bands (blue 0.119/0.121, NIR 0.470/0.455) → **PASS** as consistency, not validation |
| Oracle target domain | with the PROSAIL-standard soil parameterization (`rsoil` brightness × dry/wet mix, `psoil`=0.5) zero of 22 500 values (4 500 × 5 sensors) leave [0,1]; observed 0.0066–0.7756 → **PASS** |
| R0 emulator gate, harness v1 (hidden 96, no input standardization, 100 epochs) | **BLOCKED for all five sensors** (`R0_OPTICAL_GATES_BLOCKED`, 100 000-sample test splits, seeds 2026/2027/2028). L8_OLI: per-band RMSE [0.0063, 0.0083, 0.0087, 0.0547, 0.0555, 0.0317], gradient corr 0.736, sign 0.689, relMAE 0.156. L9_OLI max RMSE 0.0548, corr 0.734. S2A/S2B/S2C max RMSE 0.0564/0.0563/0.0561, corr 0.743/0.757/0.762. Reports: `scratch/results/radiant_r0_optical/r0_optical_*.json`. Thresholds unchanged. |
| R0 emulator gate, harness v2 (standardized inputs, hidden 256×3, 300 epochs, cosine LR) | **BLOCKED — solely on the sign-agreement sub-criterion.** RMSE gate PASSED for all five sensors (max per-band RMSE: L8/L9 0.0041, S2A 0.0019, S2B/S2C 0.0020, limit 0.01); gradient correlation PASSED (0.9992–0.9997, limit 0.95); relMAE PASSED (0.0054–0.0091, limit 0.20); **sign agreement FAILED (0.751–0.785, limit 0.95)**. Reports: `scratch/results/radiant_r0_optical/v2/r0_optical_*.json`. Thresholds unchanged. |
| Gradient sign-agreement analysis (why 0.95 is unreachable as implemented) | 35% of gradient entries have \|ref\| < 1e-4 with sign agreement 0.36 there; for \|ref\| ≥ 1e-3 sign agreement is ≥ 0.954 and for \|ref\| ≥ 0.1 it is 1.000. The exception that caps the ceiling: `ant` has an **identically zero** PROSPECT-5 gradient (median and max \|ref\| = 0.00e+00), so every `ant` entry (1/15 of all entries) mismatches unless the emulator gradient is exactly 0.0 — ceiling ≈ 0.933 < 0.95 before any other entry is considered. `cab`/`car` FD reference gradients are likewise at float-noise level (median \|ref\| ≈ 1.9e-6 / 0). The criterion counts the sign of numerical noise; meeting it requires a spec decision (magnitude gating, excluding structurally-zero parameters, or magnitude-weighted agreement), not more training. Recorded as an open question for the owner; the gate stays BLOCKED. |

Not performed: comparison against any measured canopy reflectance; scene-level
check that the retrieved angle raster matches the product's internal
normalization angle (only the MTL/NOAA cross-check above exists).

## Implementation mapping

- Code paths: `radiant/observations.py` (`SpectralResponse`,
  `prosail_reference`, `sample_prosail_features`),
  `radiant/optical_validation.py` (`run_optical_validation`),
  `radiant/model.py` (`_optical_features`), `scratch/radiant_aux/srf_from_pyspectral.py`,
  `scratch/radiant_aux/fetch_hls_angles.py`, `scratch/radiant_aux/run_optical_gates.py`.
- Test paths: `scratch/radiant_aux/tests/test_radiant_aux_inputs.py` (9 tests),
  `scratch/experimental_wcfm/radiant/tests/`.
- Architecture record section: `ARCHITECTURE.md` (RADIANT components, D23).
- Static/runtime audit result: run 2026-12-11 by the independent `physics-auditor` on `fc289bc` — 0 HIGH in touched files; soil fix and train-only standardization verified independently; verdict **NOT READY** overall (blockers H1 sign criterion, H2 sensor/SRF routing — see Claim boundary).
- Independent auditor verdict (2026-12-11, commit `fc289bc`): **NOT READY**. The D-ANGLE-1 geometry convention was accepted conditionally. H1, H2 and M4 code-level repairs are implemented on branch `fix/radiant-h1-token-contract`; M1 soil-prior, M2 provenance, M3 documentation, M5 sign-reporting and M6 C5-test repairs are also implemented. Five-sensor R0 v3 and independent re-review remain pending.

## Claim boundary and unresolved questions

- Claims supported: the SRF-integrated PROSAIL operator is implemented, its band
  centres match published sensor values, and its solar geometry matches both the
  product metadata and independent NOAA geometry to < 0.5°. That is **L1
  (in-model)** plus **L2 (relative)** for emulator agreement.
- Claims not supported: anything about field-measured reflectance, canopy
  biophysical state, stress, salinity, water status, or yield. No such data exist
  here.
- Open blockers:
  - **D-ANGLE-1 (applied 2026-12-11).** HLS L30/S30 are NBAR, i.e. normalized to a **nadir view direction**. The original mismatch: `radiant/model.py::_optical_features` fed the *observed* VZA (5.6–7.4° in the archive) and observed relative azimuth (46°–120° across dates for the same tile) into the PROSAIL BRDF term, while the product had removed the view-angle effect. Correct handling (applied in the `TokenBatch` builder, `radiant/tokens.py`): evaluate the operator in NBAR geometry (`tto = 0`, `psi = 0`, `tts = SZA` from the per-pixel angle layer; the product's tile-mean normalization angle differs by < 0.5° over this subset — an approximation, recorded). Observed VZA/VAA/SAA are preserved in token metadata as recorded data. Approved with conditions by the independent `physics-auditor` (2026-12-11, verdict NOT READY overall for other blockers): conditions are an NBAR-submanifold (tto=0, psi=0) gate evaluation before unlocking, and labelling the residual c-factor-vs-SAIL difference as operator approximation (BRDF-model error), not emulator error.
  - Primary SRF files not retrieved (mirror used).
  - **H2 (auditor HIGH, 2026-12-11) — original finding and code-level remediation (2026-12-12).
    The original implementation used one optical decoder for all platforms and mismatched 10-band MSI SRFs with six-band tokens. Code-level repair is now implemented on this branch:
    - TokenBatch.platform_id is populated from MTL platform metadata and validated against L30/S30 product identity.
    - RADIANTModel routes optical tokens through a five-key platform decoder bank (L8/L9/S2A/S2B/S2C); missing, mismatched, or ungated decoders fail closed.
    - SpectralResponse.select_bands and the R0 runner select the six canonical HLS bands for every sensor. For S2, canonical NIR is B8A (nir08a), not broad B08 (nir08).
    - R0 checkpoints are written only after a passing gate and include platform, selected band order, dimensions, and source SRF SHA-256. Real training requires all five passing platform checkpoints.
    - Same-day L30/S30 acquisitions remain separate sensor-specific tokens; duplicate same-platform/day scenes are rejected rather than averaged.
    Still blocked: five-sensor R0 v3 rerun with local SRF assets, real archive integration, and independent auditor re-review.
  - **M1 soil prior remediation (2026-12-12).** Soil brightness is now an
    18th per-pixel predicted trait, bounded to [0.5, 2.0], with a prior
    centered at 1.0 (scale 0.35), and is passed into the optical emulator
    instead of a fixed 1.0. psoil=0.5, ant=0, alpha=40 and hspot=0.01 remain
    fixed. Synthetic bounds/gradient tests pass; real low-LAI sensitivity and
    soil/trait identifiability still require the real archive.
  - VAA for the same tile flips between ≈275° and ≈106° across dates
    (across-swath orbit drift); this is genuine product content, not a retrieval
    error, and it is exactly why the NBAR treatment in D-ANGLE-1 matters.

## Change log

- 2026-12-11 — created (dossier renamed from an earlier draft
  `radiant_srf_geometry.md` to follow the registry template). SRF assets built
  for L8/L9 OLI and S2A/S2B/S2C MSI; angle assets retrieved and cross-checked;
  D-ANGLE-1 recorded.
- 2026-12-11 (later) — soil parameterization defect fixed: scalar `rsoil0`
  (flat grey soil) replaced by the PROSAIL-standard brightness × dry/wet-mix
  spectrum; the interim 0.9 cap is retracted (it had a counterexample).
  R0 emulator gates run for all five sensors: v1 **BLOCKED** on unchanged
  thresholds; v2 **passes RMSE/correlation/relMAE**, BLOCKED solely on the
  unweighted sign criterion (see Falsification table).
- 2026-12-12 — owner decisions recorded and code-level remediation implemented:
  magnitude-gated sign agreement, u2 re-fetch contract, five-platform optical
  routing, B8A shared-NIR mapping, bounded soil-brightness prior, git-tree
  provenance, explicit token groups/weather provenance, C5 overlap tests,
  and non-authorized split/baseline artifacts. Original `fc289bc` audit remains
  **NOT READY**; the remediation branch awaits R0 v3 and independent re-review.


## H1 amendment implementation (2026-12-12)

- Sign agreement now uses only finite derivative entries with `|reference derivative| >= 1e-3`, per owner decision.
- Correlation and relative MAE continue to use all finite, numerically nonzero entries; their thresholds are unchanged.
- Reports now include eligible/excluded counts, excluded fraction, and the exact threshold.
- This is a measurement-definition amendment, not a threshold relaxation. The five-sensor R0 v3 run is still required before the optical gate can pass.


## HLS common-band correspondence (2026-12-12)

The canonical six-band token order is blue, green, red, nir08, swir16, swir22. HLS defines Landsat OLI B05 as the narrow NIR counterpart to Sentinel-2 MSI B8A; broad MSI B08 is a separate band and must not occupy the shared NIR slot. The archive's nir08a file is therefore selected for S30 and mapped into the canonical nir08 tensor channel. Sources: NASA HLS spectral bands (https://hls.gsfc.nasa.gov/spectral-bands/) and the HLS User Guide V2.0, Table 3 (https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf).

This code-level mapping is fixture-tested but still needs confirmation against the owner's real MPC MTL/archive sample before real training.


## Remaining auditor items (2026-12-12)

- M2: run manifests now record git SHA, working-tree status hash, diff/untracked-content hash, and untracked paths. Real training refuses dirty or unidentified trees.
- M3: architecture, physics registry, TODO and completion ledger have been reconciled with current code; this dossier records historical findings separately from current implementation status.
- M4: code-level token/provenance repairs are complete: explicit farm/block IDs, weather manifest SHA and coverage, same-day cross-sensor preservation, duplicate same-platform/day rejection, fail-closed S30 SZA and exact grid checks.
- M5: per-sensor R0 JSON persists H1 gradient correlation, relative MAE, sign agreement, eligible/excluded counts, excluded fraction and threshold. The five-sensor summary script validates the 1e-3 amendment and hashes each report. Real per-sensor outputs await R0 v3.
- M6: C5 now has an adversarial test proving both disjoint acceptance and overlap rejection.
- M1: bounded per-pixel soil brightness prior is implemented; real-data identifiability remains unverified.


## R0 v3 on five sensors and the NBAR submanifold check (2026-12-12)

Run with `scratch/radiant_aux/run_r0_v3_all.sh` on the owner's workstation (geo env, one thread). Thresholds unchanged: per-band RMSE ≤ 0.01, correlation ≥ 0.95, relMAE ≤ 0.20, magnitude-gated sign agreement ≥ 0.95 at |reference gradient| ≥ 1e-3. Design: LHS draws of 30,000 / 5,000 / 100,000 with seeds 2026 / 2027 / 2028; 300 epochs with early stopping; 137,222 parameters per emulator.

| Sensor | Band RMSE (max) | Correlation | relMAE | Sign agreement (eligible / finite) | Best epoch | NBAR: max band RMSE | NBAR: correlation / relMAE / sign (eligible / finite) |
|---|---|---|---|---|---|---|---|
| L8_OLI | 0.00410 | 0.9992 | 0.0091 | 0.9721 (1182 / 2880) | 93 | 0.00485 | 0.9993 / 0.0085 / 0.9512 (1127 / 2880) |
| L9_OLI | 0.00411 | 0.9992 | 0.0091 | 0.9721 (1182 / 2880) | 93 | 0.00485 | 0.9993 / 0.0085 / 0.9512 (1127 / 2880) |
| S2A_MSI | 0.00408 | 0.9992 | 0.0093 | 0.9724 (1194 / 2880) | 93 | 0.00489 | 0.9994 / 0.0085 / 0.9536 (1143 / 2880) |
| S2B_MSI | 0.00409 | 0.9992 | 0.0092 | 0.9715 (1194 / 2880) | 93 | 0.00489 | 0.9994 / 0.0084 / 0.9528 (1144 / 2880) |
| S2C_MSI | 0.00471 | 0.9992 | 0.0088 | 0.9714 (1188 / 2880) | 71 | 0.00619 | 0.9993 / 0.0094 / 0.9578 (1138 / 2880) |

- **R0 v3: all five gates pass** (`sign_summary.json`: `ALL_FIVE_SENSOR_SIGN_GATES_PASSED`, criteria recomputed from the persisted numbers).
- **NBAR submanifold (tto = 0, ψ = 0): all five pass** (`nbar_submanifold_check.py`, 100,000 fresh draws with seed 4242, 0 rows overlapping the R0 train draw). The residual is emulator error against PROSAIL-SAIL; no HLS c-factor enters the comparison.
- **The sign margin on the NBAR submanifold is thin:** 0.951–0.958 against the 0.95 limit, where the full domain gives 0.971–0.972. The criterion is evaluated on about 40 % of the finite-difference entries (1,127–1,194 of 2,880); the rest are below the magnitude gate. S2C has the largest emulator error (0.0047 on the R0 test set, 0.0062 on the NBAR draw).
- **Five passes are not five independent confirmations.** The runs share one design, one architecture and one training procedure, and differ only by SRF (`decoder_family_compare.py`, 6,000 common PROSAIL samples on the NBAR submanifold, `radiant_decoder_families_2026-12-12.json`):
  - L8 and L9 decoders differ by at most 0.0004 on average (99th percentile 0.0006) and are interchangeable;
  - S2A and S2B differ by up to 0.0015 on average (99th percentile 0.0023);
  - S2A or S2B against S2C by up to 0.003 on average (99th percentile 0.011), and Landsat against Sentinel-2 by up to 0.0036 (99th percentile 0.014), against oracle differences of up to 0.025.
  - The evidence is therefore two sensor families (OLI, MSI) plus per-SRF fits of three MSI variants.
- **Provenance.** Each report's `srf_sha256` equals its SRF file and its checkpoint's recorded hash; the sign summary's report hashes and the NBAR check's checkpoint hashes were re-verified on 2026-12-12 (`radiant_evidence_hashes_2026-12-12.json`, 40 checks, 0 failures). Checkpoint SHA-256 prefixes: L8 `c196ed47802c`, L9 `19128d09f5cd`, S2A `371604fb4f20`, S2B `36fa7f27dd0`, S2C `518d5bf749dc`.
- **Two git SHAs in one run.** L8 and L9 recorded `201658f`, S2A/B/C `5fcf5b0`: a parallel session committed an unrelated scratch file on the shared branch between the L9 and S2A runs. `git diff 201658f 5fcf5b0` is empty on the R0 code path, and that path had no uncommitted change, so all five results come from identical code.
- **Stale nested flags.** In these reports `rmse_gate.gradient_gate_passed` and `rmse_gate.radiant_gate_passed` read `false`: that block is written before the gradient gate runs. The authoritative fields are the top-level `radiant_gate_passed` and `gradient_gate.passed`, and the sign summary recomputes every criterion. The producer now writes the authorized values into the nested block as well (ARCHITECTURE RAD-16).
- Claim: the emulators approximate the PROSAIL-SAIL operator with the committed SRFs to within the registered tolerance, on the PROSAIL domain and on the NBAR submanifold. Not a field validation.

## Token builder on the real archive (2026-12-12)

- All 632 archived scenes (315 L30, 317 S30; platforms L8 191, L9 124, S2A 133, S2B 160, S2C 24 scenes) load. Valid fraction per scene 0.901–0.994.
- **B8A confirmed on the real archive.** Every S30 scene directory holds both `nir08.tif` (broad B08) and `nir08a.tif` (narrow B8A); the builder reads `nir08a` into the canonical NIR slot (`tokens.SOURCE_BANDS`), which closes the open item of the previous section.
- **Defect fixed (ARCHITECTURE RAD-13).** The reflectance range check rejected a whole scene when a few clear-flagged SWIR pixels were out of range: 7 of 632 scenes, 132 pixels of 19,250 each, 17 inside a farm, values up to 1.91. An out-of-range value now invalidates its own pixel only; a wrong scale factor is caught from the per-band median.
- **Train-partition inventory** (`run_real_training.py --dry-run`, no model, no training step): 11 farms, 2,157 pixels (pixel centres inside the polygon after a one-pixel erosion, 175–206 per farm), 385 scenes of 2020–2023, 827,082 valid tokens. **99.6 % of all pixel × scene tokens are clear-valid** (98.9–99.9 % per farm); no pixel lacked a clear acquisition.
- Consequence for the objective (ARCHITECTURE RAD-14): Fmask-flagged pixels are invalid tokens and never enter the contamination loss, so on this archive the contamination head trains one-class. Contamination probabilities are not a validated cloud detector on this data.
