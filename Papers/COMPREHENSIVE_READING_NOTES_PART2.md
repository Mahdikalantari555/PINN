# Comprehensive reading notes — seven additional papers in `Papers/`

**Scope.** Deep read of the seven additional PDFs in `Papers/pdf/`, performed from full-text extractions (not abstracts, not reviewer summaries). This is a research-notebook artifact: not a paper, not a validation report, and not evidence about our own fields.

**Date / environment.** 2026-12-06. Machine: CPU-only Fedora, `geo` micromamba Python 3.11.18 used for normalization only. Text extraction: Poppler `pdftotext` (system `/usr/bin/pdftotext`); no OCR was needed — all seven PDFs have selectable text. No models were trained or re-run for this note.

**Extraction commands (reproducibility).**
- Six English papers:
  `pdftotext -enc UTF-8 -layout <pdf> - > Papers/text/<name>.txt`
- Persian paper (default reading order preserves logical RTL; `-layout` reverses word order):
  `pdftotext -enc UTF-8 <pdf> -` piped through Python `unicodedata.normalize("NFKC", …)`, removal of U+202A–U+202E/U+2066–U+2069 and U+0640 (kashida), and mapping U+064A→U+06CC, U+0643→U+06A9.
- QA performed on every output: page count must equal `pdfinfo` `Pages:`, no U+FFFD or NUL bytes, no short/empty pages. All seven passed. Source orthography is preserved in the extracts (no ZWNJ was inserted into the Persian source text); the notes below use normal Persian spelling when quoting.

**Claim labels**
- `[LIT]` — reported by the cited paper, read in the PDF we hold. Not independently reproduced by us.
- `[LIT-internal]` — an inconsistency or caveat stated by the authors themselves.
- `[LIT-critical]` — a review observation by us about the paper's design/reporting (clearly our judgement, not the authors' claim).
- `[design-only]` — a possible implication for our work; not implemented, not validated.

**Data contract used for transferability (owner decision 2026-12-06, `PINN/AGENTS.md`).** The sole data source is
`/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`
(HLS v2 L30+S30, EPSG:32639, 30 m, 100×164, 2020-01-05…2025-12-30, 32 farms; `data` already sr_scaled; `fmask` bit-packed QA; `lwir11` is TOA brightness temperature, **not** LST; 57 dual-sensor dates). The boundary geometry named in the zarr attributes is allowed for geometry only. **Absent:** METRIC/ETa/ETrF/CWSI/LST/LAI/Rn/H/LE/G, the 490-field archive and its cycle tables, all weather/ERA5 (temperature, ET0, VPD, radiation, precipitation), Sentinel-1 VV/VH, the raw MPC GeoTIFF archive and `manifest.csv`, farm attribute tables (variety, age, ratoon class), and harvest/irrigation/ECe/biomass/yield labels. Weather is not an extension that can be declared. No validated cycle boundaries exist. Our aim is label-free detection of **phenology-phase anomalies** with process-constrained residuals/penalties; honest ceiling L1 → L2, never a stress-diagnosis claim.

**Companion artifacts.** `COMPREHENSIVE_READING_NOTES.md` and `PINN_RESEARCH_MATRIX.md` cover the first four papers (Keating 1999, Vinayaka 2025, Zhao 2025, Cao 2026).

---

## 0. Extraction ledger

| PDF in `Papers/pdf/` | Saved full text in `Papers/text/` | PDF pages | TXT lines | TXT bytes | Method / QA |
|---|---|---:|---:|---:|---|
| `1-s2.0-S2772375526006167-main.pdf` | `heidari-motlagh-2026-sugarcane-yield-variability.txt` | 14 | 836 | 96,684 | `-layout`; 14/14 pages, clean |
| `2024 - Physics-Constrained Deep Learning … PROSAIL Inversion ….pdf` | `zerah-2024-physics-constrained-prosail-inversion.txt` | 27 | 1,530 | 167,913 | `-layout`; 27/27 pages, clean |
| `2025 Miranda et al. - Informed Learning for Estimating Drought Stress ….pdf` | `miranda-2025-informed-learning-drought-stress.txt` | 8 | 593 | 73,581 | `-layout`; 8/8 pages, clean |
| `2501.00502v1.pdf` | `miranda-arxiv2501.00502-exploring-pinn-yield-loss.txt` | 6 | 377 | 36,732 | `-layout`; 6/6 pages, clean |
| `2504.16141v1.pdf` | `shi-2025-deep-learning-meets-process-based-models.txt` | 39 | 2,165 | 164,245 | `-layout`; 39/39 pages, clean |
| `iut-v25n3p95-en.pdf` | `abedinzadeh-1400-aquacrop-sugarcane-water-optimization.txt` | 20 | 2,151 | 47,228 | default + NFKC/kashida/bidi cleanup; 20/20 pages, clean |
| `land-15-01822.pdf` | `tanveer-2026-physics-informed-eo-crop-evapotranspiration.txt` | 16 | 893 | 69,937 | `-layout`; 16/16 pages, clean |

**Metadata trap, disclosed.** `2501.00502v1.pdf` carries the stale PDF metadata title "A template for the arxiv style" (David S. Hippocampus, Elias D. Striatum) from `pdfinfo`. The actual first page is Miranda, Charfuelan & Dengel, *Exploring Physics-Informed Neural Networks for Crop Yield Loss Forecasting*, arXiv:2501.00502v1. Bibliographic identity below always follows the printed first page, never the stale metadata.

**Reading limitation.** Supplements, appendices referenced inside some papers (e.g. Zérah's Appendices B–F) are present in the main PDF where printed; any item referenced but not actually included in our PDF is marked `absent`, never inferred. DOI strings are reported only when printed in the extracted text.

---

## 1. At a glance

| Paper | Type | System / scale | What "physical" means here | Target | Stated headline (with our caveat) | Rung for us |
|---|---|---|---|---|---|---|
| Heidari Motlagh et al. 2026, *Smart Agric. Technol.* 14:102391 | Supervised RF attribution | Sugarcane, 336 fields, Amirkabir/Khuzestan, Jul–Sep 2023 | Thermal CWSI + soil/water/age covariates (no growth equations) | Measured yield | R²=0.93 over all 336 (`H:466-467`); **held-out R²=0.821** (`H:422`) | none — target and inputs `absent` |
| Tanveer et al. 2026, *Land* 15:1822 | Physics-informed hybrid | ETc, UC Davis, 36 days, 256 virtual 10 m sectors | FAO-56 dual Kc prior + bounded δKc residual + hinge losses | CIMIS ETc (N=36) | RMSE 0.3000 mm d⁻¹ but NSE=−5.0408, R=0.2705 (p=0.3108) (`T:563`) | none — weather-driven prior `absent` |
| Miranda et al., arXiv:2501.00502 (2024) | Workshop note | Cereal yield loss, Switzerland, 10 m, 54,098 samples | FAO-56-simulated ETx as a bound inside the loss | Pixel yield | R²=0.77 vs Transformer 0.78 (`B:272-278`) | none — weather/sim/yield `absent` |
| Miranda et al., arXiv:2510.18648 (2025) | Expanded preprint | Same dataset, +attention, +ensembles, +LOYO | Same ETx-bounded loss, +explicit `0≤ETa≤ETx` | Pixel yield | R²=0.82 in-sample; LOYO max 0.41 (`A:383, 394-398`) | none — same three absent inputs |
| Zérah et al. 2024, *RSE* 312:114309 | Self-supervised RTM inversion | Sentinel-2, unlabeled images + 211 LAI / 121 CCC in-situ | **Radiative transfer** (PROSPECT+4SAIL) as a differentiable decoder | LAI, CCC | LAI RMSE 1.16 vs SNAP 1.24; CCC 42.33 vs 88.08 (`Z:906-909`) | architecture pattern only |
| Shi et al., arXiv:2504.16141 (2025) | Review + illustrative case study | 68 y daily weather, station biomass, 3 German sites | Hybridisation taxonomy; SIMPLACE + PINN-style constraints in the case study | Dry biomass | Qualitative; unassigned RMSE values (`S:1516-1539, 1602-1625`) | evaluation template only |
| Abedinzadeh et al. 1400/2021, *J. Water Soil Sci.* 25(3) | AquaCrop calibration/validation | Sugarcane CP69-1062, Amirkabir, 2015–16, 5 irrigation levels | Crop-water response (Doorenbos–Kassam, canopy, WP*) | Canopy/biomass/soil moisture | R²≈0.99 canopy & biomass, soil moisture far worse (`P:24-27, 1851-1947`) | agronomic prior only |

**One-line synthesis.** All seven papers need at least one input that the 2026-12-06 contract forbids (yield, weather, ET/LST, soil moisture, in-situ biophysicals, an external crop model). None supplies a label-free phenology-phase anomaly detector for our 32-field HLS zarr. What they do supply is three reusable *architecture patterns* (self-supervised reconstruction with a differentiable decoder, a bounded residual on a prior, persistence through observation gaps), two reusable *evaluation templates* (held-out reporting discipline; noise/few-shot/leave-site-out), and a small set of Khuzestan agronomic priors. All are `[design-only]` until tested on our data. Claim ceiling unchanged: **L1 → L2**.

---

## 2. Cross-paper synthesis

### 2.1 "Physics" means three different things — none is our residual
1. **An external process simulation used as a bound or reference.** Miranda A/B use FAO-56 `ETx` from ERA5+soil as the normaliser in every loss term (`A:249-259`, `B:226-227`); Tanveer uses FAO-56 dual-Kc with Open-Meteo weather (`T:284-285, 364-455`); Shi's case study uses SIMPLACE driven by 68 years of daily weather (`S:1397-1419`); Abedinzadeh calibrates AquaCrop on station weather and soil (`P:648-661`). All are `BLOCK`: weather, ET0, soil water, cultivar and management inputs are `absent`, and "weather as an extension" was withdrawn on 2026-12-06.
2. **A forward observation model.** Zérah's PROSAIL is PROSPECT leaf optics + 4SAIL canopy reflectance — instantaneous spectral reflectance, not growth (`Z:183-205`). It contains no GDD, water balance, carbon balance or light-use term. It supports the *learning pattern*, not our process residual.
3. **A taxonomy of how to combine the two.** Shi's review distinguishes DL-informed PBMs from PBM-informed DL (`S:761-788`), but the taxonomy is internally blurred (`S:799-800` vs `S:784-785`) and the paper does not pick a winner: DL-informed PBM wins under injected noise (`S:1505-1507`), PBM-informed DL under few-shot sampling (`S:1559-1560, 1649-1650`).

For our contract, a genuine process residual (GDD, FAO-56, light-use) is **not constructible**: `lwir11` is TOA brightness temperature, not air temperature or LST, and no radiation, precipitation, VPD or ET0 exists in the zarr. Any differentiable term we add must be presented as a **VI-trajectory regulariser**, never as a PINN, conservation law or "physical consistency" claim.

### 2.2 Reporting-quality warnings (these are about the papers, not our results)
- **Heidari:** abstract headline R²=0.93 is the pooled all-336 fit including training rows; held-out is 0.821 (`H:36-37` vs `H:422, 466-467`). Also 336 vs 400 fields (`H:30` vs `H:79-80`), and RF compresses extremes (`H:589-590`).
- **Tanveer:** NSE=−5.0408 with R=0.2705 (p=0.3108) is described as "performing reasonably well" (`T:539-569`); "no detectable drift" (`T:38-39`) is contradicted by "observed divergence" (`T:601-605`); METRIC comparator changes from 0.80–1.50 to 0.50–0.70 between tables (`T:691, 723`); 10 m grid explicitly unvalidated (`T:277-280`).
- **Zérah:** test-set measurements were used to select configurations, an admitted over-fitting risk (`Z:984-987`), and reconstruction loss did not correlate with in-situ accuracy (`Z:988-995`).
- **Shi:** "systematic review" with one database, no query, no screened counts and no bias discussion (`S:40, 90-92`); mismatched table citations (`S:779, 2001-2002`); case-study RMSE values cannot be mapped to models from the text (`S:1516-1539, 1602-1625`).
- **Abedinzadeh:** abstract biomass NRMSE maxima (15.2%, 12.6%; `P:24-25`) understate the tables' 15.7% and 16% (`P:1510, 1560`); prose says the agreement index d is "very close to one" while Table 7 prints 0.05–0.25 (`P:1998` vs `P:1857-1947`).
- **Miranda A** is the positive counter-example: it reports the leave-one-year-out collapse honestly (max R²=0.41, several negative; `A:394-398, 442-443`) instead of hiding it.

**Rule we adopt:** never quote an abstract number without checking the split, the metric and the body. Our reports will always carry held-out metrics, n, dates, seed(s) and split hashes.

### 2.3 Same place, two papers — still not validation for us
Heidari et al. (2026) study 336 fields of the **Amirkabir Agro-industry Unit** in 2023 (`H:284`); Abedinzadeh et al. (1400/2021) study the **same Amirkabir** unit in crop year 2015–2016 (`P:314, 2131`). This makes them useful as a paired picture of one agronomic system. Neither can validate our work: their targets are measured yield / soil moisture / irrigation regimes that the zarr does not contain, and their seasons do not overlap our 2020–2025 record.

### 2.4 What we take, and what we refuse
**ADOPT (design-only):** Zérah's self-supervised reflectance→latent→differentiable-decoder→reconstruction loop; Tanveer's persistence estimator for observation gaps; Shi's noise-injection / few-shot / leave-one-site-out evaluation template; Heidari's held-out-metric and range-compression reporting discipline; Miranda's explicit bounded-intermediate idea.
**ADAPT (design-only):** a bounded residual head on an *observable-only* prior (smooth HLS VI trajectory) with HLS-derived bounds; canopy-envelope shape priors from Abedinzadeh (`P:716, 780, 788, 796`) treated as qualitative monotonicity, not fitted parameters.
**BLOCK:** weather/ERA5, ECOSTRESS/MODIS, S1, ET/LST/CWSI products, yield/biomass/soil/irrigation labels, external crop models (AquaCrop/SIMPLACE/PROSAIL), per-pixel RTM angles, PINN PDE residuals, all borrowed performance numbers as baselines.
**absent:** any ground-truth stress event, validated cycle boundary, in-situ biophysical measurement, or matching-season observation.

### 2.5 Contract-drift warning about existing repo artifacts
The already-committed `Papers/PINN_RESEARCH_MATRIX.md` (rows A2, A4, A7, B2-3, etc.) and `Papers/supervisor_consultation.html` (slides 9–12, 19) still describe weather/`AGDD`, Sentinel-1 and METRIC products as available or as possible extensions. Those statements predate the owner decision of 2026-12-06 that the single HLS zarr is the only data source and that weather cannot be declared as an extension. They should be corrected in a separate, explicit change; this note does not silently edit them. Any number or claim quoted from those artifacts must be re-checked against the current contract.

---
## 3. Heidari Motlagh, Veysi, Soltani Mohammadi & Naseri (2026)

**Artifact.** `1-s2.0-S2772375526006167-main.pdf`, 14 pp. Full text: `heidari-motlagh-2026-sugarcane-yield-variability.txt` (836 lines). Journal line *Smart Agricultural Technology* 14 (2026) 102391 (`H:1`); DOI `10.1016/j.atech.2026.102391` (`H:71`); received 9 May, accepted 12 July, online 13 July 2026 (`H:72-73`). No printed page range — article number only.

### 3.1 Question and stance
The authors pose a "yield gap puzzle": within one agro-industrial unit under "uniform irrigation and fertilization regimes", measured yields span 40–134 t ha⁻¹ (`H:78-83`). Three aims: rank drivers of yield variability, quantify interactions between dominant factors, and build a yield prediction model (`H:132-136`). This is a **supervised yield-regression and attribution** study — yield is the target, everything else a feature. It contains no label-free anomaly detector, no temporal phenology model, and no process-constrained or residual/penalty learning. `[LIT]`

### 3.2 Data and split
Amirkabir Agro-industry, Khuzestan, 31°15′–31°40′ N, 48°12′–48°30′ E, ~7 m altitude, ~198 mm annual rainfall (`H:145, 78, 84`). July–September 2023 (grand growth phase) Landsat 7/8/9 thermal → LST via single-channel algorithm, MOD11A1/MYD11A1 1 km daily, STRFM spatiotemporal fusion, 31 cloud-free images (`H:96-107, 132-137`). CWSI per Eq. (1) with hot (non-transpiring) and cold (well-watered) baselines, ET assumed zero at the hot pixel (`H:119-126`). Ancillary: soil texture from SoilGrids (`H:172-186`), saturated-paste EC salinity over 0–90 cm measured 1.7–8.0 dS m⁻¹ (`H:188-193`), water table from 128 weekly observation wells, kriged (`H:194-199`), crop age and variety (`H:188-189, 302-304`). Label: measured harvested yield for all fields (`H:523-525, 477`). Split: random field-level 70:30, n=236 train / n=100 test, no spatial or temporal blocking stated (`H:258-260`). `[LIT]`

`[LIT-internal]` Field count conflicts: 336 in the abstract and figures (`H:30, 284, 466`) versus "subdivided into 400 fields" in the site description (`H:79-80`).

### 3.3 Method
Random Forest in R 4.5.2 (`H:175-176`) on CWSI, salinity, water table depth, sand/silt/clay, variety and age; no RF hyperparameters are reported (`absent`). Interpretation by 1D/2D/3D partial dependence plots (`H:307-309, 342-346, 370-371, 408-410`). Metrics R², RMSE, nRMSE, rMBE with thresholds stated at `H:246-255`. The authors explicitly note that importance and PDP are "associative rather than causal" (`H:585-588`) and that CWSI was **not validated against ground crop water status** such as stomatal conductance or stem water potential (`H:571-576`). `[LIT-internal]`

### 3.4 Numbers, with the reporting problem
| Quantity | Value | Source |
|---|---|---|
| Predictor importance | CWSI 40.6%, soil salinity 27.1%, plant age 9.0% | `H:311-313`; abstract `H:36-37` |
| Seasonal CWSI range | 0.31–0.58; >0.5 called "severe" | `H:254-256` |
| Salinity range in fields | 2.93–4.35 dS m⁻¹; mean above the 1.7 dS m⁻¹ tolerance threshold | `H:257, 261` |
| Water table | 82–116 cm; optimum 1.0–1.2 m | `H:266, 295` |
| Train (n=236) | R² 0.965, RMSE 4.12, nRMSE 5.19%, rMBE 0.06% | `H:396-397, 421-422` |
| **Held-out test (n=100)** | **R² 0.821, RMSE 7.56, nRMSE 9.56%, rMBE 1.35%** | `H:374-375, 422` |
| Pooled all 336 fields | R² 0.93, RMSE 5.38 t ha⁻¹, nRMSE 6.8%, rMBE 0% | `H:431-435, 466-467` |
| Yield range observed → predicted | 40–134 → 44–127 t ha⁻¹ (~8% upper, 10% lower compression) | `H:459, 462, 477-478, 443-444` |
| Interaction example | salinity 3.4 dS m⁻¹ alone modest; with CWSI >0.44 yield "collapsed" | `H:348-349` |
| Irrigation triggers proposed | CWSI 0.40–0.45 young fields; 0.30–0.35 ratoons 3–5 | `H:498-499` |

`[LIT-critical]` **The abstract's headline is not the held-out result.** R²=0.93 / RMSE=5.38 is explicitly computed "across all 336 study fields" (`H:466-467`) and therefore includes the 236 training rows. The genuinely held-out result is R²=0.821 / RMSE=7.56 / nRMSE=9.56% (`H:422`); the paper itself reports the 0.144 R² drop (`H:382-383`). The abstract (`H:36-37`) does not disclose which set it describes. This is a concrete argument for always reporting held-out metrics in our own work, and for never quoting a paper's abstract number without checking the split.

`[LIT-internal]` Other acknowledged weaknesses: single season and single unit, no inter-annual variability (`H:568-571`); simplified empirical CWSI with an unvalidated zero-ET hot baseline (`H:571-576`); STRFM edge uncertainty (`H:577-579`); SoilGrids coarseness (`H:580-581`); kriging from 128 wells smoothing extremes (`H:582-584`); unmeasured pest, nutrient and harvest-timing effects (`H:585-588`); RF compression limiting "diagnosing the most extreme outlier fields" (`H:589-590`); transfer untested (`H:590-594`); data available only on request (`H:596`).

### 3.5 Transferability
| Item | Tag | Guard |
|---|---|---|
| Yield target and field-level importance ranking | **BLOCK** | Yield labels are `absent` in the zarr; no supervised attribution can be reproduced or used as truth. |
| Daily Landsat–MODIS fused LST → CWSI | **BLOCK** | MODIS products and LST are `absent`; `lwir11` is TOA brightness temperature, not LST. |
| Salinity, water table, SoilGrids texture, age, variety | **BLOCK** | All `absent`; the boundary geojson supplies geometry only, not attributes. |
| Nonlinear co-stress interaction framing | **ADAPT** | The finding is associative under yield supervision (`H:585-588`); at most motivate response-curve analysis of self-supervised anomaly scores, never a causal or diagnostic claim. |
| Random 70:30 field split | **BLOCK** | Our 32 fields require leave-one-field-out and leave-one-time-out with both HLS sensors held out together. |
| Honest train/test gap and range-compression reporting | **ADOPT** | Reporting discipline only; recompute on our data. |
| "Yield gap under uniform management" motivation | **ADAPT** | Problem framing for label-free deviation detection `[design-only]` only. |

### 3.6 Verdict
This paper does not raise our claim rung. Its target and every "driver" are `absent` under our contract; its thermal predictor needs an LST retrieval and hot/cold anchors we cannot form from TOA brightness temperature; and it contains no label-free or process-constrained component. Its own caveats say the attribution is associative and the CWSI unvalidated against plant water status, so even within its own domain "diagnostic" outruns the evidence. Its value to us is methodological: the abstract/body metric mismatch and the RF range compression are warnings about headline numbers and saturation, and the same-site problem framing is context, not evidence. L1/L2 unchanged; L4/L5 remain out of reach.

---

## 4. Tanveer et al. (2026)

**Artifact.** `land-15-01822.pdf`, 16 pp. Full text: `tanveer-2026-physics-informed-eo-crop-evapotranspiration.txt` (893 lines). *Land* 2026, 15, 1822; DOI `10.3390/land15101822` (`T:62`); received 2 September, published 28 September 2026 (`T:44-49`). Ten authors, affiliations at `T:6-16`.

### 4.1 Question and stance
Bridge "spatially rich but temporally discontinuous Earth observation" and "temporally continuous but infrastructure-intensive field sensing" (`T:147-154`). The proposed AquaVolt-AI "predicts a residual crop coefficient adjustment (δKc) while retaining biophysical constraints derived from the FAO-56 formulation" (`T:158-162`), advertised as a bounded residual correction to the dual crop-coefficient model in a serverless architecture (`T:52-54`). This is structurally the closest paper in this batch to our planned residual/penalty design. `[LIT]`

### 4.2 Data and evaluation design
UC Davis Russell Ranch, 38.54° N 121.87° W (`T:272-273`), a virtual 16×16 = 256-sector grid at 10 m (`T:274-275`). Inputs: Open-Meteo hourly T, Rn, RH, u2 (`T:284-285`); Sentinel-2 B4/B8/B11 at 10 m (`T:286-288`); ECOSTRESS LST (`T:289-292`). Validation: one CIMIS station, N=36 daily observations, 28 June–3 August 2026 (`T:32-33, 458-462`); weights trained only on data before the window, hyperparameters anchored to FAO-56 bounds rather than tuned on a validation subset (`T:488-492`). `[LIT]`

`[LIT-internal]` The 10 m spatial accuracy is explicitly **not** independently validated: validation "is temporal, based on a single CIMIS reference station, and does not independently confirm sub-field (10 m) spatial accuracy" (`T:277-280`). ECOSTRESS is called "thermal ground-truth calibration" in methods (`T:289-292`) but later "served as a model input feature, not as the validation reference" (`T:461-462`).

### 4.3 Method
FAO-56 Penman–Monteith ET0 (`T:344-350`), Rn ≈ 0.77·Sd·0.0036 MJ m⁻² h⁻¹ (`T:358-359`), dual coefficient `ETc = (Ks·Kcb + Ke)·ET0` with `TAW`, `RAW = p·TAW`, `p = 0.5` (`T:364-375`); NDVI (`T:381-383`), SAVI with L=0.5 (`T:393-396`), logistic Kcb prior with Kcb,min=0.15, Kcb,max=1.10, β=12.0, NDVI0=0.40 (`T:400-405`). The learned head is an MLP over x ∈ ℝ⁶ = [NDVI, NDWI, SAVI, T, Rn, Dr] (`T:411-413`), producing `δKc = 0.15·tanh(W₂σ(W₁x+b₁)+b₂)` — a **bounded residual** in [−0.15, +0.15] (`T:425-426`). Loss `Ltotal = Ldata + λupper Lupper + λlower Llower` with two hinge penalties, Kc,max=1.20, ETc,min=0, λupper=λlower=10 (`T:430-455`). Gap state-estimator: Kcb persistence with τplat=14 days, αsen=0.005 day⁻¹ (`T:639-642`), Ke decay γevap=0.25 day⁻¹ (`T:645-648`), fallback ET0,hourly from Open-Meteo **or ERA5-Land** (`T:651-657`). Network depth, optimiser, learning rate, epochs and seed are `absent`; NDWI is used at `T:413` but never defined (`absent`). `[LIT]`

`[LIT-critical]` Despite the claim of maintaining "mass and energy balance at all times" (`T:258-259`), Eqs. (10)–(13) contain no energy-balance residual — only bound and hinge penalties on Kc/ETc. The "physics" is a parameterisation prior, not a conservation constraint.

### 4.4 Numbers
Window 36 days; outage 25 July–3 August 2026, t₀ = 24 July, ΔT = 9 days (`T:615-626`). Table 1 (`T:543-563`): RMSE **0.3000 mm day⁻¹**, MAE **0.2688 mm day⁻¹**, Pearson R **0.2705**, p **0.3108**, Willmott d **0.4629**, NSE **−5.0408**, σy² ≈ 0.015 mm² day⁻². Comparators quoted: METRIC/SEBAL RMSE 0.80–1.50 mm day⁻¹ (`T:570-571, 685-698`); LSTM/RNN 0.75–1.10, physics-guided RNN 0.60–0.85, METRIC 0.50–0.70 in Table 3 (`T:709-729`). `[LIT]`

`[LIT-critical]` Several internal contradictions make the headline unusable as evidence of skill:
- NSE < 0 means the model is **worse than predicting the observed mean**; R=0.2705 with p=0.3108 is not significant, yet the paper reads the small RMSE as "performing reasonably well" (`T:539-541, 566-569`). The regression scatter clusters only in 1.5–2.0 mm day⁻¹ (`T:473-477`), so the low RMSE is achieved on a near-constant target.
- Mean ȳ ≈ 6.80 mm day⁻¹ (`T:578`) is incompatible with that plotted range and with σy²≈0.015 (σ≈0.12).
- Abstract and conclusion claim "no detectable drift" (`T:38-39, 746-747`) while Section 3.4 reports "observed divergence in the central portion of the window" (`T:601-605`).
- METRIC RMSE is 0.80–1.50 in `T:570-571`/Table 2 but 0.50–0.70 in Table 3 (`T:723`); the evaluation window (28 June–3 August, `T:459`) differs from the NSE derivation's "28 July–3 August" (`T:579`).
- Limitations: single site, single peak-summer window, no full growth stages, single station, N=36 limiting statistical power (`T:618-623, 761-770`).

### 4.5 Transferability
| Item | Tag | Guard |
|---|---|---|
| Bounded residual on a process prior (scaled tanh head) | **ADAPT** | Keep the architecture pattern but apply it to an observable-only VI prior; Kcb/Kc/ET0 cannot be formed. |
| Double-bounded hinge penalties | **ADAPT** | Retain penalty structure with HLS-derived bounds; do not call it mass/energy balance. |
| Persistence state-estimator through observation gaps | **ADOPT** | Directly relevant to HLS cloud gaps, but persist a VI-derived state; the ET0/ERA5-Land fallback is forbidden. |
| Train-before-window / fixed-hyperparameter holdout logic | **ADOPT** | Mirror with whole-field and whole-date holdouts, both HLS sensors together. |
| FAO-56 dual Kc, Penman–Monteith, TAW/RAW, Kcb prior | **BLOCK** | All need weather, ET0 and soil-water inputs that are `absent`; weather cannot be reintroduced as an extension. |
| ECOSTRESS thermal input | **BLOCK** | `absent`; `lwir11` is TOA brightness temperature, not an LST calibration reference. |
| Sentinel-2 red/NIR/SAVI indices | **ADOPT** | HLS L30/S30 carry analogous sr-scaled bands (NDWI as used at `T:413` is undefined). |
| 256-sector 10 m map | **BLOCK** | Authors disclaim spatial validation; our fields require mask, erosion and spatial-coherence checks. |
| Borrowed RMSE comparators | **BLOCK** | Different data and target; we need our own B0/B1 baselines. |

### 4.6 Verdict
The architecture pattern is useful — bounded residual plus persistence through gaps — but the prior itself is weather-driven FAO-56 and cannot be imported. The empirical support is thin: N=36, one station, non-significant correlation, NSE=−5.04, an unvalidated 10 m grid, and a "no drift" headline contradicted by the body. It raises no rung for us. It is best cited as a cautionary example of physics-sounding losses under weak validation, and as motivation to pre-register drift and spatial-coherence tests in our own L1→L2 experiments. No stress or ET claim transfers.

---

## 5. Miranda et al. — two related texts (2024 workshop, 2025 preprint)

**Artifacts.** `2501.00502v1.pdf` → `miranda-arxiv2501.00502-exploring-pinn-yield-loss.txt` (377 lines; denoted `B`); `2025 Miranda et al. - Informed Learning ….pdf` → `miranda-2025-informed-learning-drought-stress.txt` (593 lines; denoted `A`). The PDF metadata title of B is a stale "A template for the arxiv style"; the printed title is at `B:1-2`. Identities as printed: B = Miranda, Charfuelan & Dengel, arXiv:2501.00502v1, 31 Dec 2024, NeurIPS 2024 "Tackling Climate Change with Machine Learning" workshop (`B:5, 15, 106`); A = Miranda, Charfuelan, Valdenegro Toro & Dengel, arXiv:2510.18648v1, 21 Oct 2025, code at `github.com/mmiranda-l/Yield-Loss` (`A:3, 17, 39`).

### 5.1 Relationship between the two texts
They are the **same research line at two stages, not a preprint/reprint pair**: identical SwissYield data (54,098 samples, 54 cereal yield maps, Switzerland 2017–2021, 10 m; `A:220-228`, `B:221-224`), identical FAO-56 ETx simulation, identical yield-response equation `Yl = 1 − Ya/Yx = Ky(1 − ETa/ETx)` (`A:152`, `B:177`), identical two-component loss with three indicator penalties (`A:274-287`, `B:199-213`), identical 128-unit LSTM with two single-channel outputs for Ky and ETa (`A:298-301, 340-341`, `B:192-195`), and the same RNN/Transformer baselines with K=10 CV. A adds attention (PG-LSTMattn), 10-member deep ensembles, soil data from SoilGrids/Hihydrosoil, explicit `0 ≤ ETa ≤ ETx`, Leave-One-Year-Out transfer, a constant-Ky ablation, MAPE/Bias and more figures. `[LIT]` **Neither text cites the other** (`A:591-593` lists a different Miranda IGARSS 2025 paper; `B` has no `2510.18648`), so we describe A as a substantially expanded later version of B's method, not as its preprint.

### 5.2 Mechanism — what is learned, what is prescribed
Prescribed: FAO-56 Penman–Monteith ETo (`A:156-162`), `ETx = Kc·ETo` (`A:181, 186-190`), `ETa = Ks·Kc·ETo` (`A:202`), yield response with Ky>1 = sensitive, Ky<1 = resilient (`A:152, 168-179`); `Yx = max(Ya)` over the dataset (`A:234-237, B:225`). Learned: `fθ(x) = [ETa, Ky]` at each time step via a 2-layer LSTM, 128 hidden units, dropout 0.2 (`A:298-301, 340-341`, `B:189-195`). Loss `Ltotal = λ1 Ll + λ2 Lphys`, `Ll = E[(ŷa−ya)²]`, and `Lphys = E[1{ETa<0}ETa² + 1{ETa>ETx}(ETa−ETx)² + 1{0≤ETa≤ETx}(ETa−ETx)²]` (`A:274-287`, `B:199-213`): the third term pushes ETa toward ETx, i.e. toward small loss. `[LIT]`

`[LIT-critical]` This is a **loss-shaped** physics constraint, not a PDE residual; the "physical consistency" reference is an externally simulated ETx. The learned ETa is never validated against measured ET — A states that "ground truth samples of the actual ET are required to estimate the accuracy of this method" (`A:516-519`). B asserts ETx "sufficiently accurate" from an external citation (`B:191-192`). The "drought stress" is a yield-supervised proxy, not an observed stress state.

### 5.3 Data (all `absent` for us)
ERA5 weather (`A:253-255, 271-273`; `B:229-230`), SoilGrids + Hihydrosoil (`A:258-259`), FAO-56 ETx simulated with `pyfao56` (`A:249-251`, `B:226-227`), Sentinel-2 at 10 m (`A:263-266`, `B:228-229`), pixel-level combine-harvester yield at 10 m (`A:221-228`, `B:221-224`). B's simulation baseline fails with R²=−6.92 because 30 km weather cannot predict pixel-level water use (`B:251-254, 276`). `[LIT]`

### 5.4 Numbers
| Result | A (2025 preprint) | B (2024 workshop) |
|---|---|---|
| Best in-sample R² | 0.82 PG-LSTMattn, MAE 0.59 t/ha, RMSE 0.86, MAPE 0.11% (`A:383-386`) | 0.77 PI-RNN vs Transformer 0.78, RNN 0.75; simulation −6.92 (`B:272-278`) |
| Ablation | constant Ky=1.05 drops PG-LSTMattn to R² 0.26 / RMSE 1.73, PG-LSTM 0.74 / 1.02 — a 48 p.p. gap (`A:429-434`) | S2-only 0.75, weather-only 0.46, S2+weather 0.77 — a 21 p.p. modality gain (`B:281-286`) |
| Time transfer | Leave-one-year-out maximum R² 0.41; most years ≤0.3, several negative (`A:394-398, 442-443`) | `absent` |
| Other | predicted yield-loss vs predicted ET Pearson −0.45 (`A:418-421`); 10 deep ensembles (`A:362-367`) | "initial results" (`B:141`) |

`[LIT-internal]` A concedes only minor differences between maximum and actual ET (`A:291-293`), that Ky is a free parameter with higher uncertainty (`A:402-403`), that limited data causes "dramatic performance degradation" in LOYO (`A:506-511`), and that all models struggle on unknown years (`A:388-389`).

### 5.5 Transferability
| Item | Tag | Guard |
|---|---|---|
| Full yield-loss / drought-stress method | **BLOCK** | Requires ERA5, simulated ETx, soil data and 10 m yield labels; all `absent`. |
| ETx simulation and 30 km weather | **BLOCK** | No weather of any kind is permitted; TOA brightness temperature is not ET or LST. |
| Yield labels and `Yx = max(Ya)` | **BLOCK** | Both the data loss and the terminal condition are undefined without them. |
| 10 m super-resolution of ETa | **BLOCK** | Produced by S2 + yield maps; our grid is 30 m with no finer target. |
| Sequence encoders, attention, early fusion, K-fold CV | **ADOPT** | Data-agnostic mechanics only; without a yield target they become unsupervised representation learners. |
| Deep-ensemble spread | **ADOPT** | Model-agnostic, but here spread is under label supervision, not calibrated to truth. |
| Bounded-residual idea | **ADAPT** | Only the shape "learn a quantity bounded by a prescribed reference" could be recast as a VI-progress constraint; the ETx reference and yield meaning do not transfer. |

### 5.6 Verdict
Neither text is usable as a method on our data: remove weather, simulated water use, or yield labels and either ETx (the bound and normaliser in every loss term) or `ya` (the data loss and target) ceases to exist. Our zarr supplies none of the three. A is a well-controlled yield-prediction study with an honest and severe time-transfer collapse; B is a short workshop note with "initial results" whose headline R² is below a plain Transformer. The reusable residue is architectural — sequence encoders, ensemble spread, the shape of a bounded residual — none of which constitutes physical consistency or stress detection for our fields. Treat as `[design-only]` inspiration for a phenology-phase consistency constraint at L1→L2 only.

---
## 6. Zérah, Valero & Inglada (2024)

**Artifact.** `2024 - Physics-Constrained Deep Learning … PROSAIL Inversion ….pdf`, 27 pp. Full text: `zerah-2024-physics-constrained-prosail-inversion.txt` (1,530 lines). *Remote Sensing of Environment* 312 (2024) 114309 (`Z:1`); DOI `10.1016/j.rse.2024.114309` (`Z:70`); received 19 Dec 2023, accepted 2 July 2024, online 3 Aug 2024 (`Z:71-72`). CC BY 4.0.

### 6.1 Question and the inversion problem
Aim: a physics-driven probabilistic deep method for PROSAIL inversion that embeds a *differentiable* PROSAIL decoder in the network and retrieves all input parameters end-to-end (`Z:156-159`). Named contributions: train advanced regressors on **real unlabeled Sentinel-2 images without simulations**, constrain retrieval with priors on physical variables, and exploit spatial context (`Z:174-177`). Evaluation: LAI and CCC against in-situ measurements from four campaigns at three European sites, compared with SNAP's Biophysical Processor (`Z:34-38`). The authors' own account of difficulty is unusually useful: inversion is "notoriously ill-posed" because several canopy parameter sets match the same reflectance (`Z:84-86`); simulated training distributions rarely match reality and the true joint biophysical distribution is unknown (`Z:89-98`); simulation design requires choosing distributions, ranges and arbitrary dependencies (`Z:107-117`); LUT search is too slow per pixel for large areas (`Z:118-124`); and non-parametric methods need in-situ labels that are "difficult or even impossible" to obtain (`Z:103-107`). `[LIT]`

### 6.2 Setup
Forward model: PROSPECT-5 + 4SAIL, 400–2500 nm, Campbell ellipsoidal leaf-angle distribution, Lambertian soil as wet/dry linear mixture (`Z:183-205`); a differentiable PyTorch implementation allows batched simulation and gradient back-propagation (`Z:200-203`); simulated spectra are integrated against S2 band-response functions (`Z:204-205, 1200-1209`). Definition intervals (Table 2): N 1.2–1.8, Cab 20–90 μg cm⁻², Cw 0.0075–0.075 cm, Cc 5–23 μg cm⁻², Cm 0.003–0.011 g cm⁻², Cb 0–2, LAI 0–10, α 30–80°, h 0–0.5, ρS 0–1, rS 0.3–3.5 (`Z:320-323`). `[LIT]`

`[LIT-internal]` LAI upper bound is 10 in Table 2 (`Z:323`) but 15 in the sampling Table 3 (`Z:486`), unexplained. Sampling distributions are truncated Normals, some with bounds "arbitrarily chosen" (`Z:228-229, 480-490`). No explicit noise-injection model is printed (`absent`); the only noise-like bound is MAJA atmospheric-correction uncertainty RMSE ≈ 10⁻² (`Z:628`). Training used 23,984 patches of 32×32 (24,559,616 pixels), 1,728 validation patches, 108 test patches of 128×128, over 14 MGRS tiles, 2016–2019, cloud coverage <3% (`Z:414, 441-446, 526-543`); the body describes 512×512 ROIs split into 14/1/1 disjoint 128×128 patches (`Z:448-451`), so patch geometry is internally inconsistent. `[LIT-internal]`

### 6.3 Architecture and losses
A VAE whose decoder is replaced by the deterministic differentiable PROSAIL decoder: the encoder outputs distribution parameters for each PROSAIL variable, samples pass through PROSAIL and S2 band integration to reconstruct reflectance, and gradients flow through the whole stack although only the encoder is trained (`Z:231-291`). Values are two-sided truncated Normals rescaled to [0,1]; KLD drives latents toward uniform priors over the definition ranges (`Z:231-234, 294-300`). Encoders: a pixel-wise MLP and a 3×3/1×1 CNN, both three residual blocks, 32 neurons wide, ReLU (`Z:251-267, 350-358`). Loss: `L_PROSAIL-VAE = L_rec + β_KL L_KL` with Gaussian NLL reconstruction (`Z:243-262, 247`); β_KL ∈ {0,1,2} and prior subsets NP/L/LC/AV (`Z:726-772`). Baselines: a 66-weight two-layer BVNET trained on 40,000 simulations per set (`Z:287-292, 652-655`) and MPSR with truncated-Gaussian NLL (`Z:327-342, 753-756`). `[LIT]`

### 6.4 Numbers
In-situ reference: 211 LAI and 121 CCC measurements from four campaigns at three sites (`Z:34-35, 505`); CCC = LCC × LAI (`Z:577`). Table 6 (`Z:900-909`):

| Method | LAI RMSE BelSAR / Barrax18 / Barrax21 / Wytham / all | CCC RMSE Barrax18 / Barrax21 / Wytham / all |
|---|---|---|
| SNAP BP | 1.22 / 1.43 / 0.48 / 1.77 / **1.24** | 83.92 / 84.53 / 101.35 / **88.08** |
| PROSAIL-VAE | 1.30 / 1.42 / 0.72 / 1.21 / **1.16** | 27.60 / 20.51 / 80.78 / **42.33** |

PROSAIL-VAE overall LAI MPIW 4.04, PICP 0.95; CCC MPIW 138.18, PICP 0.94 (`Z:908-909`). BelSAR CCC cells are `absent`, not zero. MPSR CCC RMSE ≈45–50 vs PROSAIL-VAE ≈40–65 μg cm⁻² (`Z:818-820`); CWC saturated at 0.17 cm and CCC at 250 μg cm⁻² (`Z:855-857`). Simulation-distribution mismatch experiments used 40,000 training samples and showed a configuration with KLD=8.75 still among the best in-situ RMSE (`Z:650-660, 677-681`). `[LIT]`

`[LIT-internal]` Model selection used the in-situ test data to pick configurations — "this selection criterion can lead to an over-fitting risk since testing data should be never used for setting hyper-parameters" (`Z:984-987`) — and reconstruction loss did not correlate with in-situ accuracy (`Z:988-995`). The spatial encoder brought "no notable difference" (`Z:862-863, 923-930`). Most inferred variables (N, Cab, Cc, Cb, Cw, α, Cm) lack in-situ validation; discovered correlations "cannot be guaranteed to match the true biophysical variables correlations" (`Z:1046-1053, 1080-1085`); non-vegetation surfaces were not filtered from training (`Z:1018-1021`).

### 6.5 Transferability
| Item | Tag | Guard |
|---|---|---|
| Self-supervised reflectance → latent → differentiable decoder → reconstruction, no labels | **ADOPT** | This is the one pattern directly executable on our zarr: sr-scaled HLS reflectance is both input and reconstruction target, with no external label. |
| Probabilistic latents and interval diagnostics (MPIW/PICP) | **ADOPT (pattern only)** | Can be scored against held-out reflectance reconstruction, but **not** against any biophysical truth — the zarr has none. |
| PROSAIL/PROSPECT-5+4SAIL decoder | **BLOCK** | Needs 1–7 nm PROSPECT spectra, S2 response functions, solar irradiance and per-pixel observation angles, none in the zarr; per-pixel angles are `absent` from its metadata. |
| Table 2/3 parameter priors as numbers | **BLOCK** | Those dependencies are admittedly "arbitrarily imposed" (`Z:113-117`) and not measured on our fields. |
| LAI/CCC/Cw in-situ evaluation and SNAP baseline | **BLOCK** | No in-situ biophysicals and no SNAP output in the zarr; baseline must be HLS-only (persistence/no-change reconstruction). |
| Fmask and cloud filtering | **ADAPT** | Their S2 patches were pre-filtered to <3% cloud; HLS `fmask` is bit-packed float32 (cast to uint8; 255=nodata), so polygon masking, 1 px erosion and bit tests are required first. |
| 57 dual-sensor dates | **ADAPT** | Must be collapsed/weighted, never double-counted, and both sensors of a date held out together. |
| Spatial CNN encoder | **ADAPT (low priority)** | No measured benefit here (`Z:862-863`) and our 100×164 tiles are far smaller than their 512×512 patches. |
| `lwir11` usage | **BLOCK** | PROSAIL has no thermal component; `lwir11` is TOA brightness temperature, not LST or a PROSAIL observable. |
| Stress / phenology interpretation of inferred variables | **BLOCK** | Their own correlations are not guaranteed real; our cycle boundaries are unvalidated and no stress labels exist. |

### 6.6 Verdict
The architecture philosophy transfers; the physics does not. PROSAIL is a **forward observation model of instantaneous reflectance** (PROSPECT leaf optics + 4SAIL canopy reflectance), not crop-growth process physics: there is no GDD, FAO-56, light-use, water or carbon balance term anywhere in the paper (`Z:183-205` and passim). So it cannot supply the process-constrained residual our line is built around, and its validation is narrow (211 LAI, 121 CCC, four European campaigns) with self-admitted test-set model selection. What is legitimate is a reflectance→latent→differentiable-decoder→reconstruction learner on HLS alone, with truncated/bounded latents and interval diagnostics on reconstruction error — presented as a trajectory model, not as LAI/CCC retrieval or stress detection. Claim ceiling unchanged: L1 → L2. `[design-only]`

---

## 7. Shi et al. (2025)

**Artifact.** `2504.16141v1.pdf`, 39 pp. Full text: `shi-2025-deep-learning-meets-process-based-models.txt` (2,165 lines). arXiv:2504.16141v1 [cs.LG], 22 Apr 2025 (`S:12`). Authors: Yue Shi, Liangxiu Han, Xin Zhang, Tam Sobeih (Manchester Metropolitan University), Amit Kumar Srivastava, Krishnagopal Halder, Frank Ewert (ZALF), Thomas Gaiser, Nguyen Huu Thuy, Dominik Behrend (University of Bonn) (`S:5-27`). **Venue: `absent`** — no journal or conference is printed; the "Running Title for Header" placeholder recurs. `[LIT]`

### 7.1 Taxonomy
Differentiable modelling is the unifying frame — "a continuum of hybrid approaches integrating process-based and DL techniques" with end-to-end differentiability (`S:755-760`). Two primary frameworks (`S:761-788`):
- **DL-informed PBMs** — DL components embedded inside a process model to refine poorly understood or expensive processes while the mechanistic structure stays intact (`S:763-765, 791-803`): differentiating through numerical models (`S:825-882`) and DL-dominant models with physical operators such as mass-balance constraints on LSTM flux estimates (`S:883-891`).
- **PBM-informed DL** — the PBM acts as a structural constraint steering learning and reducing the optimisation search space (`S:784-787, 909-920`): surrogate models emulating a PBM (`S:1013-1071`) and PINNs embedding conservation laws via automatic differentiation (`S:1072-1094`). `[LIT]`

`[LIT-critical]` The taxonomy is not clean: the "Constrained Learning" bullet under DL-informed PBMs describes restricting *DL* training with process priors (`S:799-800`), which is the paper's own definition of PBM-informed DL; conversely the PBM-informed equations (13–15) *replace* process subcomponents with NNs (`S:930-944`), the DL-informed operation. Several table citations are mismatched to their claimed application (Artemis/CNN crop phenotyping vs a GAN art paper at `S:779, 2001-2002`; CO2FIX Hybrid biomass vs a mangrove carbon paper at `S:969, 2034-2036`). Do not rely on those table-level claims.

### 7.2 "Systematic" review protocol
Only **Web of Science** is named (`S:90-91`). No search string, no other database, no inclusion/exclusion criteria, no screening flow, no counts of screened or included papers, no PRISMA statement and no selection-bias discussion are printed anywhere in 39 pages. Years 2021–2025 are inferable only from Fig. 1's axis (`S:243`); bar values are not recoverable, so publication counts are `absent`. `[LIT-critical]` Read as a narrative scoping review, not a systematic review; the 148-item reference list (`S:1717-2160`) is not stated to be the screened set.

### 7.3 Case study
Explicitly "an illustrative case study … provides a simplified representation", not exhaustive (`S:1381-1384, 1409-1412`). Crop dry biomass is the target (`S:1395`); species is `absent`. PBM = SIMPLACE computing radiation, LAI and PAR mechanistically (`S:1397-1399`); DL = LSTM for temporal dependencies (`S:1400-1401`). DL-informed hybrid differentiates through SIMPLACE so the LSTM refines uncertain PBM parameters (`S:1402-1404`); PBM-informed hybrid inserts SIMPLACE constraints into LSTM training "following the PINNs framework" (`S:1405-1407`). Three German sites, daily temperature over 68 years, first 48 years (1951–1999) calibration and last 20 (1999–2019) evaluation (`S:1416-1419, 1462-1464`); "station-based biomass observations" treated as noise-free ground truth (`S:1485-1486`). `[LIT]`

Experiments: Gaussian noise 1×/2×/3× (`S:1486, 1496-1497`), few-shot subsets of 7/3/1 years (`S:1467-1472, 1554-1556`), and two-site training with the third site held out (`S:1473-1476, 1569-1573`). Results are mostly qualitative: hybrids "outperform both the vanilla PBM and DL models" under noise (`S:1505-1508`), hybrids "comparable to the PBM model and outperform[ing] the vanilla DL model" in few-shot (`S:1557-1563`), and "accurate predictions in validation locations" spatially (`S:1572-1573`). Printed RMSE values: 29.71, 18.52, 12.29, 10.76 in the 3×-noise figure (`S:1516-1539`) and 29.71, 33.82, 22.91, 19.65 in the 5%-subset figure (`S:1602-1625`); panel-to-model mapping is not recoverable from extracted text. R² values, seeds, epochs, learning rates, parameter counts and spatial-transfer metrics are `absent`. `[LIT]`

`[LIT-internal]` Inconsistencies: 75 km² "each" vs 25 km² "each" (`S:1416-1417`); 48 calibration years vs a 40+10 split (`S:1462-1466`); 1999 in both train and evaluation ranges (`S:1418`); 1% vs 1.4% for the one-year subset (`S:1467, 1471`); noise described as contaminating biomass (`S:1485-1486`) but figure captions say weather inputs (`S:1497, 1546`); RMSE 29.71 reused as the first panel in two different figures (`S:1516, 1602`).

### 7.4 What the review actually concludes
Global wording: hybrids "consistently outperform" standalone PBMs and DL models (`S:46-47, 1663-1667, 1577-1580`). `[LIT-critical]` But the ranking is scenario-dependent: under injected noise **DL-informed PBM** is better (`S:1505-1507`, no mechanistic explanation), while in few-shot settings **PBM-informed DL** wins "likely due to its ability to encode physical constraints that compensate for the lack of training data" (`S:1559-1560, 1649-1650`); no ranking is given for spatial transfer. So this paper does **not** cleanly support choosing PBM-informed DL over DL-informed PBM for our case.

Author-stated challenges: PBM data hunger, equifinality, static coefficients and poor scaling (`S:457-496`); DL label hunger, black-box behaviour, rare-event failure and compute cost (`S:694-738`); hybrid interpretability of intermediate diagnostic variables (`S:904-907`), surrogate retraining (`S:1070-1071`), PINNs needing retraining per initial/boundary condition and being confined to MLP-like architectures (`S:1082-1086`); recommendations for attention, ablations, benchmarks, Bayesian uncertainty and cross-disciplinary work (`S:1669-1697`).

### 7.5 Transferability
| Item | Tag | Guard |
|---|---|---|
| LSTM temporal encoder | **ADOPT** | Train on masked, erosion-filtered HLS series; collapse 57 dual dates and hold both sensors together. |
| Noise injection, few-shot subsets, leave-site-out protocol | **ADOPT (evaluation design)** | Inject perturbations into HLS reflectance and report them as synthetic; "unseen location" = leave-one-field-out among 32 fields, never a regional or stress claim. |
| Attention, ablation/sensitivity, Bayesian uncertainty | **ADOPT (design-only)** | Post-hoc importance on reflectance bands is hypothesis-generating, not mechanistic explanation. |
| PBM-informed DL "spirit": process-inspired inductive bias | **ADAPT (design-only)** | Only within-zarr constraints (smoothness/monotonicity of masked VI trajectories) are admissible; call them trajectory regularisers, not conservation laws. |
| SIMPLACE engine, differentiating through a calibrated PBM, PBM surrogate | **BLOCK** | No PBM, weather, soil, cultivar or management inputs exist in the zarr; a self-invented growth equation fitted to the same VI would be circular, not process-based. |
| PINN PDE residuals with initial/boundary conditions | **BLOCK (strict)** | Requires derivatives of state variables plus forcings absent from the zarr; any differentiable phenology-progress residual must not be called a PINN or physical consistency. |
| GDD / FAO-56 / light-use residual | **BLOCK** / `absent` for light-use | No temperature, ET0, VPD, radiation or precipitation; TOA brightness temperature is not air temperature. |
| HPC/GPU ODE/PDE scaling | **BLOCK (not applicable)** | Machine is CPU-only, ~23 GiB RAM; differentiable simulation at that scale is out of scope. |
| In-situ biomass benchmarking | `absent` | No biomass or yield labels exist; no L3+ evaluation or stress claim follows. |

### 7.6 Verdict
The case study is not directly transferable: it rests on 68 years of daily weather, station biomass treated as truth, a calibrated SIMPLACE engine and three German sites, all `absent` or forbidden here. Its review protocol is too thin to carry evidential weight and its case-study numbers are unassigned RMSE values without R² tables, seeds, hyperameters or spatial metrics. What transfers is the evaluation template (noise/few-shot/leave-site-out) and the general idea of a process-inspired inductive bias, both `[design-only]`. Under our contract no genuine PBM residual (GDD, FAO-56, light-use) is constructible, so any implementation should be presented as a process-constrained VI-trajectory model with an honest L1→L2 ceiling via synthetic perturbation and field/time holdouts, and no stress detection claim.

---
## 8. Abedinzadeh, Bakhshandeh, Andarzian, Jafari & Moradi Telavat (1400 / 2021)

**Artifact.** `iut-v25n3p95-en.pdf`, 20 pp. Full text: `abedinzadeh-1400-aquacrop-sugarcane-water-optimization.txt` (2,151 lines), extracted with default reading order and normalized as described in the provenance section. The extraction is **two-column-interleaved and frequently scrambles prose lines**; tables and the printed English abstract (`P:2116-2150`) are used as authoritative for numbers, and scrambled prose is flagged rather than silently repaired. Journal of Water and Soil Science, Vol. 25, No. 3, Fall 2021 (`P:1-2, 2114`); Persian pp. 95–113, English abstract p. 114 (`P:41, 2111, 2150`); no DOI printed (`absent`). Received 1399/6/17, accepted 1399/9/29 = 7 Sep / 19 Dec 2020 (`P:14, 2123`). `[LIT]`

### 8.1 Question and setting
Can AquaCrop, calibrated and validated on one season's field measurements, simulate canopy cover, biomass and root-zone soil moisture across a 40–80% soil-moisture-depletion irrigation gradient and then select a water-saving schedule? (`P:20-23, 274-282, 1610-1615`). Motivation is explicitly Khuzestan: Iran lies in the dry belt and is among 66 countries expected to face water stress within half a century (`P:18, 47-51`); sugarcane already covers over **85,000 ha** in Khuzestan (`P:18-19, 2127`). `[LIT]`

### 8.2 Design
Amirkabir sugarcane cultivation and industry company, 45 km south of Ahvaz, ~30°50′ N, ~7 m asl (`P:318, 328-329`), crop year 1394–95 = 2015–2016 (`P:310, 2131`). Cultivar **CP69-1062** (`P:314, 2131`). Two planting dates D1 (20 Mordad) and D2 (10 Shahrivar) (`P:554, 669, 877, 896`). Five irrigation treatments starting at **40, 50, 60, 70 and 80%** soil-moisture depletion (`P:21-22, 555-590, 2130`), each event a fixed **90 mm** (`P:620`). 2×5 factorial, 3 replicates, 30 plots of 100 m² (`P:549-552, 594-606`). Measured: gravimetric soil moisture (1 m sampling, oven 107 °C/24 h; `P:577-584, 610-618`), canopy cover by Crop Green Tracker (`P:710`), dry biomass and yield (`P:1617-1646`). Weather from the company station, CO₂ from Mauna Loa default (`P:648-658`). `[LIT]`

### 8.3 Model, split and fit
AquaCrop 6; Doorenbos–Kassam yield response, `CC = CC₀·e^(CGC·t)`, `Tr = Ks·CC·Kc·ET₀`, `B = WP*·Σ(Tr/ET₀)` (`P:661, 678-691, 716, 726, 732-738`). Calibrated parameters include CC₀=0.69%, CCmax=98%, HI=82%, plant density 13.9 plants m⁻²; defaults include base/upper temperature 10/30 °C, CGC=13 % d⁻¹, WP*=17 g m⁻², Kc(full cover)=1.1 (`P:753-872`). D1 used for calibration, D2 for validation with parameters unchanged (`P:876-879, 892-908, 1040-1059`). `[LIT]`

| Variable | Calibration NRMSE | Validation NRMSE | R² |
|---|---|---|---|
| Canopy cover | 2.1–15.6% | 3.8–18.3% | 0.98–0.99 (`P:24-25, 1230-1328, 2135`) |
| Biomass | 6.2–15.2% in abstract; table has **15.7%** | 9.5–12.6% in abstract; table has **16%** | ≈0.99 (`P:24-25, 1492-1576, 1510, 1560, 2134-2135`) |
| Root-zone soil moisture | 11.6–23.8%, d=0.14–0.25 | 12.2–22.7%, d=0.05–0.14 | 0.73–0.96 cal., 0.80–0.93 val. (`P:26-27, 1851-1947, 2137-2138`) |

`[LIT-internal]` The authors themselves say AquaCrop is "less able" at soil-moisture depletion than at canopy and biomass (`P:1141-1142, 1958-1962`), and the worst fits occur at the most severe depletion (T5, 80%; `P:1124-1132`). Abstract-versus-table biomass NRMSE maxima disagree (`P:24-25` vs `P:1510, 1560`); the conclusion calls d "very close to one" while Table 7 prints 0.05–0.25 (`P:1998` vs `P:1857-1947`); the 440 mm saving is equated to both 4 and 6 irrigation events (`P:1960` vs `P:1779-1811`). Scrambled conclusion ranges (`P:1781-1785, 1823`) do not match Tables 4–7 and are not used.

### 8.4 Recommended scenario
All scenarios were run on T2 (`P:1613, 1655`). The authors' **third proposal**: 23 irrigation events, 90 mm land preparation, then 50/90/50 mm by season (`P:1607-1632`); water use **1710 mm**, water productivity **1.53 kg m⁻³**, biomass **42.27 t ha⁻¹**, dry harvest 35.93 t ha⁻¹, HI 89%, saving **360 mm** against scenario 1's 2070 mm (`P:1633-1650, 1675, 1687, 1699, 1707-1727`). Scenario 5 (1630 mm, 1.50 kg m⁻³, 36.56 t ha⁻¹) is offered for drought years, saving 440 mm (`P:1679-1691, 1767-1811`). Scaling claim: over 10,000 ha, 44 million m³ saved could add 2,699 ha (`P:1794-1803`). `[LIT]`

### 8.5 Transferability
| Item | Tag | Guard |
|---|---|---|
| High R² on canopy/biomass coexisting with poor soil-water fit | **ADOPT (epistemic prior)** | Use as a warning about error structure in process-constrained residuals; soil moisture is `absent`, so it cannot be calibrated or tested here. |
| Khuzestan dry-belt / 85,000 ha motivation | **ADOPT (motivation only)** | `[LIT]` context, not derivable from the zarr; no area or management column exists in our data. |
| Canopy envelope shape (CC₀, CGC, CCmax, 240 d to CCmax) | **ADAPT (qualitative prior)** | Treat as a monotone shape hypothesis for masked HLS green trajectories, not a fitted model; no measured canopy cover in the zarr. |
| 40–80% depletion ladder and WP*/HI partitioning | **ADAPT (hypothesis space)** | Depletion, ET₀ and irrigation depth cannot be computed from the zarr; these values are non-identifiable from reflectance alone. |
| Reproducing AquaCrop calibration or its NRMSE/R² claims | **BLOCK** | Requires station weather, soil profile, irrigation depths and measured soil moisture/biomass, all `absent`. |
| Using its irrigation, soil-moisture, biomass or yield values as labels | **BLOCK** | Our task is label-free; the zarr has none of these targets and no stress-diagnosis claim is permitted. |
| GDD from base temperature 10 °C | **BLOCK** | No air-temperature series in the zarr and `lwir11` is TOA brightness temperature, not LST. |
| Water-saving / area-expansion economics | **BLOCK** | No irrigation records exist in the zarr; the arithmetic is internally inconsistent anyway. |
| Matching-season ground truth | `absent` | The experiment is 2015–2016; our zarr is 2020–2025. No contemporaneous observation exists. |

### 8.6 Verdict
Use this paper narrowly for **agronomic prior knowledge** — a real cultivar, a real commercial site, two planting windows, a 40–80% depletion ladder and a quantitative demonstration that a water-limited crop model can fit canopy and biomass far better than root-zone moisture. It is not a data source (every input is `absent`) and not a validation source (its treatments are irrigation regimes, not observed stress events; its season does not overlap ours). Its internal inconsistencies disqualify it as a numeric benchmark. Cite for process priors and scale intuition only; keep our evaluation at L1→L2 on leave-field-out / leave-time-out / spatial-coherence checks with explicitly synthetic perturbations.

---

## 9. Decision ledger after this batch

| # | Decision | Before this batch | After this batch |
|---|---|---|---|
| D1 | Data contract | Single HLS zarr | **Unchanged.** Seven new papers add no data source; none of their inputs is admitted. |
| D2 | Target | Label-free phase-aware anomaly (deviation from stage-matched reference) | **Unchanged.** No paper supplies labels or a validated detector for our fields. |
| D3 | Architecture | Statistical baseline → small temporal model with process-derived residuals | **Reinforced.** Zérah supports self-supervised reconstruction; Tanveer and Miranda support a bounded residual head; Tanveer supports gap persistence. All `[design-only]`, none imports the paper's physics. |
| D4 | Physics | Process-constrained residuals/penalties, explicitly not PDE PINN | **Sharpened.** Shi's review confirms that "hybrid" spans incompatible designs and does not pick a winner; with no weather/forcing, only VI-trajectory regularisers are constructible. Never call them conservation laws or physical consistency. |
| D5 | Evaluation | Random/leave-field-out/leave-time-out, synthetic perturbations, spatial coherence | **Reinforced.** Heidari's pooled-vs-held-out gap, Tanveer's NSE failure, Zérah's test-set model selection, Shi's noisy few-shot/leave-site template and Miranda's honest LOYO collapse all argue for pre-registered holdouts and full metric suites. |
| D6 | Claim rung | L1 → L2 ceiling | **Unchanged.** No paper in this batch lifts it; L4/L5 remain impossible without independent evidence. |
| D7 | Existing artifacts | — | **Action required separately:** `PINN_RESEARCH_MATRIX.md` and `supervisor_consultation.html` still contain weather/`AGDD`/S1/METRIC statements that conflict with the 2026-12-06 contract. Not edited here. |

**Closing statement.** Nothing in this batch changes the answer to "can we detect water or salinity stress in these 32 fields?" — the answer is still no, because no stress ground truth exists. What changed is the quality of our warnings: we now have seven concrete examples of how plausible physics-shaped losses and high headline R² values can coexist with absent validation, non-significant correlations, negative NSE, test-set model selection and abstract/body metric mismatches. That is the main scientific value of this reading.
