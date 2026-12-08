# Comprehensive reading notes — two additional papers in `Papers/`

**Scope.** Deep read of the two PDFs supplied in `Papers/` on 2026-12-08, performed from full-text extractions (not abstracts). This is a research-notebook artifact: not a paper, not a validation report, and not evidence about our own fields.

**Date / environment.** 2026-12-08. CPU-only Fedora machine; `geo` micromamba Python used only for text normalization. Text extraction: Poppler `pdftotext` (`/usr/bin/pdftotext`); both PDFs have selectable text, no OCR needed. No model was trained or re-run for this note.

**Extraction commands (reproducibility).**
- `pdftotext -layout -enc UTF-8 "<pdf>" -` for both papers.
- Lisson 2000 (legacy Elsevier 3B2 fonts): normalized `®→fi`, `¯→fl`, `±→–`, `Ð→–`, `\x87→+`, `\x86→)`, `\x88→=`, `8C→°C`.
- Peng 2020 (LaTeX-private math glyphs): mapped U+F03D→`=`, U+F02B→`+`, U+F02D→`−`, U+F07B/F07D→braces, U+F0E5→`Σ`, U+F0A5→`∞`, and the remaining brace/dots glyphs to `{ } [ ]`.
- QA: page count equals `pdfinfo` `Pages:` (20 and 18), form-feed count matches, no U+FFFD or NUL bytes.

**Claim labels**
- `[LIT]` — reported by the cited paper, read in the PDF we hold. Not independently reproduced by us.
- `[LIT-internal]` — an inconsistency or caveat stated by (or visible in) the paper itself.
- `[LIT-critical]` — our review observation about the paper's design or reporting.
- `[design-only]` — a possible implication for our work; not implemented, not validated.

**Data contract used for transferability (`PINN/AGENTS.md`, staged contract).** Stage 0 is the sole verified source: `hls_farms_subset_2020_2025.zarr` (HLS v2 L30+S30, 30 m, 32 farms, 2020–2025; `lwir11` is TOA brightness temperature, not LST; 57 dual-sensor dates). Stage 1 weather and Stage 2 Sentinel-1 are admissible only when explicitly declared and verified; neither is present today. Absent: METRIC/ET/LST/CWSI/LAI products, farm attributes, harvest/irrigation/ECe/biomass/yield labels, and validated cycle boundaries. Our aim is label-free phenology-phase anomaly detection with process-constrained residuals; honest ceiling L1 → L2.

**Companion artifacts.** `COMPREHENSIVE_READING_NOTES.md` (first four papers), `COMPREHENSIVE_READING_NOTES_PART2.md` (next seven), `PINN_RESEARCH_MATRIX.md` (design matrix for the first four).

---

## 0. Extraction ledger

| PDF (as supplied) | Saved full text | PDF pages | TXT lines | TXT bytes | Method / QA |
|---|---|---:|---:|---:|---|
| `energies-13-02173.pdf` | `peng-2020-apsim-sugarcane-energy-potential.txt` | 20 | 1,288 | 99,624 | `-layout`; 20/20 pages; LaTeX private glyphs mapped; two-column interleaving remains in places |
| `s-n-lisson-modelling-sugarcane-production-systems-2000.pdf` | `lisson-2000-modelling-sugarcane-production-systems-II.txt` | 18 | 811 | 78,673 | `-layout`; 18/18 pages; legacy ligatures normalized |

**Reading limitation, disclosed.** The Energies extraction interleaves the two columns of several pages, so prose repeats and equation fragments appear out of order (e.g. `E:174-256`). Every number quoted below was cross-checked against the repeated table block or the abstract; line citations refer to the saved text file. No figure content was used (figures are not text-extractable); statements that depend on a figure are marked `absent` or attributed to the caption only.

---

## 1. At a glance

| Paper | Type | System / scale | What "physical" means here | Target | Stated headline | Rung for us |
|---|---|---|---|---|---|---|
| Lisson, Robertson, Keating & Muchow 2000, *Field Crops Research* 68, 31–48 | Process-model application + simulation methodology | APSIM-Sugarcane; Ingham (rainfed, trash retained) vs Ayr (irrigated, burnt), northern Australia; ~100-year climate | Mechanistic daily crop–soil–N model from Paper I (Keating 1999) | Long-term system performance, climate risk, run-length and equilibration methodology | Settling-in 5–10 years; 40 years of climate may still not capture variability; one consecutive-cycle run is enough to represent crop-class × climate variability (`L:19-40`) | none — needs weather, soil, management; methodology only |
| Peng, Fu, Jiang & Du 2020, *Energies* 13, 2173 | Process-model application + GIS upscaling | APSIM 7.10 sugarcane on marginal land, Guangxi, China; 3,000-sample EFAST screening | Calibrated mechanistic crop model + soil-water/N modules | Cane yield and ethanol potential | Validation R² 0.76–0.91, D 0.91–0.97; marginal-land potential 42,522.05 × 10⁴ t cane and 3,847.37 × 10⁴ t ethanol (`E:17-34`) | none — same absent inputs; parameter ranking only |

**One-line synthesis.** Both papers are applications of the same APSIM-Sugarcane process model: Lisson asks *how long and how* to run it, Peng asks *which parameters matter and how to scale it spatially*. Neither contains an anomaly detector, a stress label, or a validation against independent stress evidence. What transfers is methodology: equilibration/burn-in, reset-versus-sequential evaluation modes, climate-record-length limits, and a parameter-screening ranking that can inform bounded priors `[design-only]`. Claim ceiling unchanged: **L1 → L2**.

---

## 2. Lisson, Robertson, Keating & Muchow (2000) — APSIM-Sugarcane II

**Artifact.** `s-n-lisson-modelling-sugarcane-production-systems-2000.pdf`, 18 pp. Full text: `lisson-2000-modelling-sugarcane-production-systems-II.txt` (811 lines). *Field Crops Research* 68 (2000) 31–48 (`L:1`); PII `S0378-4290(00)00108-8` (`L:56`); received 14 Feb, revised/accepted 10 Jul 2000 (`L:15`). No DOI printed in the text we hold (`absent`).

### 2.1 Question and stance
This is the second paper of a series: Paper I described and validated APSIM-Sugarcane (`L:70-73`), and this paper demonstrates its use for system-performance analysis and develops guidelines for long-term simulations (`L:19-40, 84-87, 147-155`). The three methodological questions are explicitly: (1) how long a climate record is needed to capture true season-to-season variability, (2) whether every crop class must be simulated in every year, and (3) how long the model needs to settle before its state is usable (`L:84-87, 131-146`). The stance is process-model-as-investigative-tool, not learning and not detection.

### 2.2 Setup `[LIT]`
- Two contrasting systems: Ingham (18.65°S, 146.17°E) low-input, rainfed, humid tropics, trash retained; Ayr (19.57°S, 147.40°E) high-input, fully irrigated, semi-arid tropics, residues burnt (`L:139-148, 163-176`).
- Cultivar Q117, plant crop plus four ratoons (`L:149-150`).
- Hypothetical silt-loam soil, 150 cm, six layers, PESW 114 mm; parameters from references and expert knowledge of "average" values (`L:170-176`).
- Climate 1957–1998 for the main runs (`L:215-218`); extended records 1894–1994 (Ingham) and 1889–1994 (Ayr) for the run-length analysis (`L:576-582`).
- To mimic a whole farm, five runs at Ingham and six at Ayr with planting date offset by one year, so each crop class appears in every year (`L:237-241`); soil water, N and residue state either reset at each crop (`reset`) or carried over (`non-reset`) (`L:220-224, 249-253`).

### 2.3 Numbers reported `[LIT]`
| Quantity | Value | Source |
|---|---|---|
| 40-year average cane fresh weight, per crop class | Ayr 187–225 t ha⁻¹; Ingham 84–105 t ha⁻¹ | `L:339-358` |
| Nitrate leached per season | Ingham 30–47 kg ha⁻¹; Ayr 0–3 kg ha⁻¹ | `L:350` |
| Nitrogen removed at harvest | Ayr 230–293 kg ha⁻¹; Ingham 124–146 kg ha⁻¹ | `L:353` |
| Crop transpiration | Ayr 1,402–1,624 mm; Ingham 643–750 mm | `L:358` |
| Runoff / drainage | Ingham 332–386 / 634–758 mm; Ayr 125–168 / 307–420 mm | `L:356-357` |
| Seasonal rainfall, Ingham (1957–1997) | 1,058–3,824 mm, median 1,971 mm | `L:371-374` |
| Simulated cane yield distribution (reset runs) | Ingham 62–135 t ha⁻¹, median 96; Ayr 176–224 t ha⁻¹, median 201 | `L:377-379, 418-423` |

Long-term soil N declines at Ayr (burnt residue, high removal) and rises at Ingham (trash retained) (`L:364-390`); the fitted 40-year yield trends were not significant (`L:386-390`).

### 2.4 Methodological findings (the actual contribution) `[LIT]`
1. **Reset vs non-reset matters.** Seasonal nitrate-leaching distributions differ significantly (Kolmogorov–Smirnov statistic 0.275, p < 0.1) between the two modes (`L:448-451`, `L:454-475`). Resetting isolates climate effects; carrying state exposes management legacies.
2. **One consecutive-cycle run is enough.** Kolmogorov–Smirnov comparisons between the five offset runs found no significant differences for runoff or cane yield (`L:492-500`, Table 4 `L:519-530`); averaging offset runs to approximate a whole farm is therefore unnecessary in their setting.
3. **Settling-in period 5–10 years.** For variables that converge, soil state and crop responses approach equilibrium after 5–10 years; some variables never settle (soil nitrate fluctuates with climate and management), and cane yield/N uptake are sensitive to initial soil settings only for about 5 years (`L:544-557, 729-757, 770-778`).
4. **40 years may not be enough.** Pairwise comparisons of 10–40-year samples found significant differences up to 40 years for cane yield at Ayr, up to 20–25 years for other variables, and test statistics changed when the sample start date was offset (`L:602-615`, Table 5 `L:618-650`, `L:729-737`).

### 2.5 Critical reading `[LIT-critical]`
- **All long-term responses are simulated.** The soil-N trends and 40-year yield distributions have no long-term observations behind them; validation of the underlying model is delegated to Paper I and Probert et al. (`L:250-252`), and Paper I itself restricts validity to its calibration population.
- **The between-site comparison is confounded.** Ingham vs Ayr differ simultaneously in climate, irrigation, residue burning, N rate (200 vs 250 kg ha⁻¹) and crop durations (`L:141-148, 190-195`). The paper mostly describes the outcomes, but any causal reading ("trash retention raises soil N") is not isolated.
- **The statistical tests are about sampling variability, not model truth.** A significant Kolmogorov–Smirnov difference means "these two simulated distributions differ", not "the model is wrong" or "40 years is invalid"; conversely a non-significant difference is not proof that one run represents the whole farm.
- **Internal inconsistency.** Figures 6–7 captions say the averages are over five offset runs (`L:364-365, 396-397`), while the text says five runs at Ingham and six at Ayr (`L:239-241`). Ayr offset comparisons and yield trends are reported as "results not shown" (`L:386-390, 487-489`).
- **Record length.** The climate record ends in 1994/1998; nothing here speaks to the 2020–2025 window or to Khuzestan.

### 2.6 Transferability
| Item | Tag | Guard |
|---|---|---|
| Settling-in / burn-in period before reading state | **ADOPT (method)** | Any stateful model or baseline we fit must discard a warm-in window; with 6 years we must report that no equilibrium can be established. |
| Reset vs non-reset as two evaluation modes | **ADOPT (method)** | Declare whether a leave-year-out evaluation resets state (isolates climate) or runs sequentially (includes management legacy); do both if cheap. |
| One long run vs averaged offset runs (correlated pseudo-replicates) | **ADOPT (method)** | Our 32 fields share weather; leave-field-out samples are not independent climate replicates. Do not treat fields as independent draws. |
| Climate-record length sensitivity | **ADOPT (method)** | Their point that 40 years may not capture variability implies our 6-year baseline cannot be called climatologically normal; test baseline-length sensitivity and keep leave-year-out. |
| Management confounding of system comparison | **ADOPT (caution)** | Field-to-field differences in irrigation, residue, ratoon class or age can masquerade as anomaly/stress; never attribute a between-field contrast to stress without within-field temporal evidence. |
| APSIM structure and coefficients as process truth | **BLOCK** | Needs weather, soil, N, management; all `absent`. Coefficients are calibration-population-specific (`L:250-252`). |
| 40-year yield/soil-N numbers as reference values | **BLOCK** | Different climate, soil and management; no labels; not comparable to our 6-year HLS window. |

### 2.7 Verdict
Useful as a **methodology paper**, not as data or validation: it tells us to treat warm-up, evaluation mode (reset vs sequential), record length and shared climate as explicit design choices, and it warns that slow soil/system state can make early simulation years abnormal. It says nothing about detecting stress in our fields and raises no claim rung.

---

## 3. Peng, Fu, Jiang & Du (2020) — APSIM sugarcane energy potential in Guangxi

**Artifact.** `energies-13-02173.pdf`, 20 pp. Full text: `peng-2020-apsim-sugarcane-energy-potential.txt` (1,288 lines). *Energies* 2020, 13, 2173; DOI `10.3390/en13092173` (`E:54`); received 18 Mar, accepted 27 Apr, published 1 May 2020 (`E:14`). CC BY (`E:1286-1288`).

### 3.1 Question and stance
Estimate how much sugarcane could be grown as an energy crop on marginal land in Guangxi, using APSIM-Sugarcane calibrated on field observations and extrapolated across space with GIS (`E:17-34, 100-103, 534-545`). This is a production-potential and bioenergy-policy study, not an agronomy-detection study.

### 3.2 Data and setup `[LIT]`
- Guangxi: ~59,724 km² cultivated land, 8,864 km² sugarcane, 85,938 km² unused land (`E:207-210`); marginal-land suitability from multi-factor GIS screening (`E:268-293`, criteria Table 1 `E:298-315`).
- Weather 2009–2017, station data interpolated with ANUSPLIN (`E:436-443`). Soil hydraulic parameters from a national pedotransfer dataset and N parameters from field observations (`E:464-473`, Table 6 `E:515-526`).
- APSIM 7.10 (`E:502-504`); Australian variety Q138 defaults (`E:529-532`).
- Field observations 2015–2017 on four plots, variety Guitang 32, rainfed (`E:368-384`); validation against published data from Zu et al. (`E:386-389`, Table 3 `E:406-431`).
- Sensitivity: EFAST with eight cultivar parameters, ±50% around defaults, uniform, N = 3,000 samples → 24,000 APSIM runs, SIMLAB (`E:711-722, 726-734, 752-764`); outputs cane dry weight, cane fresh weight, sucrose dry weight and LAI (`E:739-749`).
- Spatial upscaling: marginal-land polygons → raster → grid points; each point gets weather/soil attributes and is run individually, then re-rasterized (`E:534-561`).

### 3.3 Numbers `[LIT]`
| Quantity | Value | Source |
|---|---|---|
| Most sensitive parameters (cane fresh/dry weight, LAI) | `green_leaf_no`, `cane_fraction`, `tt_emerg_to_begcane` (first-order 30–61%, total 13–69%) | `E:772-791, 862-868` |
| Most sensitive for sucrose dry weight | `min_sstem_sucrose` first, then `green_leaf_no`, `cane_fraction`, `tt_emerg_to_begcane` | `E:785-789, 862-868` |
| Calibrated variety parameters | `cane_fraction` 0.9; `green_leaf_no` 90; `tt_emerg_to_begcane` 1,700/1,900; `tt_begcane_to_flowering` 5,000/6,000 °C·d | Table 10 `E:886-899` |
| Validation | R² 0.91 (fresh weight), 0.76 (emergence date), 0.89 (jointing date); RMSE 9.32, 15.54, 13.81; D 0.97, 0.91, 0.97 | `E:902-912` |
| Simulated marginal-land fresh weight | 24.7–137.3 t ha⁻¹; mean ≈80 vs ≈82 t ha⁻¹ on cropland | `E:914-920, 1071-1079` |
| Marginal land | 53,124 km², 22.36% of the region | `E:1045-1047` |
| Cane / ethanol totals | 42,522.05 × 10⁴ t cane → 3,543.50 × 10⁴ t ethanol; plus 303.87 × 10⁴ t from 50% of cropland cane → 3,847.37 × 10⁴ t | Table 11 `E:1096-1122`; `E:1045-1051` |
| After vehicle demand | 3,808.14 × 10⁴ t remaining (vehicle demand 392.29 × 10³ t) | `E:1048-1051` |

### 3.3a Internal inconsistencies `[LIT-internal]`
- **Variety mismatch.** The observed field crop is Guitang 32 (`E:368-371`), but the model variety is Australian Q138 and its defaults (`E:529-532`); the calibrated parameter set is labelled Q138 while fitted against Guitang 32 and other Chinese site-years.
- **Calibration period conflict.** The text says the field test ran 2015–2017 (`E:374-375`), yet the calibration block of Table 3 contains 2009–2013 site-years (`E:412-424`).
- **Overlapping split.** Nanning 2015 plant cane appears in both the calibration and validation blocks with different yields (119.65 vs 110.76 t ha⁻¹; `E:412, E:430`); site-level overlap is pervasive across Guigang, Yizhou and Nanning, and the printed split is not independent at site-year level.
- **Parameter outside its sampled range.** `green_leaf_no` is calibrated to 90 (`E:896`), while the Q138 default is 13.0 (`E:550`) and the EFAST sampling range is 5–20 (`E:734`). The parameter identified as most sensitive is thus calibrated far outside the range over which sensitivity was measured.
- **Missing units and narrow validation.** RMSE values 9.32/15.54/13.81 have no units (`E:907-908`); only fresh weight and two phenology dates are validated, while LAI, sucrose, soil water and N (`E:739-749`) are not (`E:902-912`). Validation n is six rows (`E:426-431`).

### 3.4 Critical reading `[LIT-critical]`
- **Point model, surface claim.** The calibration rests on a handful of plots, yet the model is run on tens of thousands of grid points with interpolated weather and pedotransfer soil parameters; uncertainty is not propagated to the final ethanol map. The authors acknowledge that the best spatial resolution is unknown (`E:1143-1151`).
- **Management assumption is unstated.** The marginal-land runs' irrigation, fertiliser and planting assumptions are not reported (`E:534-561`); the field experiment was rainfed (`E:381`). Marginal-land average yield (~80 t ha⁻¹) is thus not traceable to a stated management regime.
- **The ethanol chain is policy arithmetic.** The 12:1 cane-to-ethanol ratio and the 50% cropland allocation are external assumptions (`E:1023-1026`), and the gasoline replacement is treated as a mass-based 10% without an energy-content conversion (`E:1048-1051`). The numbers are scenario arithmetic, not measurements.
- **Sensitivity ranking is range-dependent.** EFAST indices depend on the chosen ±50% ranges; since the calibrated value of the top parameter lies outside the sampled range, the ranking should be read as "these parameters matter most under the default-range design", not as a validated parameter importance.

### 3.5 Transferability
| Item | Tag | Guard |
|---|---|---|
| Parameter-screening (EFAST) of process-model parameters as a way to order bounded priors | **ADAPT (design-only)** | Use only to decide which process terms deserve tighter bounds in a VI-trajectory regulariser; the ranking is not identifiable from reflectance and cannot be estimated on our data. |
| Dominance of leaf number, harvest fraction and thermal time for biomass/LAI-like outputs | **ADOPT (qualitative prior)** | Consistent with Keating's LAI/senescence/partitioning structure; use as prior shape, not fitted values. |
| Calibration/validation discipline with explicit metrics, and the need to check calibrated values against sampled bounds | **ADOPT (method)** | Always verify that calibrated parameters lie inside their declared prior range, and report held-out metrics with units and n. |
| APSIM 7.10 engine, Q138 parameters, soil-water/N modules | **BLOCK** | Needs daily weather, soil profile, cultivar and management inputs; all `absent` under Stage 0. |
| Weather interpolation (ANUSPLIN), soil pedotransfer dataset | **BLOCK** | Stage 1 weather is not declared; no such datasets exist in the contract. |
| Marginal-land GIS upscaling and ethanol-potential numbers | **BLOCK** | Different land, climate and policy assumptions; no labels; not comparable to our fields. |
| Phenology/date validation as evidence for a growth model | **ADAPT (caution)** | With n = 6 rows and no units on RMSE, it is a weak example; our evaluation must be stricter (leave-field/year, seeds, hashes). |

### 3.6 Verdict
This is an APSIM application and bioenergy-policy assessment, not a method for our problem. Every driver it needs (weather, soil, cultivar, management, yield observations) is `absent` here, its validation is thin and internally inconsistent, and its headline ethanol numbers are assumption arithmetic. Its only residue for us is the parameter-screening idea and the qualitative ranking of process parameters `[design-only]`; it raises no claim rung.

---

## 4. Cross-paper synthesis

### 4.1 What the two add to the Keating lineage
Keating 1999 supplied the sugarcane process structure; Lisson 2000 supplies the **long-term simulation methodology** for that structure (warm-up, reset vs sequential, record length, crop-class representation); Peng 2020 supplies a **parameter-screening and spatial-upscaling application**. Together they make explicit what the process model requires to be instantiated: daily weather (temperature, radiation, rainfall), a soil water/N profile, cultivar parameters and management. None of these exist in our Stage-0 contract, so no process residual can be constructed from them today.

### 4.2 Common reporting cautions
- Headline model skill is reported on small, overlapping or pooled samples (Peng's six validation rows; Lisson's validations delegated to Paper I).
- Parameters calibrated outside the range used for sensitivity analysis (Peng `green_leaf_no`).
- Simulation outputs discussed as if they were system properties (Lisson's soil-N trends; Peng's marginal-land yields) with no independent observations at that scale.
- Long time series matter: 40 years may not capture climate variability (Lisson), so our 6-year HLS record must never be treated as a climatological baseline.

### 4.3 What we take and what we refuse
**ADOPT (method only):** burn-in/settling-in disclosure; explicit reset-vs-sequential evaluation modes; baseline-length sensitivity; the rule that correlated offset runs are not independent replicates; held-out reporting with units and n; checking calibrated parameters against their declared bounds.
**ADAPT (design-only):** the EFAST ranking as an ordering of which process terms to bound tightly in a trajectory regulariser; APSIM's thermal-time/canopy/partitioning structure as a qualitative prior.
**BLOCK:** the APSIM engines, all weather/soil/management inputs, all yield and ethanol numbers, and any use of these papers as evidence for stress detection in our fields.
**absent:** any independent stress observation, any field-scale ground truth, any overlap with Khuzestan or 2020–2025.

---

## 5. Decision ledger after this batch

| # | Decision | Before this batch | After this batch |
|---|---|---|---|
| D1 | Data contract | Stage 0 HLS zarr only; Stage 1/2 only if declared | **Unchanged.** Neither paper adds a data source; their inputs are not admitted. |
| D2 | Target | Label-free phase-aware anomaly | **Unchanged.** Neither paper supplies labels or a detector. |
| D3 | Architecture | Statistical baseline → small temporal model with process-derived residuals | **Unchanged.** Parameter screening only hints at which bounded terms to prefer `[design-only]`. |
| D4 | Physics | Process-constrained residuals/penalties, explicitly not PDE PINN | **Reinforced.** APSIM structure cannot be instantiated without weather/soil/management; it remains a qualitative prior. |
| D5 | Evaluation | Random / leave-field-out / leave-time-out, synthetic perturbations, spatial coherence | **Sharpened.** Add explicit warm-up, reset-vs-sequential mode, and baseline-length sensitivity; never treat fields as independent climate replicates. |
| D6 | Claim rung | L1 → L2 ceiling | **Unchanged.** L4/L5 remain impossible without independent evidence. |
| D7 | Existing artifacts | `PINN_RESEARCH_MATRIX.md` covers only the first four papers | `Research/24_APSIM_Deep_Dive.md` was not revised here; these notes are the record for the two new texts. |

**Closing statement.** These two papers improve our methodological discipline, not our evidence: they show how a calibrated process model can produce plausible long-term numbers and high R² while its validation is inherited, small, or internally inconsistent. The correct use here is as design cautions and prior-shape hints, never as validation of anything about the 32 fields.

---

## 6. Provenance

| Deliverable | Path | Notes |
|---|---|---|
| Full text, Lisson et al. 2000 | `Papers/text/lisson-2000-modelling-sugarcane-production-systems-II.txt` | `pdftotext -layout`; legacy ligatures normalized; 811 lines |
| Full text, Peng et al. 2020 | `Papers/text/peng-2020-apsim-sugarcane-energy-potential.txt` | `pdftotext -layout`; private math glyphs mapped; 1,288 lines |
| These notes | `Papers/COMPREHENSIVE_READING_NOTES_PART3.md` | deep read, `[LIT]`-labelled, line-cited |
| Source PDFs | `Papers/energies-13-02173.pdf`, `Papers/s-n-lisson-modelling-sugarcane-production-systems-2000.pdf` | PDFs are gitignored (`*.pdf`); only text and notes are committed |

**Reproducibility of extraction.** From `Papers/`: `pdftotext -layout -enc UTF-8 "<pdf>" -`, then a one-off normalizer kept outside the repo (`/tmp/opencode/pinn_papers_txt/`). No model, seed or data product is involved; the only "results" are text and claims traceable to the files above.

**Do not treat this note as evidence for a model claim.** Every number belongs to the cited paper's simulation, not to our fields.
