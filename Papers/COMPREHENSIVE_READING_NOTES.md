# Comprehensive reading notes — four papers in `Papers/`

**Scope.** Deep read of the four PDFs in this directory, performed from full-text extractions (not abstracts). This document is a research notebook artifact, not a paper and not a validation report.

**Date / environment.** 2026-12-06. Text extraction: Poppler `pdftotext -layout -enc UTF-8`, run with the `geo` Python for normalization only. All four PDFs have selectable text (no OCR was needed). Machine is CPU-only; no models were trained or re-run for this note.

**Claim labels used here**
- `[LIT]` — a claim as *reported by the cited paper*, quoted from the PDF we have. It is not independently reproduced by us.
- `[LIT-internal]` — an inconsistency or caveat stated by the authors themselves.
- `[design-only]` — a possible implication for our work; not implemented, not validated.
- `[unvalidated]` — describes our own `cycles/` products, which this repo's AGENTS.md forbids treating as ground truth.

**Every number below cites the saved full-text file and line range.** Full text is in `Papers/text/`:
- `b-a-keating-1999-modelling-sugarcane-production-systems-I.txt` (8,732 words)
- `vinayaka-2025-harnessing-AI-remote-sensing-precision-sugarcane.txt` (15,860 words)
- `zhao-2025-phenologically-aligned-VI-anomalies.txt` (11,669 words)
- `cao-2026-physics-guided-deep-learning-crop-yield.txt` (12,000 words)

**Reading limitation, disclosed.** The supplied PDFs are the main articles only. Cao et al. reference Supplementary Text 1 and Tables S1–S5 in the main text (`cao.txt:129-130, 263, 284, 326, 605`) and a supplementary-data note (`cao.txt:712-713`); Zhao et al. reference an Appendix A figure (`zhao.txt:240-243, 715-717`). Those supplements are **absent** from this directory. Any statement that depends on them is marked `absent`, not inferred.

---

## 0. At a glance

| Paper | Type | System / crop | Scale | What is "physical" | Target | Stated headline result |
|---|---|---|---|---|---|---|
| Keating et al. 1999, *Field Crops Research* 61, 253–271 | Process model development + evaluation | Sugarcane, APSIM plug-in module | Daily time step; 35 treatment-datasets, 4 countries | Radiation-use efficiency, thermal time, CERES-style water/N stress factors | LAI, biomass, sucrose, N, fresh cane yield | r² 0.79 LAI, 0.93 biomass, 0.83 sucrose, 0.86 N (abstract, `keating.txt:21-23`) |
| Vinayaka et al. 2025, *Front. Agron.* 7:1681294 | Narrative review (1981–2025) | Sugarcane | Leaf → field → region; 72 sources of 88 refs | Energy balance (SEBAL/METRIC/TSEB), CWSI, crop coefficients | Water stress, salinity, leaf N | Qualitative synthesis; index catalogues in Tables 1–3 |
| Zhao et al. 2025, *IJAEOG* 139, 104526 | Method + case study | Corn/soybean, central Iowa | 30 m HLS, 6 years, 14 counties | GDD/AGDD thermal time; WISE within-season green-up | Crop *condition* anomaly, yield anomaly | DAE/AGDD alignment improves EVI2–CCI and EVI2–yield correlations (`zhao.txt:31-39, 677-699`) |
| Cao et al. 2026, *Eur. J. Agron.* 172, 127850 | Method + evaluation | Wheat, China | County-year, weekly, 20 years, 5 provinces | Optimality-based GPP layers + carbon-mass-balance LAI loss + prior loss | County yield regression | Overall r=0.90, RMSE=0.51 t/ha, NRMSE=8.9%; LOO-province NRMSE 19%; LOO-year 10% (`cao.txt:355-359, 364-368, 390-393`) |

**One-line synthesis.** The four papers form a clean ladder for our problem: Keating supplies *sugarcane process structure*, Vinayaka supplies *the sugarcane stress-sensing literature and its pitfalls*, Zhao supplies *phase-aware anomaly construction without labels*, and Cao supplies *an architecture for embedding process physics in a network and testing extrapolation*. None supplies ground-truth water/salinity stress labels for our fields — so none lifts our claim above L2.

---

## 1. Keating, Robertson, Muchow & Huth (1999) — APSIM-Sugarcane

**Artifact.** `b-a-keating-modelling-sugarcane-production-systems-I.pdf`, 19 pp.; journal line `Field Crops Research 61 (1999) 253–271` (`keating.txt:1`); PII `S0378-4290(98)00167-1` (`keating.txt:42`). DOI is not printed in the article text we have — do not invent it. (It is derivable from the PII by Elsevier's convention, but we flag that as a derivation, not an observed string.)

### 1.1 Question and stance
The authors want a sugarcane crop module that can be plugged into a broader farming-systems simulator (APSIM) and driven by soil, management, weather and genotype (`keating.txt:26-39, 46-66`). They are unusually explicit about verification: a model represents "a series of interrelated hypotheses" that can be falsified but "can never really be formally verified" (`keating.txt:46-52`). They also state that because uncertain functions were calibrated, performance is "not fully independent of the observed data" and the model should be expected valid only for the same population of data used in development (`keating.txt:77-93`). This is a strong, honest prior for our own process-constrained work.

### 1.2 Process structure (`[LIT]`)
- **Thermal time.** Base 9 °C, optimum 32 °C, maximum 45 °C; temperature reconstructed every 3 h from daily Tmax/Tmin by a fitted function (`keating.txt:115-131`). Reported base temperatures in literature span 8–15 °C (`keating.txt:123-129`).
- **Phenology.** Five stages: planting, sprouting, emergence, start of stalk growth, flowering; flowering is *deactivated* because its physiological basis is too poorly understood (`keating.txt:136-145, 98-105`).
- **Canopy.** Green LAI = leaf area per stalk × stalk number; leaf appearance slows from 80 °C·d at emergence to 150 °C·d by leaf 40; tillers are not simulated explicitly but absorbed into a calibrated tillering factor; senescence is the max of ageing (≤13 green leaves/stalk), light competition (above fIPAR 0.85), water stress, and frost (10% LAI/day at 0 °C rising to 100% at −5 °C) (`keating.txt:108-164`).
- **Roots.** Root mass fraction declines 0.30 → 0.20 from emergence to flowering; specific root length 18,000 mm g⁻¹; root front advances 15 mm day⁻¹; 0.2% daily turnover; 17% root death at harvest (`keating.txt:166-180`).
- **Assimilation.** Beer–Lambert interception with k=0.38; RUE 1.80 g MJ⁻¹ (plant) and 1.65 g MJ⁻¹ (ratoon); RUE reduced below 15 °C / above 35 °C mean daily temperature and zero at 5 °C / 50 °C (`keating.txt:183-197, 161-164`).
- **Partitioning.** Five live pools (root, leaf, cabbage, structural stalk, sucrose) (`keating.txt:148-157, 182-207`). Before stalk growth 0.63 of above-ground biomass goes to leaf; after it, 0.70 to stalk (`keating.txt:182-197`). Stalk water content is simulated explicitly (10 → 4.5 g water g⁻¹ dry matter), and sucrose deposition displaces stalk water at 1 g g⁻¹ (`keating.txt:213-226`). This is how fresh cane weight and commercial sucrose concentration are produced.
- **Water deficit.** Two soil-water-deficit factors, `SWDEF-PHOTO` (acts on RUE) and `SWDEF-EXPANSION` (acts on leaf expansion), both driven by potential root water supply / transpiration demand; transpiration demand = crop growth rate / transpiration-use efficiency, with TUE = 8 g kg⁻¹ at VPD 1 kPa declining linearly with VPD (`keating.txt:201-238`). Water stress also lowers the minimum stalk biomass needed to start sucrose accumulation and shifts partitioning toward sucrose (`keating.txt:261-267`).
- **Water excess.** A waterlogging factor reduces RUE, but its parameterisation is explicitly "preliminary" and none of the calibration datasets included waterlogging (`keating.txt:269-279`).
- **Nitrogen.** Demand = max tissue N concentration × biomass increment + accumulated deficit; luxury uptake represented via critical/maximum/minimum concentrations; critical green-leaf N ranges 1.2→0.5% for photosynthesis, 1.3→0.5% for expansion, 1.5→0.5% for stalk growth; uptake by mass flow plus a "diffusion" routine admitted to be a surrogate for uncertainty (`keating.txt:281-299, 269-274`).
- **Variety.** Only two varietal levers: individual leaf area profile and stalk sucrose partitioning (`keating.txt:230-241, 566-570`).

### 1.3 Evaluation design and numbers (`[LIT]`)
35 treatment/crop datasets from Australia, Hawaii, South Africa and Swaziland; 19 irrigated, 14 with varied water, 10 with both water and N limiting; plant and ratoon crops; five varieties; wide latitude range (`keating.txt:324-330, 354-389`). Calibration targets were time-courses of LAI, green/stalk biomass, stalk sucrose and N pools (`keating.txt:324-350`).

| Quantity | Reported fit | Source |
|---|---|---|
| LAI | abstract r²=0.79; body says "explained 72% of observed variation" | `keating.txt:21-23`; `keating.txt:338-339` |
| Green biomass | r²=0.93 | `keating.txt:436-437` |
| Stalk sucrose | r²=0.83 | `keating.txt:455-457` |
| N in green biomass | r²=0.86 | `keating.txt:498-499` |
| RMSD LAI | 0.08 over observed 0–8 | `keating.txt:520-525` |
| RMSD green biomass | 35 g m⁻² over 0–8500 | `keating.txt:524-525` |
| RMSD fresh cane yield | 1.9 t ha⁻¹ over 0–250 | `keating.txt:525-527` |
| RMSD stalk sucrose | 38 g m⁻² over 0–4500 | `keating.txt:525-528` |
| RMSD green-biomass N | 0.2 g N m⁻² over 0–37 | `keating.txt:528-529` |

`[LIT-internal]` The LAI number is inconsistent between abstract (0.79) and results text (72%); we report both and do not reconcile them.

### 1.4 Where the model failed (important for us)
- LAI after peak (LAI>5) is captured worse than early canopy; impact on biomass is damped by the asymptotic fIPAR relation (`keating.txt:326-339`).
- Early ratoon biomass over-predicted at Ayr despite reasonable LAI; possible cause is a different fIPAR–LAI relation or unknown RUE constraint (`keating.txt:428-435`).
- At Harwood, spring regrowth after a cool winter was over-predicted; authors infer a lag in recovery of photosynthetic capacity after extended low temperature (`keating.txt:410-423`).
- In the rainfed treatment, sucrose was strongly under-predicted: observed 0.54 g gDW⁻¹ near the upper recorded limit for water-stressed sugarcane; the model's stress-driven sucrose enhancement was insufficient (`keating.txt:443-457`).
- Wider scatter at large values late in season; attributed to unmodelled stalk death in severely stressed, lodged or flowered crops (`keating.txt:530-534`).
- Waterlogging and flowering are explicitly unvalidated/deactivated (`keating.txt:98-105, 269-279`).

### 1.5 Critical reading
This is a *hypothesis machine*, not a learned detector. Every stress response is a monotone suppression function driven by supply/demand ratio, temperature thresholds or N concentration. That is exactly the kind of structure that can regularize a network without PDE solving — but it also means the mapping "low VI ⇒ water stress" is **not** licensed by this paper: water deficit here changes RUE, expansion, senescence and partitioning jointly, and sucrose can *increase* under stress (`keating.txt:261-267, 443-457`). A committee would also ask about calibration on the same 35 datasets (`keating.txt:82-93`); there is no independent test set in the modern sense.

### 1.6 Use for our work (`[design-only]`)
Borrow the *variable set and causal ordering*, not the parameters as ground truth: thermal time, canopy expansion/senescence, RUE-like assimilation, water-supply/demand stress factors, sucrose partitioning. Treat each as a differentiable residual candidate for a process-constrained model. Do **not** use it to label stress in HLS time series; do **not** import its calibrated coefficients as universal constants — the authors themselves restrict validity to their calibration population. See matrix rows P1-1…P1-4.

---

## 2. Vinayaka et al. (2025) — AI + remote sensing for precision sugarcane

**Artifact.** `Harnessing AI and Remote sensing for precision sugarcane farming...pdf`, 21 pp.; `Front. Agron. 7:1681294`, DOI 10.3389/fagro.2025.1681294, published 05 Nov 2025 (`vinayaka.txt:1-3, 30-43`). Open access CC BY (`vinayaka.txt:44-59`).

### 2.1 What kind of review this is
The stated objectives are (i) assess AI/RS contribution to water-stress evaluation, (ii) examine salinity mapping with RS+AI, (iii) highlight spectral indices for N status (`vinayaka.txt:33-60, 162-168`). Literature search across Google Scholar, Scopus, ResearchGate and Web of Science, 1981–2025, 72 relevant of 88 references, 36 publications specifically demonstrating AI/RS/integrated use (`vinayaka.txt:137-144`). The paper includes bibliometric-style figures (year distribution, stress-type counts, keyword frequency; `vinayaka.txt:194-226`) and six synthesis tables: water indices (Table 1), salinity indices (Table 2), N indices (Table 3), and critical study observations (Tables 4–6).

`[critical]` No PRISMA-style protocol, no formal study-quality appraisal, no meta-analysis, and no harmonisation of units or validation designs. The same table places greenhouse thermography, eddy-covariance ET, Hyperion classification and UAV segmentation side by side. Its "accuracy" numbers are *as reported by primary studies*, often without stating the split used. We therefore treat this paper as a **catalogue and a warning**, not as evidence that any index detects stress in our fields.

### 2.2 Water stress: the index landscape (`[LIT]`)
Table 1 (`vinayaka.txt:233-391`) is the most useful artifact here. It collects:
- Soil-water-deficit/cumulative ET₀ (Inman-Bamber 2004) and crop/economic water productivity (Hellegers 2009) — `vinayaka.txt:237-246`.
- CERES-style soil water stress factors `SWDF = f(WSp/Tmax)` with process-specific thresholds p₁=0.45 assimilation, p₂=0.55 structural growth, p₃=0.5 uptake (Singels 2010) — `vinayaka.txt:247-254`. Note the direct conceptual kinship to Keating's SWDEF factors.
- Empirical CWSI from non-water-stressed (lower, VPD-dependent) and non-transpiring (upper, VPD-independent) baselines (Lebourgeois 2010); hot/cold-pixel CWSI (Veysi 2017; Triadi 2020; Patil 2021); `CWSI = 1 − E/Ep` and `1 − E_WS/E_C` (Watanabe 2022) — `vinayaka.txt:255-260, 278-281, 325, 344, 359-361`.
- Energy-balance ET: SAFER with NDVI and surface temperature (Teixeira 2016), geeSEBAL, TSEB, SETMI, METRIC — `vinayaka.txt:262-273, 346-353, 795-833`.
- Optical/microwave indices: NDVI, NDWI, NDII, GVMI, VCI, SAVI/MSAVI, TVDI, MSI, NMDI, NIRv, plus SAR dual-pol indices (RVI, DPRVIc, DPSVI, IDPDD, VDDPI, DPDD) — `vinayaka.txt:294-303, 333-342, 363-391`.
- FAO-56 yield response `(1 − Ya/Ym) = Ky(1 − ETc/ETm)` (Das 2020) — `vinayaka.txt:327-332`.

Selected reported performance (`[LIT]`, with the split caveat above): Veysi 2017 CWSI vs vegetation water content R² 0.42–0.78 (`vinayaka.txt:484-486`); Lebourgeois 2010 AET/MET vs (1−CWSIe) R²=0.75, RMSE=0.12, VPD 0.5–2.1 kPa (`vinayaka.txt:673-678`); Veysi 2020 TVDI R² 0.35–0.66, RMSE<0.2 (`vinayaka.txt:773-782`); Virnodkar 2021 DenseResUNet mIoU 61.91%, accuracy 80.53% (vs UNet 32.20%, ResUNet 58.34%, DenseUNet 53.15%) (`vinayaka.txt:802-809`); Gonçalves 2022 geeSEBAL ETa RMSE 0.46, R²=0.97 (`vinayaka.txt:811-821`); Bispo 2022 ET R²=0.94, Kcb≈0.70–0.73 (max 1.23), ETa≈1025 mm (`vinayaka.txt:823-833`); Melo 2022 Inception-ResNet-v2 23/17/14% higher accuracy at available-water capacities 25/50/100% (`vinayaka.txt:835-841`); Alavi 2024 (Khuzestan) RFR R² 0.92–0.99, RMSE 2.02–0.32 mm d⁻¹, with TIR R²=0.99/RMSE 0.32 and SAR R²=0.98/RMSE 0.65 (`vinayaka.txt:853-863`).

### 2.3 Salinity (`[LIT]`)
Table 2 (`vinayaka.txt:415-466`) catalogues SWSI-1/2/3, SWSI-L, NDWI, SAVI/MSAVI/OSAVI, red-edge indices, ARI/PRI/CRI, MSI, NDII, WI, DSWI-1. Table 5 (`vinayaka.txt:870-918`) gives results. Directly relevant to our geography: Hamzeh et al. worked in **Khuzestan** (Hakim Farabi, 774 km², 191 soil locations, salinity 1.5–9.7 dS m⁻¹, Hyperion; SVM 78.7% accuracy, κ=0.68) (`vinayaka.txt:874-886`); 21 hyperspectral VIs gave SWSI-3/SWSI-1/VOG1/SWSI-2 RMSE 1.14–1.17 dS m⁻¹ and OSAVI R²=0.69 (`vinayaka.txt:888-898, 921-926`); Landsat categorical 84.84%/κ=0.77 while Hyperion was better for continuous estimation (`vinayaka.txt:900-906, 924-927`). Later: Haq 2023 RFR R²=0.94 (`vinayaka.txt:908-912`); Kaplan 2023 RF/SVM r=0.84 (`vinayaka.txt:914-918`).

`[critical]` SWSI is explicitly a *Salinity and Water Stress Index*: it is a confounded proxy by construction. These studies also use ground soil ECe measurements we do not have. The review itself notes indirect assessment is costly and in-situ accuracy depends on ground-sample density (`vinayaka.txt:900-906`).

### 2.4 Nitrogen (`[LIT]`)
Table 3 (`vinayaka.txt:493-591`) lists red-edge/NIR families (S2REP, MTCI, IRECI, Clgreen, Clred-edge, GNDVI, PSSRa, NDRE, BNi, VOGa/b/c, RI-1db, RVI, WBI, NDNRI). Table 6 (`vinayaka.txt:954-994`): Abdel-Rahman 2010 first-derivative R743/R1316 R²=0.76 (`vinayaka.txt:966-971`); 2013 RF R²=0.67/RMSEV 0.15% vs stepwise MLR R²=0.71/RMSEV 0.19% (`vinayaka.txt:972-978`); Soltanikazemi 2022 (Ahvaz, Khuzestan, Sentinel-2) RF R²=0.59/RMSE 0.08, SVR R²=0.58/RMSE 0.09 (`vinayaka.txt:980-985`); Martins 2024 top indices R²>0.65, RMSE<3.7 g kg⁻¹ but predictive power for the same variety fell by up to 50% across sites/harvests (`vinayaka.txt:987-994, 996-1006`). The authors conclude that operational use needs stable, scalable, temporally adaptive frameworks (`vinayaka.txt:1004-1006`).

### 2.5 Limitations and future directions as stated
Sensor limits: spatial, temporal, radiometric resolution; cloud; cost (`vinayaka.txt:1028-1043`). Field variability: soil, crop age, density, microclimate, background soil reflectance (`vinayaka.txt:1045-1056`). Processing: atmospheric/radiometric correction, cloud masking, multi-sensor ARD, ground truth scarcity (`vinayaka.txt:1058-1070`). Modelling: unbalanced data, intra-species variability, calibration/validation (`vinayaka.txt:1075-1098`). Future: hyperspectral, UAV/CubeSat, data fusion, XAI, open-source farmer-friendly platforms, lightweight models/edge computing, data ownership/ethics (`vinayaka.txt:1101-1139, 1150-1189`).

### 2.6 Critical reading
The review's central rhetorical move is "index/AI map ⇒ stress". For our contract that is a category error: an index is a *magnitude proxy*; a stress *diagnosis* requires phase-aware deviation plus independent evidence (L4). The primary studies validate their indices against other measured quantities (canopy temperature/VWC, soil ECe, tower ET, leaf N), not against phase-aware stress diagnoses in our sense; the review offers no phase-aware validation of its headline cases. Its own Table 6 shows same-variety performance collapsing across environments. Its value to us is threefold: (a) a complete index inventory tied to physical quantities; (b) a concrete Khuzestan precedent showing what data those results required (Hyperion/Sentinel-2 + soil sampling); (c) an explicit list of failure modes to guard against.

### 2.7 Use for our work (`[design-only]`)
Use the index catalogue as *candidate input features*, not labels. Prefer SAVI/MSAVI/EVI2 over raw NDVI in high-biomass cane (echoing Zhao's rationale). Treat thermal/CWSI and ET routes as **blocked with current data**: our HLS `lwir11` is sr_scale-recovered TOA brightness temperature, not LST; no emissivity/atmospheric correction, no weather reanalysis in contract (see matrix). S1 vv/vh exists in the raw GeoTIFF source and the SAR-index family is therefore a legitimate extension. See matrix rows P2-1…P2-6.

---

## 3. Zhao et al. (2025) — phenologically aligned EVI2 anomalies

**Artifact.** `Improving crop condition monitoring using phenologically aligned vegetation index anomalies.pdf`, 19 pp.; *IJAEOG* 139 (2025) 104526, DOI 10.1016/j.jag.2025.104526 (`zhao.txt:1, 64`).

### 3.1 The precise defect they fix
Traditional VI anomalies compare year *y* to a multi-year baseline at the same calendar day. That silently assumes the crop is at the same growth stage every year on the same DOY. When planting/emergence and weather shift, the anomaly measures **phenology shift, not crop condition** (`zhao.txt:86-103`). This is the closest published analogue to our repo's core rule: detect *phase* anomalies, not DOY or magnitude.

### 3.2 Data (`[LIT]`)
- HLS v2.0, 30 m, 2–4 day revisit, L30+S30; EVI2 interpolated to daily with a modified Savitzky–Golay filter; only cloud/snow-free observations used (`zhao.txt:158-181, 229-244`).
- CDL 30 m crop mask 2018–2023; NASS gridded CCI at 9 km weekly, `CCI = (5·excellent + 4·good + 3·fair + 2·poor + very poor)/100`, coded 1–5 (`zhao.txt:185-197`).
- Daymet 1 km daily Tmax/Tmin for GDD (`zhao.txt:198-212`).
- Two PhenoCam sites (`arsbrooks10`, `arsbrooks11`) in adjacent fields, strict opposite corn–soybean rotation, imagery from 10 Jul 2019 (`zhao.txt:219-228, 422-428`).
- Region: HLS tile 15TVG, ~3,000,000 acres, 14 counties, corn+soybean 70% of cover, field sizes 250 m–1 km; years 2018–2023 with cold/wet 2019 (delayed planting/flood), 2020 drought + 10 Aug derecho, dry 2021, drought/heat 2022, record dry 2023 (`zhao.txt:108-169`).

### 3.3 Method, exactly
- `EVI2 = 2.5·(NIR − Red)/(NIR + 2.4·Red + 1)` (`zhao.txt:229-233`).
- **WISE** within-season green-up detection: gap-fill/smooth daily EVI2 with a flexible-window SG fit, remove spikes, then MACD trend detection; usable observation frequency ≤10 days is sufficient; WISE green-up differs from ground emergence by ~2–4 days on average (`zhao.txt:250-272, 640-650`).
- `GDD = (Tmax+Tmin)/2 − Tbase` with Tbase=10 °C, set to 0 above 30 °C or below base; `AGDD_i = Σ_{k=ve}^{i} GDD_k` where ve is the WISE green-up index (`zhao.txt:275-311`).
- Three time indices: **DOY** (calendar), **DAE** (`DOY − VE`, only post-green-up), **AGDD** (thermal time from VE). Baseline averaging: weekly bins for DOY/DAE, 10 °C bins for AGDD; baseline = 5-year mean 2018–2022 (`zhao.txt:277-319`).
- Crop-specific spatial aggregation: within a 9 km unit, keep only pixels whose CDL class is the target crop, average in space/time to stabilise the baseline; this matches the resolution of NASS CCI (`zhao.txt:313-331`).
- Anomaly is a **simple difference**, not a standardized anomaly: five years is too few to standardise (`zhao.txt:321-331, 403-406`). Crucially, anomalies are computed per 30 m pixel *first* and then aggregated to 9 km/county, so that pixel-level emergence alignment is preserved (`zhao.txt:336-348`).
- Evaluation: PhenoCam visual comparison (`zhao.txt:353-363, 422-458`), 30 m map inspection for 2019/2020/2023 (`zhao.txt:476-529`), weekly Pearson correlation with gridded CCI anomalies (CCI anomalies themselves given the same alignment) (`zhao.txt:364-369, 469-529`), and county yield anomalies detrended by a linear fit over 2018–2023 correlated with EVI2 anomalies by week and by cumulative windows 1–16 weeks (`zhao.txt:370-396, 552-585`).

### 3.4 Results (`[LIT]`)
- Field scale: DOY flags a negative anomaly in 2019 soybeans on 27 Jun only because emergence was delayed; after DAE/AGDD alignment the comparison is at the same stage and the anomaly becomes near-normal (`zhao.txt:437-457`). In corn (arsbrook11), DAE still overstates because 2020 grew slower post-emergence; AGDD corrects it (`zhao.txt:458-470`).
- Maps: late-Jun 2019 DOY shows widespread false "poor condition" from late planting; DAE/AGDD correct it to good condition, consistent with near-normal corn yield 193.95 bu/acre vs 197.32 bu/acre 2018–2022 mean, and soybean 53.56 vs 56.64 (`zhao.txt:486-503`). 2020 AGDD reveals drought/derecho damage that DAE under-reports (`zhao.txt:503-516`). 2023 AGDD corrects DAE's late-season overestimate for early-planted fields (`zhao.txt:517-530`).
- CCI: strongest agreement improvement in 2020; all-years combined correlation improves with alignment (`zhao.txt:527-529, 469-486`). **2019 is the counter-example**: alignment *lowers* correlation with NASS CCI, and the authors attribute this to observers themselves judging condition in a DOY frame (`zhao.txt:512-516`).
- Yield: corn weekly peak rises from ~0.34 (DOY, week 27) to ~0.6 later in season with alignment; soybean peaks 0.5–0.75; AGDD reaches 0.75; longer cumulative windows do not raise peak strength (`zhao.txt:552-585`). Conclusion: AGDD > DAE > DOY for yield, especially corn (`zhao.txt:677-699`).

### 3.5 Stated caveats (`[LIT-internal]`, important)
No field-scale objective ground truth exists; comparisons at 9 km/county do **not** validate 30 m performance (`zhao.txt:614-621`). NASS CCI is subjective and non-phase-aware (`zhao.txt:619-622, 512-516`). Five-year baseline can be contaminated by anomalous years such as 2020 (`zhao.txt:633-639`). WISE green-up ≠ emergence (2–4 d), and AGDD ignores soil moisture, fertilizer, cultivar and planting density (`zhao.txt:640-654`). Daymet and CDL are not available in near real-time, limiting operational use (`zhao.txt:645-670`).

### 3.6 Critical reading
The methodological core — *align by stage, then baseline, then difference* — is rigorous and directly transferable. But note two things a reviewer would press: (a) the "improvement" is measured against a reference (CCI) that is itself DOY-based, so agreement can *decrease* when the method is more correct (their 2019 case) — evaluation and method are on different time axes; (b) a 5-year mean with no variance normalisation means anomaly magnitude is not comparable across years or regions. For our 32-field, 2020–2025 HLS subset, the same constraints hold.

### 3.7 Use for our work (`[design-only]`)
This is our primary template. Implement a WISE-like green-up detector on our HLS EVI2/SAVI (per-pixel, dual-sensor dates collapsed first), then DOY→DAE alignment; AGDD is **blocked** unless weather is added under a contract extension (`zhao.txt:275-311` + our AGENTS.md). Reuse their "compute anomaly at native pixel then aggregate" rule — it fits our bbox-clipped zarr exactly if we apply `Farms_subset.geojson` + 1 px erosion and `valid_frac`/Fmask first. Do not import their CCI/yield validation: we have no equivalent labels; our ceiling is synthetic perturbation / leave-field-out / leave-time-out / spatial coherence. See matrix rows P3-1…P3-6.

---

## 4. Cao et al. (2026) — physics-guided deep learning for yield

**Artifact.** `Physics-guided deep learning for crop yield estimation.pdf`, 15 pp.; *Eur. J. Agron.* 172 (2026) 127850, DOI 10.1016/j.eja.2025.127850 (`cao.txt:1, 71`). Received/revised/accepted 14 Apr / 5 Sep / 7 Sep 2025, online 15 Sep 2025 (`cao.txt:72-73`).

### 4.1 The gap they claim to close
Physical models: explainable, low sample dependence, but incomplete processes, many parameters, poor large-scale performance. Statistical/DL models: flexible, efficient, but data-hungry, uninterpretable, poor extrapolation. Existing "hybrid" work mostly couples models at the **input–output** level (use PC model GPP/LAI as features), which does not change model structure; only a few put a mass-balance term in the loss (`cao.txt:78-119`). Their target is an **intrinsically hybrid** model with physics inside the network architecture (`cao.txt:120-145`).

### 4.2 The physical core
They use the Productivity model (PC model, Qiao et al.) as physical basis: optimality-based GPP for C3 plants combining the coordination and least-cost hypotheses with the Farquhar–von Caemmerer–Berry biochemical model; inputs PAR, FPAR and LUE from temperature, humidity, pressure, CO₂ (`cao.txt:237-265`). Canopy growth is carbon-mass-balance based: carbon demand of LAI = carbon supply supported by accumulated GPP (`cao.txt:269-283`). Physics embedded in **three** ways:
1. **Physical NN layers** implementing optimality-based LUE and GPP, with *dynamic*, endogenously estimated parameters mapped from climate by conventional layers (`cao.txt:289-302`).
2. **Physical loss term**: carbon mass balance (LAI carbon demand vs GPP-derived supply) plus MSE between LAI-derived FPAR and remotely sensed FPAR (`cao.txt:283-299`).
3. **Prior-knowledge loss** limiting deviation rates of estimated physical parameters from PC-model defaults/ranges (`cao.txt:283-299`).

Conventional part: LSTM main + CNN + pooling/flatten/FC for the "yield allocation" module, chosen to capture unresolved processes (`cao.txt:255-270, 284-291`). End-to-end joint optimisation (`cao.txt:301-311`).

### 4.3 Data and design
Study area: five Chinese provinces (Anhui, Hebei, Henan, Jiangsu, Shandong), ~75% of national wheat production, 2000–2019 (`cao.txt:168-181`). Inputs (Table 1): county yearly yield from statistical yearbooks (outliers <1 t/ha and counties <1000 ha wheat removed); ERA5-Land hourly climate (T, RH, precipitation, pressure, PAR) + NOAA annual CO₂; soil (250 m, 8 variables); SRTM elevation/slope (30 m); MODIS NDVI (250 m, 16-day) and FPAR (500 m, 8-day); ChinaCropPhen1km phenology (1 km) (`cao.txt:193-218`). All aggregated to county level and weekly steps, padded to 20 weeks; **3,765 county-year records** (`cao.txt:217-218`).

Evaluation: 5-fold random; leave-one-province-out (5 tests); leave-one-year-out (19 tests); remaining samples split 7:3 train/validation; LOO designs explicitly ensure no spatial or temporal overlap (`cao.txt:312-328`). Baselines: LSTM-CNN; and conventional combined model feeding PC-model GPP/LAI into LSTM-CNN (`cao.txt:323-328, 337-338`).

### 4.4 Results (`[LIT]`)
| Experiment | r | RMSE | NRMSE | Source |
|---|---|---|---|---|
| Overall (5-fold) | 0.90 mean; all tests >0.88 | 0.51 t/ha mean; all <0.55 | 8.9% mean; all <9.5% | `cao.txt:355-363` |
| Leave-one-province-out | 0.52 mean; min 0.24 | 1.1 t/ha mean; max 1.3 | 19% mean; max 23% | `cao.txt:364-368` |
| Leave-one-year-out | 0.86 mean; all >0.65 | 0.56 t/ha mean; max 1.07 | 10% mean; max 21% | `cao.txt:390-396` |

>96% of counties <1 t/ha mean error overall; >60% under LOO-province; 94% under LOO-year (`cao.txt:370-375, 389-391, 394-396`). Versus conventional DL: LOO-province r up to 10% higher, RMSE and NRMSE up to 15% lower; hybrid beats conventional DL in all five left-out provinces and conventional combined in four of five (`cao.txt:397-409`). LOO-year RMSE reduced by up to 4% (`cao.txt:412-417`). In the overall comparison, maximum RMSE reduction vs conventional models is 5% (`cao.txt:376-378`). `[LIT-internal]` The abstract's "average RMSE reduction of up to 15%" (`cao.txt:44-47`) refers to leave-one-out experiments, not the overall 5-fold test.

Mechanistic checks (`cao.txt:445-473`): carbon demand vs supply differ ~10% with the physical loss, much larger/unstable without it; SHAP patterns partly align with known phenology; dynamic parameters fluctuate across years/regions and track some stress responses. Ablations under leave-one-province-out (`cao.txt:556-589`): removing all physical structures raises RMSE 21%; removing CNN raises it 11%; removing the yield-allocation module has the largest effect; that module also shows highest output uncertainty under ±10% perturbation of all trainable parameters (100 random perturbations, relative SD of module output). Compute: ~2 min training+inference and ~2 GB memory per overall test (`cao.txt:602-613`).

### 4.5 Stated limitations (`[LIT-internal]`)
Management, cultivar, irrigation and fertilization are omitted (unavailable data) (`cao.txt:491-501`); input resolutions are coarse for spatial heterogeneity and yield statistics carry their own uncertainty (`cao.txt:491-501`); biomass allocation and nutrient absorption physics are not integrated (`cao.txt:529-537`); C3 physics chosen, C4 extension requires replacement (`cao.txt:538-542`); LSTM-CNN may be suboptimal (GNN suggested) (`cao.txt:542-545`); prior constraints may confound with data-driven components — authors call for parameter identifiability/disentanglement work (`cao.txt:526-537`); no explicit extreme-climate extrapolation test (`cao.txt:650-656`); no calibrated prediction intervals (`cao.txt:555-558`).

### 4.6 Critical reading
This is the best of the four as an *architecture and evaluation template*, but it is a **yield regression with official labels**. Its "physics" is differentiable process layers + soft residuals, not a PDE PINN — which matches our repo's definition of physics-guided. The claimed extrapolation evidence is leave-one-province/year, not out-of-distribution stress; the authors concede this. For our label-free setting, the transferable part is the *training and ablation discipline*, not the target or the loss on yield.

### 4.7 Use for our work (`[design-only]`)
Borrow: (a) end-to-end differentiable process layer with dynamic parameters bounded by prior knowledge; (b) residual losses for process consistency (for us: GDD/thermal-time stage progression, radiation-use/LAI envelope, water-supply/demand suppression — all Keating-style); (c) leave-one-field-out and leave-one-year-out splits with a *random* split only as an in-distribution reference; (d) module-removal ablations and parameter-perturbation uncertainty; (e) SHAP-style check that learned feature importance follows phenological phases. Block: ERA5-Land and CO₂ inputs (absent), official yield labels (absent), C3 GPP equations (sugarcane is C4; Keating gives C4 RUE/TUE parameters). See matrix rows P4-1…P4-6.

---

## 5. Romero-Izquierdo et al. (2026) — PRISMA review of hybrid modeling for CEA Digital Twins

**Artifact.** `Bridging physics and data: A systematic review of hybrid modeling approaches for Digital Twins in Controlled Environment Agriculture.pdf`, 28 pp.; *Comput. Electron. Agric.* 258 (2027) 112720, DOI 10.1016/j.compag.2026.112720 (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:1, 73`). Received/revised/accepted 18 Apr / 10 Sep / 15 Nov 2026, online 4 Dec 2026 (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:74-75`).

### 5.1 Review scope and methodology (`[LIT]`)
PRISMA 2020 systematic review screening 430 studies from Web of Science and Scopus, identifying 88 papers on hybrid modeling for agricultural Digital Twins published 2015–2026 (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:30-33, 56-63`). Study quality appraisal applied (modified Downs & Black checklist; `romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:63-64`). Snowballing added 11 studies (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:61-62`).

### 5.2 Five-architecture taxonomy (`[LIT]`)
The review proposes a taxonomy of **five hybridization architectures** (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:34-38, 84-97`):
1. **Serial architectures** (physics-first: residual correction; data-first: parameter estimation & data assimilation) — `§4.1`
2. **Parallel architectures** — `§4.2`
3. **Embedded architectures** (Physics-Informed Neural Networks, Neural ODEs, physics-guided architectures) — `§4.3`
4. **Replacement architectures: surrogate models** — `§4.4`
5. **Hybrid control architectures** (Model Predictive Control with hybrid process models; Reinforcement Learning with physics-based environments) — `§4.5`

Plus **transfer learning with physical priors** as a cross-cutting pattern (`§4.6`).

### 5.3 Key quantitative findings (`[LIT]`)
- **Application domains** (6 mapped): climate control, energy optimization, and crop growth are most densely studied (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:38-40, 120-127`).
- **Dominant components**: Energy balance models (physics) and artificial neural networks (data-driven) are the most used pair (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:42-43, 103-107`).
- **Benchmarking gap**: Only **9 of 88 studies (10.2%)** compare their hybrid approach against **both** physics-only and data-only baselines (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:43-45, 128-134`).
- **Maturity coding**: Only **6 of 88 studies (6.8%)** act on a physical facility in **closed loop**; half of the 48 self-described Digital Twin frameworks have **no live data connection** to a physical system (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:45-47, 135-142`).
- **PINN/Neural ODE** in CEA: fewer than **15 studies** applied directly to controlled environment settings (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:41-42, 112-115`).
- **Grey-box + hybrid MPC** identified as the **most mature** approaches (`romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt:40-41, 116-120`).

### 5.4 Critical reading
This is a **literature synthesis**, not an experimental result on our data. Its relevance to our PINN/PISSM line is **contextual only** (`[design-only]`):
- Confirms the **benchmarking gap** we must avoid: we pre-register `A2` (stage-aligned empirical), `PISSM` variants, and internal `Stage 1 EnKF` comparator on identical splits with falsifiable gates (`D1–D8`, `G0–G5`).
- The **maturity ceiling** (6.8% closed-loop) warns against overclaiming operational readiness — our `L2` ceiling until `Stage 3` field records is consistent.
- The **taxonomy** places our process-constrained state-space/residual hybrid (continuous-time `B, φ, s` + bounded `α_{f,c}` + Dual-Filter monitoring) in the **serial physics-first (residual correction)** or **embedded physics-guided** category, **not** PDE-solving PINN — which matches our `AGENTS.md` framing.
- The <15 PINN/Neural ODE CEA studies supports our choice to avoid neural ODE complexity for the CPU-light M0 core.

### 5.5 Use for our work (`[design-only]`)
Reference as **literature/design context only** — **NOT** as evidence for PISSM claims. Cite the full text at `Papers/text/romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt`. Do not import their CEA-specific crop growth models (greenhouse energy balance, CFD) — our system is open-field sugarcane with HLS optical/thermal and staged weather.

---

## 6. Cross-paper synthesis

### 6.1 Convergences
1. **Phenology/thermal time is the common currency.** Keating uses °C·days to drive development (`keating.txt:115-131`); Zhao uses AGDD to align anomalies (`zhao.txt:275-311`); Cao uses weekly steps matched to a physical crop model and phenology input (`cao.txt:217-227`). All three reject plain calendar time as sufficient.
2. **Physics as constraint, not as label.** None of the three process papers claims that a process variable *is* a stress observation. Keating's stress factors suppress rates; Cao's physics constrains learning; Zhao's thermal axis removes a confound.
3. **Staged, blocked evaluation.** Keating admits calibration dependence; Zhao honestly reports a case where alignment disagrees with the reference; Cao uses spatial and temporal holdouts with ablations. This is the standard our work should meet.
4. **Index proliferation is a warning, not a menu.** Vinayaka's tables show dozens of indices with inconsistent validation. Choosing features without a phase-aware target invites the exact circularity our AGENTS.md forbids.

### 6.2 Conflicts to resolve rather than average
- Keating's sucrose **rises** under water deficit (`keating.txt:261-267`), while magnitude-only reasoning ("low greenness = stress") would say the opposite. Any detector must be phase-aware.
- Zhao's AGDD-corrected anomalies can disagree with human CCI reports (`zhao.txt:512-516`). Correctness and reference agreement are different objectives; our reference-free setting avoids one but not the other (spatial coherence and synthetic perturbations have their own circularity risks).
- Cao's hybrid wins most in *extrapolation*, by up to 15% RMSE under leave-one-out, but only 5% in random splits (`cao.txt:376-378, 397-409`). In-distribution gains are small; this is a strong argument for making our split design the centrepiece.

### 6.3 What none of them provide
- No ground-truth water/salinity stress labels for Khuzestan sugarcane at 30 m. (Vinayaka's Khuzestan studies use Hyperion/Sentinel-2 plus soil ECe; those labels do not exist in our data contract.)
- No validated cycle boundaries for our 32 fields; our `cycles/` outputs remain `[unvalidated]` (`AGENTS.md`, PINN).
- No LST/ET/CWSI route with our current signals: `lwir11` is TOA brightness temperature, not LST (`AGENTS.md`, PINN).
- No weather/ERA5 in contract; AGDD therefore `absent` unless declared as an extension.

### 6.4 Honest placement on the validation ladder (our repo's L1–L5)
- Keating: L1-type process competence on calibration data; not independent validation (authors' own caveat) — literature evidence only.
- Vinayaka: not a model result; a literature synthesis, mostly L1/L2-style primary reports with heterogeneous designs.
- Zhao: L2–L3 evidence (controlled anomaly types, cross-year/cross-county evaluation), with L4 explicitly *not* established at 30 m (`zhao.txt:614-621`).
- Cao: L3 (leave-one-province/year) for yield; not L4/L5 for stress.
- **Our work today:** no model claim; `cycles/` boundaries `[unvalidated]`. Any detector we build from these papers starts at L1 and can honestly reach at most L2 (controlled synthetic deviations + spatial/held-out coherence). L4 requires labels we do not have.

---

## 7. Artifact / provenance ledger

| Deliverable | Path | Notes |
|---|---|---|
| Full text, Keating 1999 | `Papers/text/b-a-keating-1999-modelling-sugarcane-production-systems-I.txt` | `pdftotext -layout`; legacy ligatures ®→fi, ¯→fl, ±→–, ÿ→⁻, `8C`→`°C` normalized; 8,732 words |
| Full text, Vinayaka 2025 | `Papers/text/vinayaka-2025-harnessing-AI-remote-sensing-precision-sugarcane.txt` | ligatures ﬁ/ﬂ/ﬃ normalized; 15,860 words |
| Full text, Zhao 2025 | `Papers/text/zhao-2025-phenologically-aligned-VI-anomalies.txt` | soft hyphens removed; 11,669 words |
| Full text, Cao 2026 | `Papers/text/cao-2026-physics-guided-deep-learning-crop-yield.txt` | soft hyphens removed; 12,000 words |
| Full text, Romero-Izquierdo et al. 2026 | `Papers/text/romero-izquierdo-2026-hybrid-modeling-dtw-cea.txt` | PRISMA 2020 review, 2254 lines; hybrid modeling for CEA Digital Twins |
| These notes | `Papers/COMPREHENSIVE_READING_NOTES.md` | deep read, `[LIT]`-labelled, line-cited |
| Research matrix | `Papers/PINN_RESEARCH_MATRIX.md` | transfer/gap matrix to our work |

**Reproducibility of extraction.** Command pattern (from `Papers/`): `pdftotext -layout -enc UTF-8 "<file>.pdf" /tmp/opencode/pinn_papers_txt/pN.txt`, then a one-off normalizer (scratch script kept outside the repo at `/tmp/opencode/pinn_papers_txt/clean_text.py`). No model, seed, or data product is involved; the only "result" here is text and claims traceable to the files above.

**Do not treat this note as evidence for a model claim.** It is a literature reading artifact. Every performance number belongs to the cited paper's experiment, not to our fields.
