# Generalising one crop growth / RS crop model across crops (sugarcane → rice, wheat, canola)
Literature review, 2026-12-08. Scope 2018–2026, with older anchor sources only where they define parameters.
Every source below was opened (publisher page, arXiv, Crossref/OpenAlex metadata+abstract, or raw parameter file). Where only an abstract was read, it says so.

---

## Part 1 — Crop-generic process models: how they parameterise a crop

| Framework | How a crop is defined | What that means for transfer |
|---|---|---|
| **WOFOST / PCSE** (also inside SWAP) | One code base; each crop = YAML file of scalars + piecewise tables (AFGEN) indexed by development stage DVS 0→1 (emergence→anthesis)→2 (maturity). 23 crops in the official repo, multiple varieties per crop. https://github.com/ajwdewit/WOFOST_crop_parameters (branches wofost72/73/81) | Cleanest "crop = parameter vector" design. DVS is a normalised phenological clock, so all crops share one time axis. |
| **APSIM NextGen – Plant Modelling Framework (PMF)** | Plant / Organ / Phenology / Arbitrator classes + low-level Function classes; a crop is a configuration file that selects and parameterises them. Brown et al. 2014, *Env. Model. Softw.* 62:385–398, https://doi.org/10.1016/j.envsoft.2014.09.005 | A crop is a *structure + parameters*, not only parameters. Sugarcane (APSIM-Sugar, Keating 1999) and canola (Robertson & Lilley 2016) have crop-specific processes (ratooning, pod photosynthesis). |
| **DSSAT CSM** (CERES cereals, CROPGRO legumes, CANEGRO sugarcane) | Species file → ecotype file → cultivar file hierarchy within shared modules. Jones et al. 2003, *Eur. J. Agron.* 18:235–265, https://doi.org/10.1016/S1161-0301(02)00107-7 | The species/ecotype/cultivar hierarchy is a ready-made template for a hierarchical prior (crop → variety → field). |
| **AquaCrop** (FAO) | Water-driven: biomass = WP* × Σ(Tr/ET0); yield = HI × biomass; canopy cover CC (not LAI). Crop files with Tbase/Tupper, GDD stage thresholds, WP*, HI0, CCx, Kcb, stress thresholds. Python port defaults: https://github.com/aquacropos/aquacrop (aquacrop/entities/crops/crop_params.py) | Few, interpretable parameters; CC maps directly to RS fractional cover; no canola in AquaCrop-OSPy defaults (rapeseed has to be calibrated, see Aboodeh 2024 below). |
| **SAFY** | Monteith LUE model with ~13 parameters (ELUE, k, phenology GDD, leaf partitioning, senescence); designed for GAI/LAI assimilation. Duchemin et al. 2008, *Env. Model. Softw.* 23:876–892, https://doi.org/10.1016/j.envsoft.2007.10.003 (metadata verified via Crossref) | Already re-parameterised for wheat, rapeseed and sugarcane (papers below) — the closest existing "one RS model, many crops" lineage. |
| **LINTUL** | RUE-based family; LINTUL5 is now fully differentiable in PyTorch (`torchcrop`: https://github.com/geonextgis/torchcrop). diffWOFOST is the WUR differentiable WOFOST (https://wur-ai.github.io/diffWOFOST) | Both give an end-to-end-trainable physics core, which is what a hybrid model needs. |

### 1.1 Crop-specific parameters — values pulled from the sources

Raw WOFOST 7.2 files were downloaded and parsed (`/workspace/projects/97d39aad-c0fc-4a22-b30b-ac2808a8f1a6/work/cropgen/{sugarcane,rice,wheat,rapeseed}.yaml`). The AquaCrop-OSPy defaults come from `aq_crop_params.py` in the same folder. Varieties used: Sugarcane_VanHeemst_1988, Rice_501, Winter_wheat_102, Oilseed_rape_1001.

| Parameter | Sugarcane | Rice (paddy) | Wheat (winter) | Canola / rapeseed | Source |
|---|---|---|---|---|---|
| **RUE** (g DM MJ⁻¹) | 1.80 plant crop / 1.65 ratoon (APSIM-Sugar). RUE_MAX ≈ 3.0 g MJ⁻¹ SRAD (aboveground, stable across 40 varieties); other models use RUE_O 1.3–2.1 | 2.39 g MJ⁻¹ **IPAR** (4 US cultivars) | not found as a fetched field value; Sinclair (2010) puts the practical limit at 2.8 g MJ⁻¹ PAR for rice & wheat | 1.2 g MJ⁻¹ (10 % lower during pod-fill) | Keating 1999; Christina 2025; Kiniry 2001; Sinclair 2010 abstract; Robertson 1999 |
| Practical upper RUE limit | 3.8 g MJ⁻¹ PAR (C4) | 2.8 g MJ⁻¹ PAR | 2.8 g MJ⁻¹ PAR | — | Sinclair 2010 abstract (https://scisoc.confex.com/scisoc/2010am/webprogram/Paper58437.html) |
| **k** (extinction coefficient) | 0.5 (KDIFTB) | 0.6 (KDIFTB); field 0.37 (main crop) | 0.6 | 0.54 (WOFOST); 0.60 leaf, 0.35 pod (APSIM) | WOFOST; Kiniry 2001; Robertson 1999 |
| **Tbase / Topt / Tmax**, development | WOFOST DTSMTB: base 10 °C, rising to a cap at 35 °C. AquaCrop: Tbase 9, Tupper 32 | WOFOST: base 10, cap at 25. AquaCrop: 8 / 30 | WOFOST: base 0, cap at 30. AquaCrop: 0 / 26 | WOFOST: base 4, cap at 35. APSIM: 0 / 25 / 35. Robertson 2002: base 0, opt 20 | WOFOST, AquaCrop, APSIM-Canola, Robertson 2002 |
| T-response of **RUE/photosynthesis** | Wang-Engel recommended: Tb 7 °C, Topt 30–33 °C, Tmax 36–38 °C (GPP type). APSIM uses Tb 9, Canegro 10 | TMPFTB: 0 at 10 °C, 1 at 25–35 °C, 0 at 42 °C | TMPFTB: 0.6 at 10, 1 at 15–25, 0 at 35 °C | TMPFTB: 1 at 10–30, 0 at 35 °C | Christina 2025; WOFOST |
| **Phenology thermal time** | TSUM1 5681 / TSUM2 642 °C·d (DVS used as a clock: cane is harvested before flowering) | TSUM1 875 / TSUM2 625. AquaCrop GDD: flowering starts at 1150, senescence 1300, maturity 1900 | TSUM1 853 / TSUM2 975. AquaCrop GDD: HI start 1250, maturity 2400 | TSUM1 240 / TSUM2 600 (WOFOST). Satellite-derived: ≈425 GDD to peak flowering (d'Andrimont 2020) | WOFOST; AquaCrop; d'Andrimont 2020 |
| **Vernalisation / photoperiod** | none (IDSL 0) | none in Rice_501 | IDSL 2: photoperiod (DLO 16.3 h, DLC 8 h) + vernalisation (VERNSAT 44 d, VERNBASE 9 d) | WOFOST OR_1001 uses photoperiod only (IDSL 1); field: vernalisation saturates at ~25 d at 3 °C, photoperiod response 10.8–16.3 h | WOFOST; Robertson 2002 |
| **Harvest index / partitioning** | AquaCrop HI0 0.35; WOFOST: storage-organ fraction FOTB jumps only after DVS 1 | AquaCrop HI0 0.43; field HI 0.32 | AquaCrop HI0 0.48 | HI not fetched. APSIM: HI rises 0.01 d⁻¹ during pod fill; grain energy multiplier 1.5 | AquaCrop; Kiniry 2001; Robertson 1999 |
| **Conversion efficiency of storage organ** (CVO) | 0.73 | 0.684 | 0.709 | **0.45** (oil-rich seed is costly) | WOFOST |
| **WP\*** (g m⁻²) | 30 (C4) | 19 | 15 | not in defaults | AquaCrop |
| **Kc** ini / mid / end (FAO-56) | 0.40 / 1.25 / 0.75 | 1.05 / 1.20 / 0.90–0.60 (Kc ini 1.10–1.20 in arid climates) | 0.7 (non-frozen soil) / 1.15 / 0.25–0.4 | 0.35 / 1.0–1.15 / 0.35 | FAO-56 Table 12, https://www.fao.org/4/x0490e/x0490e0b.htm |
| **Season length** (FAO-56 Tab. 11) | virgin 405–720 d; ratoon 280–420 d | 150–180 d | 180–335 d (winter) | — | FAO-56 Table 11 |
| **Aeration stress** | yes (Aer 5) | **disabled** (Aer = −1e10: flooded by design) | yes | — | AquaCrop-OSPy |

How to read this table:
- **Values from different frameworks are not interchangeable.** RUE comes in g per MJ of PAR or of global radiation, intercepted or absorbed, aboveground or whole-plant, net or gross (Christina 2025, Table 4). Thermal time depends on each framework's Tbase and cap. Use each value as a **prior with a declared unit convention**, not as a constant.
- **The WOFOST sugarcane set is old** (Van Heemst 1988, https://edepot.wur.nl/218353) and has no ratoon logic. For sugarcane priors, APSIM-Sugar (Keating 1999) and Christina 2025 are more defensible.
- **Wheat RUE is a gap.** The only fetched wheat RUE is Sinclair's upper limit. A field value (for example Kemanian et al. 2004, cited secondhand at ~1.6–1.7 g MJ⁻¹) was not opened.

---

## Part 2 — Key papers (17), verified

### A. Crop-generic and crop-conditioned ML

**1. Luo, Y., Zhu, X., Zeng, S., Xiang, W., Bishop, T.F., Wang, Z., Hu, K. (2026). PhenoYieldNet: Learning Crop-Aware Phenological Responses for Multi-Crop Yield Prediction. CVPR 2026, pp. 15870–15879.** https://openaccess.thecvf.com/content/CVPR2026/papers/Luo_PhenoYieldNet_Learning_Crop-Aware_Phenological_Responses_for_Multi-Crop_Yield_Prediction_CVPR_2026_paper.pdf (full text read). Code: https://github.com/roroyo/PhenoYieldNet
- *Method:* Shared multimodal encoder: SpectralGPT ViT for Sentinel-2 plus an MLP for weather, joined by cross-attention. The encoder is adapted by temporal-contrastive SSL and then frozen. A **Crop Phenology Bank** (one learnable embedding per crop) acts as the attention query in a crop-aware temporal decoder. The decoder adds multi-scale trend/variation decomposition as an attention bias. The loss is computed in log space to handle crops with different yield scales.
- *Result:* CropNet (US counties; corn, cotton, soybean, winter wheat). The multi-crop model beats the single-crop models for corn and cotton (cotton RMSE 54.9 vs 71.2 lb/ac). The crop bank improves most crops in ablation.
- *Limitation (stated by the authors):* The bank is indexed by species, so it **cannot generalise to an unseen crop**. Winter wheat (full-year cycle, minority class) is *worse* in the multi-crop model (R² 0.136 vs 0.180). This is directly relevant: a long-cycle crop is hurt by sharing a model with short-season crops. Results are county-level only, with a single test year.

**2. Tseng, G., Kerner, H., Rolnick, D. (2025). Task-Informed Meta-Learning for Remote Sensing. CVPR Workshops (EarthVision) 2025.** https://openaccess.thecvf.com/content/CVPR2025W/EarthVision/papers/Tseng_Task-Informed_Meta-Learning_for_Remote_Sensing_CVPRW_2025_paper.pdf (full text read). Code: https://github.com/nasaharvest/timl
- *Method:* MAML plus a task encoder. **Explicit metadata** (location and a one-hot FAO crop category) generates FiLM modulations of the learner's hidden layers. "Forgetfulness" drops tasks the model has already memorised.
- *Result:* CropHarvest mean AUC 0.890 vs 0.813 for MAML. On Brazil coffee with only 21 positive samples, F1 is 0.835 vs 0.496. On US soybean yield, RMSE 5.29 beats the Deep GP (5.54).
- *Limitation:* Needs a large multi-task pretraining pool. Metadata is a fixed one-hot, so there is no continuous crop descriptor. **The FiLM-from-crop-descriptor idea is the most portable piece for this work.**

**3. Khan, S., Li, D., Maimaitijiang, M. et al. (2024). Using gross primary production data and deep transfer learning for crop yield prediction in the US Corn Belt. *Int. J. Appl. Earth Obs. Geoinf.* 131:103965.** https://doi.org/10.1016/j.jag.2024.103965 (abstract read)
- *Method:* DNN, 1D-CNN and GRU on MODIS GPP time series. Explicit **crop-type transfer** (corn↔soybean) and location transfer.
- *Result:* Crop-type transfer R² 0.52–0.78 (soybean) and 0.64–0.90 (corn). 1D-CNN was best.
- *Limitation:* Two summer C3/C4 row crops in one region. A physically meaningful input (GPP) is what makes cross-crop transfer feasible. That supports putting a shared *physical state* (GPP, LAI, ET) between sensor and crop head.

### B. Remote-sensing foundation models (crop-agnostic encoders)

**4. Tseng, G., Cartuyvels, R., Zvonkov, I., Purohit, M., Rolnick, D., Kerner, H. (2023). Lightweight, Pre-trained Transformers for Remote Sensing Timeseries (Presto). arXiv:2304.14065.** https://arxiv.org/abs/2304.14065 · https://github.com/nasaharvest/presto
- *Method:* Masked-autoencoding of **pixel time series** (S1, S2, ERA5, SRTM, Dynamic World), using structured masking over channel groups and time.
- *Result:* Competitive with much larger image models at a fraction of the compute. It can be used as a frozen feature extractor.
- *Limitation:* Pixel-level with no spatial context. In the Prithvi-EO-2.0 PASTIS benchmark, Presto was the weakest model (mIoU 28.1 vs 53.4 at 100 % labels). **For a laptop / no-GPU setting it is still the most realistic pretrained backbone.**

**5. Tseng, G., Fuller, A., Reil, M., Herzog, H., Beukema, P., Bastani, F., Green, J.R., Shelhamer, E., Kerner, H., Rolnick, D. (2025). Galileo: Learning Global & Local Features of Many Remote Sensing Modalities. Proc. ICML 2025, PMLR 267:60280–60300.** http://proceedings.mlr.press/v267/tseng25a.html · https://github.com/nasaharvest/galileo
- *Method:* Multimodal transformer (optical, SAR, elevation, weather, pseudo-labels) with dual global and local masked-modelling contrastive losses. Accepts both pixel time series and images.
- *Result:* Reported as a single generalist that outperforms specialist models (from the abstract and benchmark table: best rank among the compared models on pixel time series). A **nano** checkpoint exists.
- *Limitation:* The benchmark tasks are mapping and classification, not biophysical regression. No crop-physiology constraints.

**6. Li, W., Liang, S., Chen, K., Chen, Y., Ma, H., Xu, J., … Shi, Z. (2026). AgriFM: A multi-source temporal remote sensing foundation model for agriculture mapping. *Remote Sens. Environ.* 334:115234.** https://doi.org/10.1016/j.rse.2026.115234 (arXiv 2505.21357) · https://github.com/flyakon/AgriFM
- *Method:* Video Swin Transformer with synchronised spatio-temporal downsampling, pretrained on more than 25 M MODIS, Landsat-8/9 and Sentinel-2 samples, **supervised by land-cover fractions**.
- *Result:* Beats general-purpose RS foundation models on agricultural land, field boundaries, paddy rice and winter wheat mapping.
- *Limitation:* A mapping model, not a growth-state model. GPU-heavy.

**7. Szwarcman, D., Roy, S., Fraccaro, P., Gíslason, T., Blumenstiel, B., et al. (2025/26). Prithvi-EO-2.0: A Versatile Multitemporal Foundation Model for Earth Observation Applications. *IEEE TGRS* 64:1–20.** https://doi.org/10.1109/TGRS.2025.3642610 (arXiv 2412.02732)
- *Method:* 300M/600M ViT MAE on 4.2 M HLS time series (HLS is the same Landsat/Sentinel-2 harmonised product used in the CropStress data).
- *Result:* US multi-crop segmentation mIoU 50.7 (U-Net 42.6). PASTIS 53.4 (100 %) / 37.4 (10 % labels).
- *Limitation:* Three-frame inputs for crop tasks, which is far from a full season. Too large for laptop fine-tuning. A 2026 arXiv paper studies its transfer under phenological shift (arXiv 2610.08810; seen in search, not opened).

**8. Cong, Y., Khanna, S., Meng, C., Liu, P., Rozi, E., He, Y., Burke, M., Lobell, D., Ermon, S. (2022). SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery. NeurIPS 35:197–211.** arXiv 2207.08051 (abstract read). Temporal embeddings plus independent masking across time, and band-group spectral encodings. Up to 14 % transfer gain on land cover. Image-level, not phenology-aware. Included for completeness.

### C. Domain adaptation across regions and phenology shift

**9. Nyborg, J., Pelletier, C., Lefèvre, S., Assent, I. (2022). TimeMatch: Unsupervised cross-region adaptation by temporal shift estimation. *ISPRS J. Photogramm. Remote Sens.* 188:301–313.** https://doi.org/10.1016/j.isprsjprs.2022.04.018 · https://github.com/jnyborg/timematch
- *Method:* Estimates the **phenological time shift** between source and target regions using source-model confidence, then self-trains with shifted pseudo-labels.
- *Result:* Average macro-F1 gain of +11 % over other UDA methods across Denmark/France/Austria.
- *Limitation:* A single global shift per region, with a maximum of 60 days. A crop-specific, thermal-time-based alignment (the same author's thermal positional encoding work) is the physically grounded generalisation. The **lesson for this work:** index time by crop-specific thermal time/DVS, not by calendar day.

### D. Hybrid, process-guided and differentiable models (trained on one crop or process model, then transferred)

**10. Solow, W., Pesantez-Cabrera, P., Keller, M., Khot, L., Saisubramanian, S., Fern, A. (2026). A Hybrid Modeling Framework for Crop Prediction Tasks via Dynamic Parameter Calibration and Multi-Task Learning. arXiv:2603.15411 (IJCAI 2026).** https://arxiv.org/abs/2603.15411
- *Method:* A neural network **predicts the parameters of a differentiable biophysical model** (phenology, cold hardiness), with multi-task sharing across cultivars.
- *Result:* +60 % phenology and +40 % cold-hardiness accuracy vs deployed biophysical models.
- *Limitation:* Grape cultivars, not crop species. No remote sensing. **This is the parameter-network pattern to copy, with "crop" one level above "cultivar".**

**11. Lin, Y., Bathiany, S., Badri, M., Gelbrecht, M., Hess, P., Groenke, B., Heinke, J., Müller, C., Boers, N. (2025, rev. 2026). NeuralCrop: Combining physics and machine learning for improved crop modelling. arXiv:2512.20177.** https://arxiv.org/abs/2512.20177
- *Method:* A differentiable hybrid of LPJmL with NN components. It is **first trained to reproduce the process model, then fine-tuned on flux-tower data**.
- *Result:* 32.6–45.2 % lower NRMSE on daily C/H₂O fluxes. Improved yield correlation over 71 % (EU wheat) and 84 % (US maize) of the area. About 100× faster on GPU.
- *Limitation:* Global gridded scale. Wheat and maize only. Relies on eddy-covariance data.

**12. Liu, L., Zhou, W., Guan, K., Peng, B., Xu, S., et al. (2024). Knowledge-guided machine learning can improve carbon cycle quantification in agroecosystems. *Nat. Commun.* 15:357.** https://doi.org/10.1038/s41467-023-43860-5 (abstract read)
- *Method:* KGML-ag. Pretrain on more than 14 M synthetic samples from the *ecosys* process model with knowledge-guided losses, then fine-tune on observations plus RS.
- *Result:* Beats both the process model and black-box ML across the US Corn Belt.
- *Limitation:* Maize/soy systems. Heavy synthetic-data infrastructure.

**13. von Bloh, M., Lobell, D., Asseng, S. (2024). Knowledge informed hybrid machine learning in agricultural yield prediction. *Comput. Electron. Agric.* 227:109606.** https://doi.org/10.1016/j.compag.2024.109606 (full text read)
- *Method:* DSSAT-Nwheat synthetic samples (observed, historical and **climate-projection weather**) added to 76,466 German field records across 751 cultivars. A multi-loss variant also predicts 126 simulated crop-state variables.
- *Result:* NN error −8 % vs data-only. Gains came mainly from **hot-tail synthetic samples**. Diversity mattered more than synthetic set size. Water/N-stress states were poorly learned (rRMSE ≈ 250 %).
- *Limitation:* Random forest got *worse* with synthetic data. Wheat only. One reference cultivar calibrated.

### E. One RS-assimilation model re-parameterised per crop (the SAFY lineage)

**14. Xu, J., Du, X., Dong, T., Li, Q., Zhang, Y., et al. (2025). Estimation of sugarcane biomass from Sentinel-2 leaf area index using an improved SAFY model (SAFY-Sugar). *Int. J. Appl. Earth Obs. Geoinf.* 140:104570.** https://doi.org/10.1016/j.jag.2025.104570 (abstract read)
- *Method:* SAFY plus a temperature-driven **stalk-partitioning module**. S2-LAI is assimilated.
- *Result:* Stalk biomass R² 0.94, nRMSE 26 %. Plain SAFY with a fixed allocation coefficient overestimates stalk biomass.
- *Limitation:* Plant-cane handling and ratoon cycles are not the focus. **Evidence that a generic LUE core needs one crop-specific organ module for sugarcane.**

**15. Allies, A., Roumiguié, A., Fieuzal, R., Dejoux, J.-F., Jacquin, A., et al. (2022). Assimilation of multisensor optical and multiorbital SAR satellite data in a simplified agrometeorological model for rapeseed crops monitoring. *IEEE JSTARS* 15:1123–1138.** https://doi.org/10.1109/JSTARS.2021.3136289 (abstract read)
- *Method:* SAFY for rapeseed. S2/L8 GAI plus **S1-derived dry mass** (884 S1 images, six orbits) are assimilated. 43 fields, 3 years, France.
- *Result:* GAI R² 0.92, DM R² 0.84. Joint SAR+optical assimilation controls the model better than either alone.
- *Limitation:* Calibrating the SAR→DM relation is site-dependent.

### F. Crop-specific RS signals that a generic model must accommodate

**16. d'Andrimont, R., Taymans, M., Lemoine, G., Ceglar, A., Yordanov, M., van der Velde, M. (2020). Detecting flowering phenology in oil seed rape parcels with Sentinel-1 and -2 time series. *Remote Sens. Environ.* 239:111660.** https://doi.org/10.1016/j.rse.2020.111660 (abstract read)
- *Method:* Peak flowering from the S2 **NDYI** (green−blue)/(green+blue) maximum plus the S1 **VV local minimum**, on 32,355 German parcels.
- *Result:* Accuracy of 1–4 days. S1 lags S2 by 1 day. **Inverted to ≈425 GDD to flowering** (a satellite-derived crop-model parameter).
- *Limitation:* Germany, winter OSR, one year. The yellow petals briefly *lower* NDVI, so a "crop-agnostic" NDVI model will flag canola flowering as an anomaly unless it knows the crop.

**17. Zhan, P., Zhu, W., Li, N. (2021). An automated rice mapping method based on flooding signals in synthetic aperture radar time series (ARM-SARFS). *Remote Sens. Environ.* 252:112112.** https://doi.org/10.1016/j.rse.2020.112112 (metadata verified; the method is described consistently in follow-ups)
- *Method:* The **V-shaped Sentinel-1 VH dip** around flooding and transplanting gives training-free rice mapping.
- *Result:* +13–37 % accuracy over earlier methods across Hubei, Liaoning and Guangdong.
- *Limitation:* Assumes a flooding phase, so direct-seeded / intermittently irrigated rice weakens the signal. That matters in Khuzestan (see below).

### Supporting physiology / benchmark sources (opened)
- Keating, B.A., Robertson, M.J., Muchow, R.C., Huth, N.I. (1999). APSIM-Sugarcane. *Field Crops Res.* 61:253–271 (in repo: `repos/PINN/Papers/text/b-a-keating-1999-…`). RUE 1.80 plant / 1.65 ratoon. Ratoons have faster early canopy expansion.
- Christina, M., Clark, D., Marin, F.R., et al. (2025). Sugarcane radiation use efficiency… *Agric. For. Meteorol.* 375:110854. https://doi.org/10.1016/j.agrformet.2025.110854 (full text read). Findings: RUE_MAX is stable across 40 varieties and 6 countries; **no plant-vs-ratoon effect on RUE** (crop-class F-tests not significant); cardinal temperatures matter more than the choice of formalism.
- Kiniry, J.R., McCauley, G., Xie, Y., Arnold, J.G. (2001). Rice parameters… *Agron. J.* 93:1354–1361. https://doi.org/10.2134/agronj2001.1354
- Robertson, M.J., Holland, J.F., Kirkegaard, J.A., Smith, C.J. (1999). Simulating growth and development of canola in Australia (APSIM-Canola), GCIRC 10th Int. Rapeseed Congress. https://www.gcirc.org/fileadmin/documents/Proceedings/IRC1999Canberravol2/143.htm ; and Robertson & Lilley 2016, *Crop Pasture Sci.* 67:332–344, https://doi.org/10.1071/CP15267
- Robertson, M.J., et al. (2002). Environmental and genotypic control of time to flowering in canola and Indian mustard. *Aust. J. Agric. Res.* https://doi.org/10.1071/AR01182 (abstract read)
- Kallenberg, M., Paudel, D., et al. (2026). CY-Bench… *Earth Syst. Sci. Data* 18:3997–4018. https://doi.org/10.5194/essd-18-3997-2026. A standardised wheat/maize yield benchmark with spatial, temporal and anomaly splits. Usable as an external test bed for the wheat arm.

---

## Part 3 — Specific challenges

### 3.1 Perennial ratoon sugarcane vs annual crops
- **Cycle structure.** Cane runs 12–24 months as virgin cane (FAO-56: 405–720 d), then annual ratoons (280–420 d), typically 5–7+ cycles (ESSD 2022 Brazil sugarcane map paper, https://essd.copernicus.org/articles/14/2065/2022). There is no sowing date after the first cycle; the "start of season" is the previous harvest. Annual-crop phenology extractors (SOS/EOS on one hump) break on ratoon time series. A 2024 paper automates growth-stage extraction for multi-ratoon NDVI series with FFT season decomposition (Remote Sens. 16:4244, https://www.mdpi.com/2072-4292/16/22/4244; abstract seen only).
- **Physiology.** APSIM gives ratoons a lower RUE (1.65 vs 1.80) and faster early leaf area. Christina 2025 finds no crop-class effect on RUE_MAX. *Treat ratoon number as a covariate on canopy-expansion parameters, not on RUE.* The "reduced growth phenomenon" (RUE decline with crop age, lodging) is real and is in no generic model.
- **Model consequence.** The generic core needs a **reset/regrowth event** (harvest → ratoon with retained roots), which WOFOST lacks and APSIM-Sugar has. SAFY needs a stalk module (SAFY-Sugar).

### 3.2 Flooded rice
- The optical signal at transplanting is mostly water. The flooding signal is the strongest, most crop-specific cue (S1 VH V-shape, ARM-SARFS; LSWI > EVI). AquaCrop turns aeration stress off for paddy rice, and FAO-56 Kc ini for rice in arid climates is 1.10–1.20 because evaporation is from standing water. **A water-stress module trained on sugarcane (ET-deficit → stress) is wrong for paddy rice: low ET/high LST is not the failure mode.**
- **Khuzestan specifics:** Mokhtaran, Mohammadi & Dehghanisanij (2025), *Water Res. Agric.* 38(4):311–339, https://doi.org/10.22092/jwra.2024.367168.1057 (page read), mapped 136,770 ha of traditional flooded rice vs 43,172 ha of **khoshkeh-kari** (dry direct-seeded, intermittent irrigation) in 2023. Overall accuracy 99.65 % with S2/L9/WaPOR + RF. Khoshkeh-kari cut ETa by 13–24 %. So **"rice" in Khuzestan is two water regimes**, and SAR flooding rules will miss part of it.

### 3.3 Winter wheat and canola
- **Phenology drivers.** Wheat: vernalisation + photoperiod (WOFOST IDSL 2). Canola: vernalisation saturates at ~25 d at 3 °C and photoperiod acts from emergence (Robertson 2002). In Khuzestan's mild winter (Ahvaz), vernalisation is likely partial; the spring cultivars Hyola 4815 and Aram were used in the Khuzestan AquaCrop study. *This is my inference from cultivar type, not a sourced statement.* A GDD-only clock transferred from sugarcane will mistime both crops. The clock must include **photo-vernal-thermal units**.
- **Canola's yellow-flower signal.** NDYI/VV-minimum flowering detection (d'Andrimont 2020; NRFI/NBYVI follow-ups). NDVI dips during flowering while biomass keeps rising, and pods take over photosynthesis (APSIM pod k 0.35, RUE −10 %). A crop-agnostic "greenness down = stress" assumption is false here.
- **Oil-yield energetics:** CVO 0.45 vs ~0.7 for cereals. Biomass→yield conversion is strongly crop-specific.

### 3.4 Iran / Khuzestan RS crop modelling (found and opened)
- Sugarcane: Rahimi Jamnani, Mirzaei & Liaghat (2022). Evaluation of sugarcane irrigation using AquaCrop model and remote sensing (SEBAL). *Irrig. Drain.* 71(4):1034–1047. https://doi.org/10.1002/ird.2718 (abstract read).
- Sugarcane yield from long Landsat series, Shoeibiyeh (Khuzestan): ISPRS Archives XLII-4/W18 (2019) 645. https://isprs-archives.copernicus.org/articles/XLII-4-W18/645/2019/ (abstract read; accumulated VIs over growth periods, 2004–2016).
- Rapeseed: Aboodeh, Bakhshandeh, Moradi-Telavat, Siadat, Moosavi, Alamisaeid (2024). Capacity of AquaCrop model in simulating … spring rapeseed. *OCL* 31:19. https://doi.org/10.1051/ocl/2024016 (full text read). Ahvaz, 2 seasons, Hyola 4815 and Aram. Yield NRMSE 1.8 % calibration / 15.4 % validation. AquaCrop overestimates yield under flowering-stage water cut-off.
- Rice: Mokhtaran et al. 2025 (above).
- Also seen in search, not opened: APSIM-canola climate study at 5 Khuzestan sites (mmws.uma.ac.ir, 2026); sugarcane height from Landsat 8 + ML, Shoeibiyeh (Agric. Res. 2026); Dehkhoda agro-industry sugarcane yield with S2 + management ML (jrmam.sku.ac.ir); AquaCrop sugarcane water optimisation at Amirkabir (jstnar.iut.ac.ir; already in your repo as `abedinzadeh-1400-…`).
- **Gap:** I found **no Khuzestan paper that transfers one RS crop model across sugarcane, wheat, rice and canola.** Every study is single-crop. That gap is a defensible novelty claim, pending one more targeted Persian-language search (SID/Magiran).

---

## Part 4 — Synthesis

### 4.1 What a crop-generic architecture should look like

```
           ┌──────────── observations ────────────┐
 HLS/S2/L8 refl., LST, S1 VV/VH, weather (T, Rs, VPD, ET0), mask
           │                                     │
   [E] shared RS encoder  (Presto/Galileo-nano class, or own SSL Transformer)
           │  z_t  (crop-agnostic features)
           ▼
   [S] state-observation head:  z_t → {LAI or CC, fAPAR, ET/ETa, flood fraction, flowering index}
           │                         (crop-agnostic physical states, supervised by PROSAIL/METRIC/S1 retrievals)
           ▼
   [P] differentiable physics core  (LUE/AquaCrop-style, daily):
         dB/dt = RUE·f(T)·fAPAR·Rs·min(Ws,Ns);  phenology clock DVS from photo-vernal-thermal units;
         canopy & senescence; water balance with crop Kc/Kcb; optional organ module (stalk | grain | pod/oil)
           ▲   θ_field = θ_crop,prior + Δθ(z, site, variety, ratoon#)
           │
   [Θ] crop parameter block:
         θ_crop,prior ~ N(μ_c, Σ_c) from the Part 1 table (unit-harmonised),
         c = crop descriptor (C3/C4, photo/vernal flags, flooded flag, organ type, cardinal temps) → FiLM / hypernetwork
         Δθ from a small parameter network (Solow 2026 pattern), shrunk toward the prior
           │
   [R] learnable residual  r_t = g(z_t, states, c), penalised (‖r‖ small, zero-mean on calibration set)
           │
   outputs: states, yield/biomass, AND the innovation ε_t = obs − (physics + residual)
           → anomaly score for the thesis's stress task
```

Design rules, each tied to evidence:
1. **Crop identity as a continuous descriptor, not a one-hot or learned ID.** PhenoYieldNet's per-species bank cannot reach an unseen crop. TIML's metadata→FiLM works in few-shot. Building the descriptor from *physiological attributes* (C4 flag, photoperiod/vernalisation flags, flooded flag, organ type, cardinal temperatures) gives an unseen crop a sensible starting point.
2. **Phenology on a crop-specific physiological clock (DVS), not calendar time or a fixed 36×15-day grid.** Evidence: TimeMatch's temporal-shift result, WOFOST's DVS design, and wheat/canola vernalisation. This directly replaces the current sugarcane-specific cycle bins in the thesis.
3. **Priors with units, then learned deviations.** Initialise from the Part 1 table, and let Δθ be learned with shrinkage. Christina 2025 suggests fixing RUE_MAX per species and putting variety/ratoon effects elsewhere.
4. **A crop-specific organ/event module is unavoidable** (ratoon reset and stalk partitioning for sugarcane, SAFY-Sugar; pods and oil for canola; flood phase for rice). Keep these as switchable sub-modules under a shared core, as PMF does.
5. **Pretrain the core on simulations, fine-tune on observations** (NeuralCrop, KGML-ag, von Bloh 2024). Generate synthetic trajectories with PCSE-WOFOST/AquaCrop for all four crops over Khuzestan weather, **including hot tails**. Von Bloh found the hot tails carry most of the benefit.
6. **The residual must stay small and auditable.** A large residual means the physics is wrong for that crop. Report ‖r‖ per crop as a diagnostic.
7. **Frugality.** For a laptop, use a Presto-size encoder, a daily LUE core in PyTorch (torchcrop/diffWOFOST as reference implementations), and field-level rather than pixel-level training first.

### 4.2 How to evaluate transfer (protocol)
1. **Splits:** (a) leave-one-crop-out (train sugarcane+wheat+rice, test canola, and so on); (b) leave-one-region/estate-out; (c) leave-one-year-out (hot or dry years held out); (d) for sugarcane, leave-one-ratoon-class-out.
2. **Label budgets on the target crop:** 0 (priors only, zero-shot), 1, 5, 10, 25, 100 % of fields. Plot learning curves against a per-crop model trained from scratch, which is the bar to beat. This matches the 2026-11-25 regional-SSL framing already in the project.
3. **Metrics beyond RMSE:**
   - phenology-date error in days (flowering for canola via NDYI; transplanting/heading for rice via S1; harvest for cane);
   - state errors (LAI/CC, ETa vs METRIC);
   - yield/biomass rRMSE where labels exist;
   - **parameter plausibility:** inferred RUE, Tbase and k should fall inside the literature ranges; out-of-range values flag a misfit;
   - residual share ‖r‖/‖total‖;
   - calibration of uncertainty (coverage of 90 % intervals);
   - **for the stress output,** detection at fixed false-alarm rate per crop. Canola flowering and rice flooding must *not* be flagged.
4. **Negative transfer check:** report per-crop deltas vs the single-crop model. PhenoYieldNet's winter-wheat drop shows a shared model can hurt the long-cycle or minority crop.
5. **Synthetic sanity test first:** simulate all four crops with known parameters and check that the hybrid recovers θ (identifiability). This addresses the "not identifiable as written" finding from the earlier PINN review.
6. **External benchmark for wheat:** CY-Bench, to show the generic model is not only tuned to Khuzestan.

### 4.3 What could not be established
- A fetched field RUE for wheat (only Sinclair's upper limit).
- Canola HI from a primary source.
- Any Khuzestan multi-crop transfer study. None was found, but the search covered English sources plus a few Persian journals only.
- PhenoYieldNet, TIML and NeuralCrop are 2025–26 preprints or workshop papers. Results are as reported by the authors and were not independently replicated.
