# Hybrid / physics-guided / differentiable crop models with many outputs from one shared state
Literature review, 2018–2026 (weighted to 2023–2026). Compiled 2026-12-08 for the Khuzestan sugarcane MSc thesis.

**How sure each entry is** (label on every paper):
- **[F]** I opened the full text or the full landing page and took the facts from it.
- **[A]** I read the full abstract (arXiv page, publisher page, or OpenAlex API) but not the body.
- **[M]** I confirmed only the metadata (title, venue, year, DOI) through OpenAlex or Semantic Scholar. ScienceDirect blocked me, so I give no numbers from the body. Read these yourself before citing any result.

No citation here is invented. Anything I could not confirm is labelled.

---

## Part 1 — Key papers

### 1. KGML-ag (the original framework) [F]
- **Citation:** Liu, L., Xu, S., Tang, J., Guan, K., Griffis, T.J., …, Kumar, V., Jin, Z. (2022). KGML-ag: a modeling framework of knowledge-guided machine learning to simulate agroecosystems: a case study of estimating N2O emission using data from mesocosm experiments. *Geoscientific Model Development* 15, 2839–2858. https://doi.org/10.5194/gmd-15-2839-2022 (page: https://gmd.copernicus.org/articles/15/2839/2022/)
- **Architecture:** Hierarchical GRU stack (2-layer, 64 units per module) built to follow the causal chain of the *ecosys* model. An IMV module first predicts intermediate variables (soil CO2 flux, NO3−, NH4+, VWC) from weather, N rate, soil and crop properties, and the IMV *initial values*. An N2O module then takes those predictions as inputs. The model is pre-trained on about 4.3 M *ecosys* synthetic samples (99 counties × 18 yr × 20 N rates) and fine-tuned on mesocosm data. During fine-tuning the modules are frozen and trained one at a time.
- **Outputs:** Daily N2O plus the 4 intermediate variables (multi-task loss).
- **Data / scale:** Synthetic US Midwest county simulations plus 6 mesocosm chambers (2016–18). Point / mesocosm scale.
- **Result:** Leave-one-chamber-out N2O r² 0.81, RMSE 3.6 mg N m⁻² d⁻¹, against r² 0.78 for a non-pre-trained GRU. It also beats pure ML on slope and curvature (dynamics). The variant with *separate* per-IMV modules (KGML-ag2) fit the IMVs better, but did worse on N2O dynamics and overfit, losing knowledge from pre-training.
- **Limitations (authors):** Weak on threshold and boundary transitions, because a GRU models continuous change while the process model uses if/else logic. Mass balance is not enforced. Fine-tuning data were small.
- **Lesson for the thesis:** A *shared* hierarchical state with a multi-task loss beat separate per-output modules.

### 2. KGML-ag-Carbon [A, plus one excerpt]
- **Citation:** Liu, L., Zhou, W., Guan, K., Peng, B., Xu, S., Tang, J., Zhu, Q., Till, J., …, Kumar, V., Jin, Z. (2024). Knowledge-guided machine learning can improve carbon cycle quantification in agroecosystems. *Nature Communications* 15, 357. https://doi.org/10.1038/s41467-023-43860-5
- **Architecture:** Five sub-modules. A GRU_Basis feeds GRU_Ra, GRU_Rh and GRU_NEE, plus an attention module for yield. It is pre-trained on *ecosys* simulations, then fine-tuned with flux-tower and county-yield data, using remote sensing inputs.
- **Outputs:** Daily Ra, Rh, NEE, crop yield and SOC change, all from one shared basis state.
- **Scale:** US Corn Belt, run at high resolution.
- **Result:** The abstract says KGML beats process-based and black-box ML, and resolves 86% more spatial detail in SOC change. The following numbers come from a search excerpt of the nature.com page; I could not open the body: after fine-tuning, yield R² 0.91 (corn) / 0.88 (soybean) on 210 test counties, and daily Reco / NEE R² 0.94 / 0.96 at 11 EC sites.
- **Limitations:** Depends on a heavy process model for pre-training and on dense flux supervision.

### 3. KGML-DA [F: abstract from the author manuscript PDF]
- **Citation:** Yang, Q., Liu, L., Zhou, J., Ghosh, R., Peng, B., Guan, K., Tang, J., Zhou, W., Kumar, V., Jin, Z. (2023). A flexible and efficient knowledge-guided machine learning data assimilation (KGML-DA) framework for agroecosystem prediction in the US Midwest. *Remote Sensing of Environment* 299, 113880. https://doi.org/10.1016/j.rse.2023.113880 (manuscript: https://par.nsf.gov/servlets/purl/10481179; code: https://github.com/DigitalAgUMN/KGML-DA)
- **Architecture:** A hierarchical GRU surrogate of *ecosys* with a causal chain (GPP → Reco, NEE, biomass, LAI, yield). It is combined with a tensorised EnKF (in-season state updates) and parallel PSO (parameter calibration).
- **Outputs:** GPP, Reco, NEE, biomass, LAI, yield.
- **Data:** Satellite GPP, ET and LAI products, plus surveyed yields. Validated at 3 flux sites, 627 counties, and 30 m pixels (Champaign County, IL).
- **Result:** Correcting the upstream GPP reduced downstream RMSE by 9.2–30.5% (corn) and 4.8–24.6% (soybean). Regional yield error fell 26.5% (corn) and 36.2% (soybean). It runs more than 7000× faster than the process model on HPC.
- **Limitations:** The surrogate inherits *ecosys* structural bias. It used a GPU, and the speed claims refer to GPU tensor operations.
- **Lesson:** With a causal hierarchy, assimilating *one* upstream observation constrains *all* downstream outputs.

### 4. KGML-SM (soil moisture as intermediate variable) [A]
- **Citation:** Wang, X., Xu, Y., Huang, J., Yang, Z., Huang, Y., Bindlish, R., Zhang, Z. (2025). Knowledge-guided machine learning for county-level corn yield prediction under drought. arXiv:2503.16328 (v3, Oct 2025). https://arxiv.org/abs/2503.16328
- **Architecture:** KGML with soil moisture as an explicit intermediate variable between weather and yield. It is pre-trained on an APSIM field-level dataset, applied to MODIS and SMAP county data, and uses a drought-aware loss that penalises over-prediction in dry areas.
- **Outputs:** Soil moisture (intermediate) and yield. Errors can be traced back to the soil-moisture estimate.
- **Scale:** 12 US Corn Belt states, more than 800 counties, 2019–2023.
- **Result:** Beats traditional ML, per the abstract; I could not confirm a headline number from the abstract. **Limitations:** County scale, and the asymmetric loss needs yield labels.

### 5. DMC-MTL — NN predicts daily parameters of a differentiable biophysical model [F]
- **Citation:** Solow, W., Pesantez-Cabrera, P., Keller, M., Khot, L., Saisubramanian, S., Fern, A. (2026). A Hybrid Modeling Framework for Crop Prediction Tasks via Dynamic Parameter Calibration and Multi-Task Learning. *Proc. IJCAI-26*, 7428–7436. https://doi.org/10.24963/ijcai.2026/826 (also arXiv:2603.15411)
- **Architecture:** A multi-task GRU takes daily weather plus a cultivar embedding and outputs a *daily parameter vector* ωₜ (tanh, rescaled to physical bounds) for a differentiable GDD phenology or Ferguson cold-hardiness model. The process model produces the state. An "Error Encoding Network" adds in-season corrections from sparse observations. The arXiv version also applies it to a PyTorch WOFOST for wheat yield.
- **Outputs:** Phenological stages and cold hardiness (yield in the WOFOST variant).
- **Data / scale:** 32 grape cultivars, 1988–2025, station weather. Site scale.
- **Result:** Phenology RMSE 7.63 days against 18.58 for the deployed model and 12.21 for gradient-descent-calibrated parameters. It also beat Deep-MTL (8.16), PINN (8.61) and a residual hybrid (15.01). **On unseen climates (synthetic VT/CA/OR) it degraded far less than Deep-MTL or the PINN** (e.g., VT phenology 8.8 days vs 96.2 and 60.5). It is deployed on AgWeatherNet.
- **Limitations:** Simple process models, needs labelled stages, no uncertainty quantification yet.
- **Lesson:** Of the hybrids tested, predicting the *parameters* of a process model was the most robust out of distribution.

### 6. NeuralCrop — differentiable hybrid global gridded crop model [A]
- **Citation:** Lin, Y., Bathiany, S., Badri, M., Gelbrecht, M., Hess, P., Groenke, B., Heinke, J., Müller, C., Boers, N. (2025, v3 2026). NeuralCrop: Combining physics and machine learning for improved crop modelling. arXiv:2512.20177. https://arxiv.org/abs/2512.20177
- **Architecture:** A differentiable re-implementation of LPJmL with ML components embedded. It is first trained to emulate the full process model, then fine-tuned on flux-tower observations of physiological variables.
- **Outputs:** Daily carbon and water fluxes (GPP/ET-type), plus yield, from one model state.
- **Scale:** Global grid, validated for European wheat and US maize.
- **Result:** Mean normalised RMSE of daily carbon and water fluxes fell 32.6–45.2%. Yield-anomaly correlation improved over 71.4% (EU wheat) and 84.0% (US maize) of the cultivated area, even though yield was *not* a training target. It is better under extreme drought, and about 100× faster than CPU LPJmL, mainly thanks to the GPU.
- **Limitations:** Coarse grid, flux-site supervision, GPU-oriented.
- **Lesson:** Supervising the *physiological* states improved a *downstream* output nobody trained on, which is the multi-output argument in its strongest form.

### 7. diffWOFOST — differentiable WOFOST in PyTorch [F: software record and docs]
- **Citation:** Athanasiadis, I.N., Alidoost, F., Nattino, F., Ciarella, S., Kallenberg, M.G.J., van Bree, R.J., de Wit, A.J.W. (2025–2026). *diffwofost: A differentiable implementation of the WOFOST crop growth model* (software, v0.5.0, 29 May 2026). Zenodo. https://doi.org/10.5281/zenodo.17474960 (v0.5.0: https://doi.org/10.5281/zenodo.20440130; code: https://github.com/WUR-AI/diffWOFOST; docs: https://wur-ai.github.io/diffWOFOST)
- **What it is:** Each WOFOST/PCSE element is a torch module, so the whole simulation is end-to-end differentiable. v0.5.0 adds hybrid-modelling examples and a differentiable `WaterbalanceFD` (supports `wofost_72_WLP_CWB`). The docs include a variational data assimilation notebook and parameter optimisation for TDWI and SPAN against LAI.
- **Outputs:** The usual WOFOST states (DVS, LAI, biomass pools, soil water, yield).
- **Limitations:** Software, not a validated study. There are no sugarcane parameters (WOFOST is not set up for a ratoon crop out of the box). Switch parameters (e.g., IDSL) are not differentiable, and the docs note some zero gradients (∂DVS/∂TEFFMX = 0).

### 8. torchcrop — differentiable LINTUL-5 [F: repository README]
- **Citation:** geonextgis (2026). *torchcrop: A PyTorch-native library for hybrid crop modeling* (MIT; PyPI v1.1.1). https://github.com/geonextgis/torchcrop
- **What it is:** Daily forward-Euler LINTUL-5 covering phenology, radiation interception, photosynthesis, partitioning, leaf/stem/root, water balance and NPK, with water-limited and NPK-limited modes and optional automatic irrigation. It is batch-first. It ships `CalibrationManager` (bounded parameters), plus `NeuralResidual`, `LearnedStressFactor` and `ParameterNet` hooks at named slots in the process chain, and sigmoid-smoothed stage switches.
- **Relevance:** The closest off-the-shelf template for "process model + learnable stress factor + parameter net" on CPU.
- **Limitations:** No peer-reviewed validation. The 23 presets do not include sugarcane. The hybrid example notebook was still marked "in progress".

### 9. Physics-guided deep learning for crop yield estimation [F: full text, from the copy in the repo's papers folder]
- **Citation:** Cao, B., Yu, L., Zhong, L., Qiao, S., Tan, S., Huang, X., Wang, H. (2026). Physics-guided deep learning for crop yield estimation. *European Journal of Agronomy* 172, 127850. https://doi.org/10.1016/j.eja.2025.127850 (file read: `repos/PINN/Papers/text/cao-2026-physics-guided-deep-learning-crop-yield.txt`)
- **Architecture:** End-to-end hybrid. Physics is built in three ways: (1) *physical processes as network layers*, an optimality/LUE-based GPP model driven by PAR, FPAR and climate; (2) a *carbon-mass-balance physical loss* that constrains LAI; (3) prior knowledge built into the network. The data-driven side is CNN + LSTM working on weekly steps.
- **Outputs:** GPP, LAI (constrained) and yield.
- **Data / scale:** Remote sensing plus climate. County wheat yields across China's main wheat regions, 2000–2019.
- **Result:** Maximum NRMSE below 25% across tests. In leave-one-out (province or year) tests, average RMSE fell by up to 15% against conventional models.
- **Limitations (authors):** Omitted variables, incomplete crop physics, and dependence on the chosen architecture.

### 10. AgriPINN — process-informed NN for biomass under water stress [A]
- **Citation:** Shi, Y., Han, L., Zhang, X., Sobeih, T., Gaiser, T., Thuy, N.H., Behrend, D., Srivastava, A.K., Halder, K., Ewert, F. (2026). AgriPINN: A Process-Informed Neural Network for Interpretable and Scalable Crop Biomass Prediction Under Water Stress. arXiv:2601.16045. https://arxiv.org/abs/2601.16045
- **Architecture:** A deep spatio-temporal backbone with the LINTUL5 biomass ODE added as a differentiable residual penalty (Tikhonov-style).
- **Outputs:** AGB, plus *unsupervised* latent LAI, absorbed PAR, RUE and water-stress factor.
- **Data / scale:** Pre-trained on 60 years × 397 German regions, fine-tuned on 3 years of irrigation-treatment field trials.
- **Result:** Up to 43% lower RMSE than ConvLSTM-ViT, SLTF, CNN-Transformer and LINTUL5.
- **Limitations:** Supervised on biomass. Whether the recovered latent stress is identifiable is not shown in the abstract.

### 11. PINN for crop yield loss under water scarcity [A]
- **Citation:** Miranda, M., Charfuelan, M., Dengel, A. (2024). Exploring Physics-Informed Neural Networks for Crop Yield Loss Forecasting. NeurIPS 2024 Workshop on Tackling Climate Change with ML; arXiv:2501.00502. https://arxiv.org/abs/2501.00502
- **Architecture:** Per-pixel estimation of water use and crop sensitivity to water scarcity. Yield loss is computed by sequentially solving the FAO yield-response-to-water equation inside the loss.
- **Outputs:** Water use, sensitivity coefficient, yield loss.
- **Data:** Sentinel-2, climate, simulated water use, pixel-level yield. **Result:** R² up to 0.77, matching or beating RNNs and Transformers. **Limitations:** Needs pixel yield labels. Workshop paper.

### 12. DifferLand — learning the water-stress function inside a differentiable land model [A]
- **Citation:** Fang, J., Gentine, P. (2024). Exploring Optimal Complexity for Water Stress Representation in Terrestrial Carbon Models: A Hybrid-Machine Learning Model Approach. *Journal of Advances in Modeling Earth Systems* 16(12), e2024MS004308. https://doi.org/10.1029/2024MS004308
- **Architecture:** A differentiable carbon model whose unknown soil-water limitation function is replaced by NNs. The NN and the physical parameters are calibrated jointly by automatic differentiation.
- **Outputs:** ET, GPP, Reco, LAI (multi-output fitting) from one state.
- **Data / scale:** 16 FLUXNET sites, daily.
- **Result:** A *univariate* NN stress function was enough at monthly scale, and the learned stress curve converged to a piecewise-linear shape that saturates at high water. Richer interactions fit finer time scales better but risked overfitting and equifinality.
- **Lesson:** Keep the learned stress component small. This directly supports an FAO-56-style Ks with learnable breakpoints.

### 13. WOFOST-EW — WOFOST with DL-learned extreme-weather effects [A]
- **Citation:** Zheng, J., Yu, L., Du, Z., Xiao, L., Huang, X. (2025). Modeling wheat development under extreme weather with WOFOST-EW v1. *Geoscientific Model Development* 18, 8379–8400. https://doi.org/10.5194/gmd-18-8379-2025
- **Architecture:** WOFOST plus extreme-weather indices, with a deep learning component that corrects process responses under extremes.
- **Outputs:** Phenology (heading, maturity) and yield.
- **Data:** Agrometeorological stations, North China Plain.
- **Result:** RRMSE for heading 4.61 → 3.73% and maturity 4.74 → 3.98%. Yield R² 0.67 → 0.76, and in extreme years 0.61–0.71 → 0.80–0.86.
- **Limitations:** Station scale, no satellite assimilation.

### 14. SAFY-Sugar (sugarcane) [A]
- **Citation:** Xu, J., Du, X., Dong, T., Li, Q., Zhang, Y., Wang, H., Liu, M., Zhu, J., Yang, J. (2025). Estimation of sugarcane biomass from Sentinel-2 leaf area index using an improved SAFY model (SAFY-Sugar). *International Journal of Applied Earth Observation and Geoinformation* 140, 104570. https://doi.org/10.1016/j.jag.2025.104570 (open access)
- **Architecture:** SAFY (light-use-efficiency, daily) plus a temperature-driven module that partitions daily above-ground biomass into stalk biomass. Sentinel-2 LAI (semi-empirical inversion, calibrated to GLASS) is assimilated by parameter optimisation.
- **Outputs:** LAI trajectory, AGB, stalk biomass, yield.
- **Scale:** Field, then region (Chongzuo, Guangxi, 2020–21).
- **Result:** S2-LAI RMSE 0.50. Stalk biomass R² 0.94 / nRMSE 26.1% (vs SAFY 0.92 / 32.7%). With a pre-optimised stalk module, R² 0.98 / nRMSE 14.3%. Regional yield nRMSE 6.6% against statistics.
- **Limitations:** No water balance (SAFY is not water-limited), and it depends on LAI retrieval.
- **Relevance:** **The most directly reusable sugarcane process core for a CPU thesis.**

### 15. APSIM-Sugarcane + RS + ML hybrid (sugarcane) [F]
- **Citation:** Grubert, D.A. da V., Orsi, B., Gonçalves, I.Z., Pilau, F.G. (2026). Hybrid framework for sugarcane yield forecasting using machine learning, remote sensing, and process-based crop modeling. *Revista Brasileira de Engenharia Agrícola e Ambiental* 30(6), e294041. https://doi.org/10.1590/1807-1929/agriambi.v30n6e294041
- **Architecture:** Loose coupling. APSIM-Sugarcane 7.10 is run at 3,838 field centroids, with planting and harvest dates from NDVI minima, ERA5-Land temperature and radiation, CHIRPS rain and Embrapa soils. Its simulated variables (biomass, LAI, ET, water deficit, stage GDD and others), MODIS VIs and weather are fed to 16 ML regressors (best: kNN).
- **Outputs:** Municipal yield (APSIM supplies intermediate states as features).
- **Scale:** 10 municipalities in São Paulo, 2010–2020.
- **Result:** On the 2019–20 test set, kNN MAE 3.26 and RMSE 4.48 t ha⁻¹, R² 0.67. APSIM features cut RMSE by 7.7–26.9%, and R² fell from 0.67 to 0.52 without them. MODIS VIs contributed little (500 m mixed pixels).
- **Limitations:** Rainfed setup, municipal labels, no assimilation, a single centroid per field.
- **Note:** It also confirms that ERA5-Land is a usable APSIM driver for temperature and radiation.

### 16. Forecasting LAI trajectories from EO + weather (seq2seq) [A]
- **Citation:** Senti, D., Turkoglu, M.O., Volpi, M., Aasen, H. (2026). Learning to Forecast Crop Growth from Earth Observation Data. arXiv:2608.14281. https://arxiv.org/abs/2608.14281
- **Architecture:** A seq2seq encoder (sparse S2 LAI + meteo, giving a latent crop state) and a decoder (meteo, giving a daily LAI forecast). A lightweight *unimodal shape regulariser* stops implausible oscillation between sparse cloud-free observations.
- **Scale:** More than 20 M pixel-level LAI series, all of Switzerland, winter wheat. **Result:** R² above 0.8 across years, beating classical ML.
- **Limitations:** Single output (LAI), no explicit physics beyond the shape prior.
- **Relevance:** The shape-prior trick is cheap and useful for sparse HLS series.

### 17. Probabilistic APSIM emulator with 13 outputs [A]
- **Citation:** Saadati, M., Panelo, J., Visentini, G., Sarkar, S., Messina, C., et al. (2026). Uncertainty-aware neural emulation reveals climate-resilient maize traits at scale. arXiv:2605.22848. https://arxiv.org/abs/2605.22848
- **Architecture:** A neural emulator trained on about 2 M APSIM runs, with SWAG-type calibrated uncertainty and a convolutional generative weather model.
- **Outputs:** 13 maize growth outputs from one network.
- **Result:** The abstract says "high fidelity". A search excerpt of the HTML version gave R² about 0.93–0.944; I did not open the body.
- **Limitations:** It is an emulator, so it has no observation assimilation, and it is for maize.

### 18. Hybrid DL evapotranspiration under soil salinity [A]
- **Citation:** Rong, Y., Wang, W., Wu, P., Wang, P., Zhang, C., Wang, C., Huo, Z. (2024). A Novel Hybrid Deep Learning Framework for Evaluating Field Evapotranspiration Considering the Impact of Soil Salinity. *Water Resources Research* 60(9), e2023WR036809. https://doi.org/10.1029/2023WR036809
- **Architecture:** A DL model constrained by Penman–Monteith or Shuttleworth–Wallace, with a salinity-induced stomatal-stress mechanism.
- **Outputs:** ET, plus an implicit stress response.
- **Result:** Similar accuracy to pure DL in training, but pure DL showed large biases on independent tests under salt stress, which the hybrid reduced.
- **Relevance:** Khuzestan fields face both salinity and water stress. This supports a physically structured ET/stress head over a free one.

### Shorter entries (also relevant)
- **Van Bree, Marcos, Athanasiadis (2025)**, Hybrid Phenology Modeling for Predicting Temperature Effects on Tree Dormancy, *AAAI-25* 39(27), 28458–28466. https://doi.org/10.1609/aaai.v39i27.35068 [A]. A NN replaces the temperature-response function inside a phenology model (process replacement). It generalises to new sites without recalibration.
- **Metzger, Türkoglu, D'Aronco, Wegner, Schindler (2021/22)**, Crop Classification Under Varying Cloud Cover With Neural ODEs, *IEEE TGRS* 60. https://doi.org/10.1109/TGRS.2021.3101965 [A]. An ODE-RNN: a GRU update at each observation, with a neural ODE carrying the hidden state across irregular cloud gaps. It is the standard pattern for an irregular HLS/S1 time axis.
- **Vlachopoulos et al. (2026)**, Deep-learning surrogate crop modelling for scalable seasonal-to-climate crop-risk assessment (SECSF), arXiv:2602.20928 [A]. Emulates ECroPS (maize, barley) from Tmin, Tmax and precipitation only. Reproduces daily growth and harvest timing about 10⁴× faster. Used for "Areas of Concern" crop-stress risk.
- **Zhou, Wang, Liu, Tang (2024)**, An EnKF-LSTM Assimilation Algorithm for Crop Growth Model, *IEEE Trans. AgriFood Electronics*, https://doi.org/10.1109/TAFE.2024.3379245; arXiv:2403.03406 [A]. An LSTM inside an EnKF loop, using farm sensor data. Shows the method works; no satellite data.
- **Zheng, J., Zhang, S. (2026)**, Machine learning-enhanced 4DVar assimilation for winter wheat yield estimation, *Agricultural Systems*, https://doi.org/10.1016/j.agsy.2026.104939 [M]. Per the publisher highlights (not opened): RF, XGB or LSTM estimate the error covariance dynamically inside a WOFOST 4DVar, compared with EnKF, 4DVar and open loop on yield, LAI and phenology.
- **Ou, J., Chen, F., …, Feng, P. (2025)**, A continuous learning framework based on physics-guided deep learning for crop phenology simulation (AGLPF), *Agric. For. Meteorol.* 368, 110562. https://doi.org/10.1016/j.agrformet.2025.110562 [M]. Per the highlights: pre-trained on APSIM maize phenology, then improved yearly with observations.
- **Sugarcane DA, all [M]**, i.e. metadata confirmed, body not opened:
  - Fattori Junior, I.M., Vianna, M.S., Marin, F.R. (2022), Assimilating leaf area index data into a sugarcane process-based crop model for improving yield estimation, *Eur. J. Agron.* 136, 126501, https://doi.org/10.1016/j.eja.2022.126501. DSSAT/SAMUCA, 15 Brazilian experiments; LAI DA improved stalk fresh yield.
  - Fattori, I.M., Marin, F.R. (2023), Assessing the influence of crop model structure on the performance of data assimilation for sugarcane, *Comput. Electron. Agric.* 209, 107848, https://doi.org/10.1016/j.compag.2023.107848. DSSAT/SAMUCA vs WOFOST with Landsat LAI EnKF; a mismatch between Landsat LAI and model LAI limited the gains.
  - Rosa, J.M., Fattori, I.M., de Melo, M.L.A., Marin, F.R. (2026), Remote Sensing–driven ensemble smoother assimilation of LAI for regional sugarcane yield estimation, *RSASE* 41, 101952, https://doi.org/10.1016/j.rsase.2026.101952. More than 167k Landsat LAI observations, ES into DSSAT/SAMUCA, 22 Brazilian TEDs.
  - Yu, D., Zha, Y., Shi, L., Ye, H., Zhang, Y. (2021), Improving sugarcane growth simulations by integrating multi-source observations into a crop model, *Eur. J. Agron.* 132, 126410, https://doi.org/10.1016/j.eja.2021.126410. Plant height, LAI and soil moisture in SWAP-type DA; asks which variable carries the most information.
- **Review:** Aderele, M.O., Srivastava, A.K., Butterbach-Bahl, K., Rahimi, J. (2025), Integrating machine learning with agroecosystem modelling: Current state and future challenges, *Eur. J. Agron.* 168, 127610, https://doi.org/10.1016/j.eja.2025.127610 [A]. A PRISMA review of ML integration types: replacement, hybrid, meta-modelling.

**Gaps:** I found **no** peer-reviewed differentiable or neural hybrid of Canegro or Mosicas. I also found no torch or differentiable sugarcane model, no DSSAT/STICS/AquaCrop emulator coupled to satellites for sugarcane, and no study producing pixel×date stress maps for sugarcane from a hybrid model. The sugarcane hybrid literature is still either "crop-model outputs as ML features" (Grubert 2026; Pagani et al. 2017, cited there) or "classical DA into a process model" (SAFY-Sugar; the DSSAT/SAMUCA line). A 2026 USP thesis, "Farm-scale sugarcane yield estimation through data assimilation and hybrid crop modeling" (https://doi.org/10.11606/t.11.2026.tde-18092026-161738), and an SSRN preprint, "Hybrid process-based and machine-learning models for commercial sugarcane yield estimation under input uncertainty" (https://doi.org/10.2139/ssrn.7155069), exist. I could not open either; they look like the closest prior work and are worth getting.

---

## Part 2 — Synthesis: which patterns give many outputs from one core

| Pattern | Examples | What the shared state is | How the outputs arise | Needs labels? | Out-of-distribution behaviour |
|---|---|---|---|---|---|
| **A. Black-box shared latent + task heads** | Senti 2026; multi-task yield nets | Learned latent vector | One head per task | Yes, per head | Weak (DMC-MTL Table 3: Deep-MTL/PINN error grows 5–15× off-site) |
| **B. Causal hierarchical surrogate (KGML)** | KGML-ag, KGML-ag-Carbon, KGML-SM, KGML-DA | Explicit intermediate variables, learned by GRU | Downstream modules read upstream predictions | Process-model simulations for pre-training, then sparse real labels | Better than A; inherits process-model bias |
| **C. Differentiable process model with learnable parameters or sub-functions** | DMC-MTL, NeuralCrop, DifferLand, diffWOFOST, torchcrop, WOFOST-EW, Van Bree 2025, Cao 2025 | The physical states themselves (DVS, LAI, biomass, soil water) | Every state is an output "for free"; NN only sets parameters or replaces one process | Few; can be fit to observations of *any* state | Best of those tested (DMC-MTL; NeuralCrop improved yield without yield training) |
| **D. Soft physics loss (PINN-style)** | AgriPINN, Miranda 2024, Senti shape prior | Network output plus latents pushed toward an ODE | Latent physiology recovered "without supervision" | Yes, a main target | Mixed; latents may not be identifiable |
| **E. Emulator + DA** | KGML-DA, APSIM-13-output emulator, SECSF, ML-4DVar, EnKF-LSTM | Emulator hidden state | Emulator heads; DA corrects the state | Simulations | Limited to the emulator's training envelope |
| **F. Classical DA into a simple process model** | SAFY-Sugar, DSSAT/SAMUCA ES and EnKF | Physical states | Model states after assimilation | Few or none (only for validation) | Bounded by model structure |

**Findings that matter for the thesis:**
1. **Physical states as the shared core (C or F) is the only pattern that gives meaningful extra outputs without labels for them.** NeuralCrop improved yield without training on yield. In KGML-DA, correcting GPP improved LAI, biomass and yield.
2. **Predicting parameters beats residuals and soft PINN losses out of distribution** (DMC-MTL, measured head to head). Residual hybrids were the worst in that comparison.
3. **Keep the learned stress function low-dimensional** (DifferLand: a univariate piecewise-linear curve was best; richer versions brought equifinality). In KGML-ag, separate per-output modules overfit.
4. **Hierarchy plus assimilation of upstream variables** (KGML-DA) is the cheapest way to make one observation type (LAI from optical, or S1 backscatter) constrain ET, stress and biomass.
5. **Sugarcane-specific:** SAFY-Sugar gives a validated LUE + stalk-partitioning core. APSIM/DSSAT are too heavy to differentiate on a CPU, and none has a torch port.

---

## Part 3 — Recommended design for a CPU-only MSc (Khuzestan sugarcane: 32 fields, HLS L30/S30 + Sentinel-1 + ERA5-Land, no labels, main output = pixel×date likely-stress)

**Recommendation: pattern C/F.** Build a *small differentiable sugarcane state-space model* whose physical states are the shared core. Add a bounded parameter network and one learned stress function, and run variational or ensemble assimilation per pixel. Do not build a black-box multi-head network: with no labels, its heads would have nothing to be trained on.

**1. Process core (daily, per pixel, written in PyTorch from scratch or adapted from torchcrop's structure):**
- *Thermal time / phenology:* GDD from ERA5-Land Tmean, with a soft (sigmoid) stage index for ratoon/plant cane. The base temperature and stage sums are *bounded learnable* parameters; take the priors from the sugarcane literature and verify them before fixing.
- *Canopy and biomass:* a SAFY-Sugar-type LUE model. ΔAGB = ELUE · fAPAR(LAI) · PAR · f(T) · **Ks**. Leaf partitioning gives LAI growth, there is a senescence term, and the SAFY-Sugar stalk partition gives stalk biomass.
- *Water:* an FAO-56 single-layer root-zone bucket. ET0 from ERA5-Land (FAO-56 Penman–Monteith), Kcb from LAI, and **Ks from root-zone depletion as a learnable piecewise-linear curve** (the DifferLand lesson). ETa = (Ks·Kcb + Ke)·ET0.
- *Irrigation is the crux.* Your own ERA5-Land checks show it does not represent irrigation: root-zone soil moisture near 0 and summer dewpoint too dry. Model irrigation as a **latent forcing**, either a refill-to-threshold rule with a learnable threshold and interval per field, or a sparse event sequence estimated in assimilation. Without this, Ks will read "stressed" all summer.

**2. Learnable parts (kept small, under 50k parameters):**
- A *parameter net* (DMC-MTL style) that maps a field embedding plus static covariates (and optionally a slow GRU over weather) to bounded per-field/per-pixel parameters: ELUE, SLA/leaf partition, senescence onset, TAW/root depth, irrigation threshold, and the Ks breakpoints. Pool parameters across the 32 fields (hierarchical prior) for identifiability.
- An optional *residual stress* γₜ ∈ [0,1] multiplying growth, with a strong sparsity or shrinkage prior. This captures stress the water model does not explain (for example salinity or pests), but it must not absorb everything.

**3. Observation operators** (these make it a state-space model):
- HLS: a simple semi-empirical LAI↔(NDVI/EVI2/SAVI) inversion, or a small PROSAIL emulator, run inside the loss. Fit reflectance or VIs directly, with an L30/S30 bias term.
- Sentinel-1: a Water Cloud Model for VH and VV σ⁰ as a function of LAI or vegetation water plus soil moisture. This gives cloud-free constraints on both canopy and soil water.
- Use a Senti-style unimodal/shape prior on LAI within a ratoon cycle to stop zig-zagging between sparse dates.

**4. Assimilation / inference (CPU-friendly):**
- *Option A (recommended first):* weak-constraint 4DVar by autodiff over each season and pixel, the variational approach shown in diffWOFOST's DA notebook. Optimise the initial state, per-pixel parameters and the latent irrigation and γ. With about 365 steps and pixels batched, this runs comfortably on a CPU.
- *Option B:* EnKF or an ensemble smoother with about 50 members (as in KGML-DA and the sugarcane ES studies). This gives uncertainty directly.

**5. Main output, pixel × date "likely stress":**
- Define stress physically as **P(Ks,t < τ  OR  γₜ < τ′ | observations)**, from the ensemble or a Laplace/posterior approximation. Report it together with the *innovation* (observed minus predicted reflectance or σ⁰), which serves as an "unexplained anomaly" channel. This keeps "anomaly ≠ stress" explicit, as your thesis requires.
- Secondary outputs from the same state, at no extra cost: daily LAI, AGB and stalk biomass, phenological stage, ETa/ET0, root-zone depletion, and estimated irrigation timing.

**6. Validation without labels:**
- *Twin experiments (OSSE):* simulate fields with known injected water deficits or growth cuts, generate synthetic HLS/S1 with realistic gaps and noise, and measure stress-detection AUC-PR and delay. This also tests identifiability, the concern your own design review raised.
- *Independent physics:* compare model ETa/ET0 with your METRIC ETa/CWSI from Landsat thermal. HLS L30 has no thermal bands, so take Landsat Collection-2 ST separately, and keep it out of the assimilation so it stays an independent check.
- *Ablations:* no-S1, no-irrigation-latent, no-γ, fixed vs learned Ks, so you can show each part is needed.
- If mill yield or harvest records turn up later, end-of-cycle stalk biomass becomes a free extra check.

**Why this fits the constraints:** every output is a physical state, so none needs labels. The model has few parameters and runs per pixel on a CPU. It follows the best-supported evidence: parameter-prediction hybrids generalise best, simple stress functions avoid equifinality, and causal states let one observation constrain the rest. It also lines up with what the sugarcane literature has validated, SAFY-Sugar plus LAI assimilation.
