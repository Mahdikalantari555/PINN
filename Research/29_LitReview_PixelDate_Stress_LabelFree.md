# Label-free, pixel × date crop-stress detection from expected-vs-observed trajectories
Literature review + design synthesis (compiled 2026-12-08). English. All DOIs below were resolved against Crossref/OpenAlex metadata on 2026-12-08; abstracts were read from OpenAlex, Semantic Scholar, publisher or repository pages (ScienceDirect itself blocked direct fetches). Quantitative results are quoted from those abstracts unless marked *(secondary)*.

---

## Part A — Core papers (15)

### Theme 1 — Expected-vs-observed trajectories, phenology alignment

**1. Duan, K., Vrieling, A., Schlund, M., Nidumolu, U.B., Ratcliff, C., Collings, S. (2024).** Detection and attribution of cereal yield losses using Sentinel-2 and weather data: A case study in South Australia. *ISPRS J. Photogramm. Remote Sens.* 213, 33–52. https://doi.org/10.1016/j.isprsjprs.2024.05.021 (OA PDF: https://ris.utwente.nl/ws/portalfiles/portal/421909425/1-s2.0-S0924271624002193-main.pdf)
- Method: Sentinel-2 EVI2 re-indexed on thermal time (accumulated GDD); a stress-free reference curve is fitted, then adjusted to each target curve by shape-model fitting; Crop Damage Index (CDI) = deviation of observed from expected EVI2. CDI jumps are matched to extreme-weather indices (heat, frost, moisture) for attribution.
- Outputs: sub-field CDI time series, in-season yield-loss prediction, weather-cause attribution maps.
- Validation: yield data + government crop reports + agronomist knowledge (no pixel stress labels).
- Result: thermal time reduced inter-annual phase shift; yield reduction predicted ~2 months pre-harvest with R² = 0.83 (wheat), 0.91 (barley).
- Limitation: reference curve is empirical (not physically driven by water balance); attribution is correlational; tested on rainfed cereals with a single season per year.
- Relevance: closest published analogue of "expected trajectory given weather, residual = stress". Thermal-time axis plus shape fitting is a strong baseline B1.

**2. Zhao, H., Gao, F., Anderson, M., Cirone, R., Chang, G. (2025).** Improving crop condition monitoring using phenologically aligned vegetation index anomalies – A case study in central Iowa. *Int. J. Appl. Earth Obs. Geoinf.* 139, 104526. https://doi.org/10.1016/j.jag.2025.104526
- Method: HLS 30 m EVI2 anomalies computed on three time axes: DOY, days after emergence (DAE) and AGDD since a within-season remote-sensing emergence date.
- Validation: USDA-NASS weekly crop-condition reports and county yields (2018–2023, droughts and wet years).
- Result: correlations improve with DAE and especially AGDD alignment vs DOY (abstract gives no single headline number).
- Limitation: corn/soy only; the anomaly is statistical, with no weather-driven expectation and no water balance.
- Relevance: for sugarcane, the analogue of "emergence" is the **ratoon start = previous harvest date**, so alignment requires a harvest detector (see Kavats 2020 under Theme 5).

### Theme 2 — ET-deficit / Evaporative Stress Index (thermal)

**3. Yang, Y., Anderson, M.C., Gao, F., Wardlow, B., Hain, C.R., Otkin, J.A., et al. (2018).** Field-scale mapping of evaporative stress indicators of crop yield: An application over Mead, NE, USA. *Remote Sens. Environ.* 210, 387–402. https://doi.org/10.1016/j.rse.2018.02.020
- Method: multi-sensor ET fusion (ALEXI/DisALEXI + STARFM) giving daily 30 m ET. fRET = ET/ETref; ESI = standardized fRET anomaly.
- Validation: field and county maize yields (independent proxy, no stress labels).
- Result: aligning fRET by emergence rather than calendar raised county-yield r² from 0.47 to 0.93 at 30 m (0.28 to 0.80 at 4 km). Peak correlation came ~68 days after emergence (silking).
- Limitation: needs multi-year archive for anomalies; rainfed+irrigated mix; ESI is a z-score, not a physical stress fraction.

**4. Yang, Y., Anderson, M.C., Gao, F., Johnson, D.M., Yang, Y., Sun, L., et al. (2021).** Phenological corrections to a field-scale, ET-based crop stress indicator: An application to yield forecasting across the U.S. Corn Belt. *Remote Sens. Environ.* 257, 112337. https://doi.org/10.1016/j.rse.2021.112337
- Method: 30 m ESI with time axes aligned by calendar, emergence, or GDD.
- Validation: leave-one-out yield regression against NASS county yields, 2010–2017.
- Result: GDD alignment best; ESI-based yield estimates r = 0.79–0.93, %RMSE 5–8%.
- Limitation: county-level validation only; annual crops.
- Supporting: Xue, J., Anderson, M.C., Gao, F., et al. (2022), *Irrig. Sci.* 40, 609–634, https://doi.org/10.1007/s00271-022-00799-7, fuses Landsat, ECOSTRESS and VIIRS TIR to daily 30 m ET, validated against flux towers in Central Valley irrigated crops. Its relevance here is denser thermal sampling than Landsat alone. Goffin et al. (2024) *Remote Sens.* 16, 3174, https://doi.org/10.3390/rs16173174, show that ECOSTRESS ESI is systematically higher in the morning than in the afternoon, so the overpass time must be a covariate when mixing ECOSTRESS dates.

### Theme 3 — Sugarcane water/salinity stress (Khuzestan / Iran first)

**5. Veysi, S., Naseri, A.A., Hamzeh, S., Bartholomeus, H. (2017).** A satellite based crop water stress index for irrigation scheduling in sugarcane fields. *Agric. Water Manage.* 189, 70–86. https://doi.org/10.1016/j.agwat.2017.04.016 (abstract: https://ideas.repec.org/a/eee/agiwat/v189y2017icp70-86.html)
- Site: Khuzestan sugarcane agro-industry. Co-author S. Hamzeh is the thesis advisor.
- Method: 8 Landsat-8 scenes (May–Sep 2015). CWSI by (1) Idso with handheld IRT, (2) Idso with Landsat TIR, (3) a new hot/cold-pixel satellite CWSI that needs no ground data.
- Validation: 320 points in 32 fields (plant, R1–R3 ratoons) with canopy temperature and vegetation water content (VWC), plus recorded irrigation events.
- Result: satellite CWSI vs field CWSI R² = 0.49–0.85, RMSE 0.12–0.29. VWC–CWSI R² = 0.42–0.78; the relationship strengthens with canopy closure and weakens with ratoon age. Stress classes by VWC: high 0.70–0.75, medium 0.75–0.80, low 0.80–0.85.
- Limitation: a single season, 16-day revisit, and the hot/cold-pixel CWSI is scene-relative, so it is not comparable across dates without normalisation.

**6. Zoratipour, E., Veysi, S., Soltani Mohammadi, A., Boroomand Nasab, S., Naseri, A.A. (2025).** Bias correction of satellite based crop water stress index using machine learning methods. *Agric. Water Manage.* 320, 109862. https://doi.org/10.1016/j.agwat.2025.109862
- Method: 24 Landsat 8/9 scenes (Jun–Sep 2023), SW Iran sugarcane. Single-channel LST in GEE; RF/SVM/XGBoost correct LST bias against 18 sensor points (Tc, Tmin/Tmax, RHmin/RHmax); CWSI by Idso.
- Result: RF best. The abstract reports improvements of "R² = 35%, nRMSE = 47%, rMBE = 50%" (wording is ambiguous; read as relative improvements).
- Limitation: few ground points, one season; the LST bias model is site-specific.
- Relevance: the raw Landsat LST → CWSI chain in this exact region is biased. Any thermal proxy used for validation needs this correction, or must be treated as noisy.

**7. Motlagh, A.H., Veysi, S., Soltani Mohammadi, A., Naseri, A.A. (2026).** Derivation of crop yield response factor (Ky) based on satellite data and machine learning methods. *Agric. Water Manage.* 330, 110260. https://doi.org/10.1016/j.agwat.2026.110260
- Method: Landsat 7/8/9 + MODIS fusion in GEE gives daily CWSI for southern-Iran sugarcane (2023). RF corrects LST (RMSE < 1 °C). Ky is derived from CWSI and yield at dekadal, monthly and seasonal scales.
- Validation: 12 field points (canopy temperature + yield).
- Result: CWSI vs field RMSE = 0.05 (nRMSE 11%), dekadal range 0.18–0.71. Seasonal Ky = 1.05 (FAO-66 default 1.2); Ky spatial range 0.2–1.63; peak sensitivity in early July (Ky > 1.82).
- Relevance: gives a **sugarcane-specific, local stress→yield sensitivity** and a sensitive window (early July). Useful for weighting stress-days when validating against yield.

**8. Zoratipour, E., Soltani Mohammadi, A., Veysi, S., Boroomand Nasab, S., Naseri, A.A. (2025).** Comparison Sentinel-2 with Landsat 8/9 to Detect Water Stress in Sugarcane Fields. *Iranian J. Soil Water Res.* 56(5), 1219–1238 (Persian, English extended abstract). https://doi.org/10.22059/ijswr.2025.389356.669872 — page: https://ijswr.ut.ac.ir/article_103184_en.html
- Site: **Amir Kabir Sugarcane Agro-Industry**, the user's study site.
- Method: Landsat 8/9 LST-based CWSI vs Sentinel-2 SWIR moisture stress index (MSI); reference = Idso CWSI from in-field sensors in 4 fields, Jul–Sep.
- Result: thermal R² 0.78–0.92, RMSE 0.08–0.11; S2-MSI R² 0.74–0.89, RMSE 0.14–0.15. Peak stress on 24 July (0.65 thermal / 0.69 SWIR).
- Limitation: only 4 dates × 4 fields.
- Relevance: supports a **cross-sensor consistency check** (thermal CWSI vs SWIR moisture index) at the same site.

**9. Veysi, S., Heidari Motlagh, A., Nasrolahi, A., Safi, A. (2023).** A new approach to estimate daily evapotranspiration, based on Landsat data and FAO56 principles. *Int. J. Remote Sens.* 44, 4727–4752. https://doi.org/10.1080/01431161.2023.2237662
- Site: Amirkabir.
- Method: Landsat-8 single-channel LST validated against IRT; CWSI gives the FAO-56 stress coefficient Ks; SEBAL gives Kc; ETa = Ks·Kc·ET0 daily.
- Result: sugarcane Kc 12% (initial) and 18% (mid) above FAO-56; dekadal/monthly ETa vs WaPOR RMSE 8.7 / 1.93 mm.
- Relevance: a ready-made **physics template (Ks from CWSI inside FAO-56)** for this site. It also shows local Kc differs from FAO tables, so the "expected" trajectory must be calibrated locally.

**10. Gonçalves, I.Z., Ruhoff, A., Laipelt, L., Bispo, R.C., Hernandez, F.B.T., Neale, C.M.U., et al. (2022).** Remote sensing-based evapotranspiration modeling using geeSEBAL for sugarcane irrigation management in Brazil. *Agric. Water Manage.* 274, 107965. https://doi.org/10.1016/j.agwat.2022.107965
- Method: geeSEBAL (Landsat + ERA5-Land, automatic endmembers) gives ETa and Kc, fed into a remote-sensing soil water balance (RS-SWB) to flag stress; two ratoon seasons.
- Validation: eddy covariance.
- Result: daily ETa RMSE 0.46 mm, R² = 0.97. Overestimation under high atmospheric demand; RS-SWB located stress mainly after peak Kc.
- Limitation: one site; EC available.
- Brazil supporting: Pereira et al. (2020), *Aust. J. Crop Sci.* 14, 400–407, https://doi.org/10.21475/ajcs.20.14.03.p1647. Leaf-minus-air temperature from IRT separated water deficit (+7.1 °C) from surplus (−2.2 °C), but Landsat Ts−Ta did **not** reliably follow it (~20% relative error). This is a caution against raw LST−Ta as a proxy.

**11. Hamzeh, S., Naseri, A.A., AlaviPanah, S.K., Bartholomeus, H., Herold, M. (2016).** Assessing the accuracy of hyperspectral and multispectral satellite imagery for categorical and quantitative mapping of salinity stress in sugarcane fields. *Int. J. Appl. Earth Obs. Geoinf.* 52, 412–421. https://doi.org/10.1016/j.jag.2016.06.024 (earlier: Hamzeh et al. 2013, *JAG* 21, 282–290, https://doi.org/10.1016/j.jag.2012.07.002)
- Method: Hyperion vs Landsat indices (incl. Salinity and Water Stress Indices, SWSI) against soil ECe in Khuzestan sugarcane.
- Result *(secondary, via the Vinayaka et al. 2025 review, https://doi.org/10.3389/fagro.2025.1681294; the primary abstract was not accessible)*: Landsat best for categorical salinity classes (84.84% accuracy, κ = 0.77); Hyperion better for continuous estimation. 2013 paper: best validation RMSE ≈ 1.14–1.17 dS/m (SWSI, Vogelmann red-edge).
- Limitation: single-date snapshots; salinity and water stress are spectrally confounded.
- Relevance: the advisor's own salinity work, which motivates treating salinity as a **slow, spatially persistent limitation**, distinct from fast water-deficit episodes.

### Theme 4 — Physics-guided / hybrid models that estimate a growth-limitation factor

**12. Paciolla, N., Corbari, C., et al. (2025).** Salinity stress and water availability inferred from satellite leaf area index assimilated into a water-energy-crop model. *Precision Agriculture* 26, 91. https://doi.org/10.1007/s11119-025-10279-5
- Method: FEST-EWB (energy-water balance) coupled with the SAFY crop model. LST calibrates/validates the water-energy balance; LAI calibrates crop parameters and is assimilated; salinity enters as a stress term.
- Validation: combine-harvester yield-monitor map.
- Result: the assimilation reproduced within-field heterogeneity from water-table depth and salinity, comparable to a model given a measured salinity map (qualitative in abstract).
- Limitation: one maize field; heavy model.
- Relevance: the clearest demonstration that **a stress multiplier can be inferred from residuals between observed LAI and a weather-driven model**, which is exactly "growth-limitation factor estimation".

**13. Fang, J., Gentine, P. (2024).** Exploring Optimal Complexity for Water Stress Representation in Terrestrial Carbon Models: A Hybrid-Machine Learning Model Approach (DifferLand). *J. Adv. Model. Earth Syst.* 16, e2024MS004308. https://doi.org/10.1029/2024MS004308
- Method: a differentiable process model in which the unknown soil-water limitation function is a small neural network, trained jointly with physical parameters on ET, GPP, Reco and LAI at 16 FLUXNET sites.
- Result: a **univariate NN** suffices at the monthly scale. The learned limitation converges to a **piecewise-linear function saturating at high water**, i.e. FAO-56-Ks-like. Richer NN interactions overfit and become equifinal.
- Relevance: strong justification for a *frugal* hybrid. Learn only Ks(depletion) (or a 1-D stress function); do not let a big network absorb the stress signal.

**14. Miranda, M., Charfuelan, M., Valdenegro-Toro, M., Dengel, A. (2025).** Informed Learning for Estimating Drought Stress at Fine-Scale Resolution Enables Accurate Yield Prediction. ECAI 2025; arXiv:2510.18648. https://doi.org/10.48550/arXiv.2510.18648 (code: https://github.com/mmiranda-l/Yield-Loss)
- Method: an NN predicts ETa and the yield-response factor Ky from multispectral imagery + weather; yield is formed through the FAO-33 relation (1 − Y/Ym = Ky(1 − ETa/ETm)) with a physics-informed loss; deep ensemble for uncertainty.
- Validation: fine-scale yield-monitor data (yield is the only label).
- Result: yield R² up to 0.82, above LSTM/Transformer baselines.
- Limitation: still needs yield labels to train; drought stress is a latent variable, not validated directly.
- Relevance: shows how a latent stress fraction can be identified through a physical bottleneck. Pairs naturally with the local Ky from #7.

### Theme 5 — Disentangling management, state-space detection, and label-free validation

**15. Puhm, M., Deutscher, J., Hirschmugl, M., Wimmer, A., Schmitt, U., Schardt, M. (2020).** A Near Real-Time Method for Forest Change Detection Based on a Structural Time Series Model and the Kalman Filter. *Remote Sens.* 12, 3135. https://doi.org/10.3390/rs12193135
- Method: a stochastic structural time-series model (Kalman filter) whose seasonal component adapts to phenology shifts; CUSUM on one-step forecast residuals flags change.
- Validation: stratified random visual-interpretation points.
- Result: OA > 99%; change-class UA 76.8–88.6%, PA 68.2–80.4%; adding a second S2 orbit raised UA by 7.6%.
- Relevance: the reference template for **innovation-based (forecast-residual) detection in a state-space model**, with CUSUM for persistence. Domain is forest, so the crop transfer is untested.

**Management-disentangling and validation-method papers (supporting, all DOI-verified):**
- **Harvest/ratoon resets.** Kavats, O., et al. (2020). Monitoring of Sugarcane Harvest in Brazil Based on Optical and SAR Data. *Remote Sens.* 12, 4080. https://doi.org/10.3390/rs12244080. A sharp, sustained NDVI drop (S2), or S1 coherence low-then-jump, marks harvest. Across 574 parcels (3,745 ha), agreement with visual interpretation was 97% (optical) and 90% (SAR+optical).
- **Irrigation timing from S1 soil moisture.** Le Page, M., et al. (2023). *Remote Sens.* 15, 1449. https://doi.org/10.3390/rs15051449. Skill drops with lower SSM revisit and higher irrigation frequency; a force-restore model gave about +6% F-score. Seasonal irrigation was underestimated by about 20% even in the best cases.
- **Irrigation detection limits (synthetic experiment).** Zappa, L., Schlaffer, S., Brocca, L., Vreugdenhil, M., Nendel, C., Dorigo, W. (2022). *JAG* 113, 102979. https://doi.org/10.1016/j.jag.2022.102979. F-score > 0.8 needs noise-free SSM at ≤ 3-day sampling; random errors cap R < 0.85. **Implication:** at Landsat/S2 revisit, individual irrigations cannot be resolved. Treat irrigation as a latent nuisance input, not a detected event.
- **SAR drought response.** Shorachi, M., Kumar, V., Steele-Dunne, S. (2022). *Remote Sens.* 14, 2435. https://doi.org/10.3390/rs14102435. In the 2018 drought, VV/VH were 1–2 dB lower and the VH/VV-defined season was shorter; irrigation restrictions were visible. Ouaadi, N., et al. (2020). *RSE* 251, 112050. https://doi.org/10.1016/j.rse.2020.112050: σ⁰ tracks surface soil moisture at LAI < 1.5, and coherence and polarisation ratio track canopy. Takeaway: C-band is a confounded but **independent** canopy/soil-moisture channel, useful for cross-sensor consistency rather than as a stress meter.
- **Synthetic injection as a validation surrogate.** Goswami, M., Challu, C., Callot, L., Minorics, L., Kan, A. (2023). Unsupervised Model Selection for Time-series Anomaly Detection. ICLR 2023. arXiv:2210.01078, https://doi.org/10.48550/arXiv.2210.01078. Prediction error, model centrality and performance on injected anomalies each correlate with true F1. Combining them by robust rank aggregation matched selection with partial labels.
- **Simulation tooling.** Dutrieux, L., Viehweger, J. (2024). nrt: operational monitoring of satellite image time-series in Python. *JOSS* 9, 6815. https://doi.org/10.21105/joss.06815. Includes synthetic time-series and break simulation.
- **Independent-proxy caveat.** Holwerda, F., et al. (2025). *J. Hydrol. Reg. Stud.* 62, 102939. https://doi.org/10.1016/j.ejrh.2025.102939. Aligning to green-up improves drought-index↔yield relationships; ALEXI-ESI and NDVI anomaly were best, SPI weakest. Coarse resolution degrades relationships.
- **Sugarcane yield as a block-level proxy (Australia).** Rahman, M.M., Robson, A. (2020). *Remote Sens.* 12, 1313. https://doi.org/10.3390/rs12081313. Peak GNDVI, shifted by ratoon/planting date, regressed on block yield (bin-level R² 0.92–0.99, Bundaberg). This supports ratoon-date alignment and per-block yield as an independent check.
- **Robust reconstruction/anomaly at parcel level.** Mouret, F., et al. (2022). *Comput. Electron. Agric.* 198, 106983. https://doi.org/10.1016/j.compag.2022.106983. Robust GMM with S1 support for imputation (NDVI MAE 0.013–0.019); outlier weighting via isolation forest.

**Gaps found (stated plainly):**
- No peer-reviewed paper was found that does pixel × date stress detection for sugarcane from a weather-driven state-space/physics model and validates it without labels. The Khuzestan literature is CWSI/ET-centred with small ground sets (4–40 points).
- No Khuzestan SAR-based sugarcane *stress* paper was found. Alavi et al. (2024) use S1 for sugarcane **ET** in Khuzestan: *J. Hydrol.* 629, 130605, https://doi.org/10.1016/j.jhydrol.2023.130605 (abstract not retrieved; metadata verified).
- Indian sugarcane water-stress RS papers found were supervised (e.g. DenseResUNet) or conference-level; none met the bar for the core list.

---

## Part B — Synthesis: best-practice design for a pixel × date "likely stressed" output

### B1. What the literature converges on
1. **Time axis matters more than model class.** Every yield-validated study (#1–4, Holwerda 2025, Rahman & Robson 2020) gains strongly from re-indexing to crop-relative time (emergence/ratoon date and thermal time). For sugarcane the clock is *GDD since ratoon start (= previous harvest)*, which makes harvest detection a prerequisite.
2. **Water stress is best observed through ET deficit (thermal), not greenness.** VI residuals lag and confound. fRET/ESI and CWSI respond earlier (#3–9). Locally, raw Landsat LST → CWSI is biased (#6) and Ts−Ta is unreliable (Pereira 2020), so thermal is a noisy *observation*, not ground truth.
3. **Keep the learned part small.** DifferLand (#13) finds that a 1-D, Ks-like piecewise-linear limitation suffices; richer NNs become equifinal. Miranda (#14) and Paciolla (#12) identify latent stress only through a physical bottleneck.
4. **Detection = innovations + persistence** (Kalman forecast residual + CUSUM, #15), not single-date thresholds.
5. **Irrigation events are below what Landsat/S2 revisit can resolve** (Zappa 2022, Le Page 2023). Model irrigation as an unknown input with a prior policy and integrate over it. Do not try to detect it at 8–16-day sampling.

### B2. Recommended model (physics-guided state-space, laptop-scale)
Per pixel (or field-median first, pixel later), daily time step, observations only on acquisition dates.

**Latent states x_t**
- `τ_t`: phenological clock = GDD accumulated since ratoon start. It resets at a detected harvest (detector after Kavats 2020: sustained NDVI/EVI drop + S1 coherence jump where available).
- `C_t`: canopy cover / LAI (or a VI-equivalent), sugarcane-specific logistic-like growth in τ.
- `D_t`: root-zone depletion (FAO-56 bucket; TAW from soil/rooting depth with priors).
- `s_t ∈ (0,1]`: **growth/transpiration limitation factor** (the quantity of interest), decomposed as
  - `Ks(D_t)`: water term, piecewise-linear in D with threshold p·TAW (FAO-56 form, optionally a 1-D learned monotone spline per #13), and
  - `m_t`: slow multiplicative residual limitation (salinity, waterlogging, nutrient; random walk with small variance). It is *not attributed* and is reported as "unexplained limitation" to keep the anomaly ≠ stress boundary.

**Process (weather-driven)**
- dC/dt = r(τ, T)·(1 − C/Cmax)·s_t·C. Here r uses the temperature response, and Cmax and the ratoon-age effect are fitted on the archive (Veysi 2017 shows a ratoon-age dependence).
- ETc = Kc(C)·ET0. Use locally calibrated Kc: #9 shows +12–18% vs FAO-56 at Amirkabir. ETa = Ks·ETc.
- D_{t+1} = D_t + ETa − P_eff − I_t, with **I_t a latent irrigation input**. Prior: the farm's nominal furrow-irrigation interval and depth (from agro-industry practice or the advisor), stochastic timing ± a few days. The filter marginalises over it.

**Observation operators**
- Optical (Landsat/HLS/S2): VI = h_opt(C) + ε (logit-linear or a small fitted curve; heteroscedastic noise from QA/cloud-proximity).
- Thermal (Landsat LST → METRIC fRET or CWSI from the user's own METRIC library): fRET_obs ≈ Ks·Kc(C)/Kc_ref + ε_th, with **inflated ε_th** and a per-scene bias term (#6, Pereira 2020).
- Optional S1: VH/VV cross-ratio ≈ g(C, VWC) + ε, used only as an extra weak observation or held out for validation.

**Inference**
- Ensemble Kalman filter/smoother or a particle filter (small state, CPU-friendly). The filter gives the causal pixel × date posterior; the smoother is used only for retrospective maps.
- Parameters (Cmax, r, Kc curve, TAW, p, noise) are estimated per field cluster from the archive with an EM/likelihood or ABC approach. Optionally, a tiny NN replaces Ks(D) (#13) or provides per-field parameter priors from static covariates.

**Output per pixel × date**
1. `P_stress = Pr(s_t < s* | y_{1:t})`, with s* ≈ 0.85 (tunable; equals Ks threshold semantics).
2. `P_water = Pr(Ks_t < s*)` and `P_unexplained = Pr(m_t < s*)`, kept separate.
3. Innovation z-scores per sensor (optical, thermal, SAR), for transparency.
4. Flag **"likely stressed"** only when all hold: P_stress ≥ 0.8; CUSUM of the negative innovations exceeds h (persistence ≥ 2 consecutive valid acquisitions); not inside the harvest/ratoon-establishment mask (e.g. τ below the canopy-closure threshold, where VI/LST are soil-dominated, Ouaadi 2020); and QA is good.
5. Confidence class (high / medium / low) from posterior spread and observation density, so a stale pixel is never a silent "not stressed".

**Management handling (explicit)**
- Harvest/ratoon resets are a *state reset*, never an anomaly. Detect them first and exclude a post-harvest window.
- Irrigation is a latent input under a prior policy. A residual that disappears once irrigation timing is marginalised is "management-explained". The flag fires only when stress persists across plausible irrigation scenarios (posterior already integrates this).
- Late ratoon or replanting shifts τ instead of creating an anomaly. Phenology alignment (#1–4) absorbs this.
- Burning/trash or a canopy lodging spike: S1 coherence/CR and SWIR jumps can be treated as a "structural change" class, outside the stress output.

### B3. Evaluation protocol for an MSc thesis with no field labels
It is designed to be non-circular. It matches the existing thesis decisions (locked test set, injected-perturbation AUC-PR at 1×MAD as dev metric, detection rate at 5% cycle-level FAR plus delay, 3 seeds).

**E1. Physically-realistic synthetic injection (primary dev metric)**
- Inject in *process* space, then forward-simulate observations. Do not add offsets to VI. Use a **different generator from the inference model** (e.g. AquaCrop or a perturbed-parameter variant of the process model) to avoid circularity.
- Perturbation families (sugarcane-relevant):
  - (a) water-deficit episodes: skip 1–3 irrigations, i.e. Ks dips of 0.6–0.9 lasting 2–8 weeks at early / grand-growth / maturation phases. Weight the early-July window, where local Ky > 1.8 (#7).
  - (b) slow persistent limitation (salinity-like): m drifts to 0.7–0.9 over months, spatially clustered.
  - (c) heat-demand spike with adequate water, as a *negative* case: high ET0, no Ks drop. The detector should not fire on the VI.
  - (d) management confounders as *negatives*: shifted harvest date, irrigation-interval jitter, late ratoon start.
- Metrics: AUC-PR at 1×MAD; detection rate at 5% cycle-level FAR; median detection delay (days from onset); minimum detectable effect (the smallest Ks dip detected at 80% recall), following the logic of Goswami 2023 and the nrt simulation tools; reliability diagram of P_stress (calibration).

**E2. Cross-modal hold-out (independent proxy without circularity)**
- Run the model with **optical only** and validate against held-out thermal fRET/CWSI (bias-corrected per #6/#7 if ground Tc is available, otherwise scene-normalised). Report Spearman ρ between P_water and (1 − fRET) per date, and event agreement (hit rate, Cohen's κ for stressed / not stressed with CWSI > 0.5–0.6 as the proxy event).
- Then reverse it: optical+thermal model vs held-out S1 cross-ratio/coherence anomalies.

**E3. Yield / sucrose statistics (field-season level)**
- Aggregate Σ P_stress (or Σ(1 − s_t)·Ky_window, using Ky from #7) per field-cycle and correlate with detrended field yield.
- Use partial correlation controlling for ratoon number, variety, harvest month and cycle length (Rahman & Robson 2020 show strong ratoon/date effects).
- Report leave-one-year-out R² or ρ and compare with baselines (B0: DOY z-score; B1: thermal-time reference curve à la Duan/Zhao; B2: ESI anomaly).

**E4. Irrigation logs, if obtainable from the agro-industry**
- Event-study: P_water vs days since last recorded irrigation should rise monotonically. Placebo: shuffle log dates. This is weak validation, but independent of the imagery.

**E5. Cross-sensor and test–retest consistency**
- Landsat-8 vs Landsat-9 (8-day offset) and HLS/S2 near-coincident dates: the flag should agree when nothing changed (Cohen's κ, % agreement). Thermal CWSI vs S2 SWIR moisture index at Amirkabir is a published consistency pair (#8).

**E6. Negative controls and spatial plausibility**
- Low-demand winter periods and freshly irrigated, well-performing reference fields should yield a false-alarm rate ≤ the target (5%).
- Within-field spatial coherence (Moran's I) of flags should exceed that of shuffled maps. Persistent "unexplained limitation" should co-locate with known saline zones from the advisor's salinity maps (#11) as an ordinal sanity check, not a label.

**E7. Ablations (required to claim "physics helps")**
- With vs without the weather-driven process; with vs without LST; with vs without irrigation marginalisation; learned 1-D Ks vs fixed FAO Ks; filter vs smoother.
- Report each on E1–E3 with 3-seed intervals.

**Reporting rule:** always present three layers separately: (1) anomaly (innovation), (2) physics-consistent water limitation, (3) unexplained limitation. The thesis then never claims "stress" where only "anomaly" is supported.

### B4. Practical notes for the Amirkabir archive
- 490 fields × 539 Landsat dates is enough to fit field-cluster parameters and seasonal Kc/τ curves. Start at field median, then pixel.
- Ground-truth-like anchors exist in the literature for this exact site (Veysi 2017; Zoratipour 2025 ×2; Motlagh 2026). The advisor's group may hold the Idso-CWSI/IRT sensor data. Ask whether those field-date points can serve as a small *external* check (not for training).
- Ask the agro-industry for: harvest dates per field (to validate the harvest detector), the nominal irrigation interval per season, and field-level yield/sucrose per cycle. These three tables cover E3–E4 and the management prior.
