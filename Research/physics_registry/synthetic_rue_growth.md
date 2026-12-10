# Radiation-use-efficiency growth module — evidence dossier

**Status:** evidence review completed for the existing synthetic prototype; implementation remains **unvalidated** and must not be interpreted as a crop-calibrated process model.  
**Code reviewed:** `scratch/synthetic_piml_lab/physics.py`, `simulator.py`, `rue_baseline.py`, `trainable_growth.py`.  
**Scope:** daily above-ground dry-matter increment, not yield, crop stress diagnosis, or ET retrieval.

## 1. Scientific question and system boundary

Can daily above-ground dry-matter production be approximated from absorbed photosynthetically active radiation (APAR), with temperature and water limitations, when the available inputs are daily global shortwave radiation, air temperature, precipitation/ET0, and sparse optical vegetation observations?

- **Clock:** daily; Δt = 1 day.
- **Control volume:** above-ground live dry matter per horizontal ground area (g DM m⁻²). Harvest/export, senescence transfer, root allocation, and respiration are separate processes and are not fully represented by the current RUE baseline.
- **Forcing:** global shortwave radiation (MJ m⁻² d⁻¹), daily mean air temperature (°C), precipitation and ET0 (mm d⁻¹).
- **Observed / proxy:** reflectance and NDVI from the synthetic optical operator. NDVI is not fAPAR or LAI.
- **Latent:** fAPAR, crop biomass, root-zone water, crop-specific RUE and senescence.
- **Unavailable in the current synthetic observation schema:** measured PAR, measured canopy fAPAR/LAI, soil texture and hydraulic properties, crop transpiration, humidity/VPD, CO₂, nutrient status, cultivar-specific phenology, and management logs.
- **Falsification:** under fixed non-light conditions, zero radiation must yield zero RUE-driven increment; increasing APAR must not reduce potential increment; independently generated biomass trajectories must be recoverable without using the same generator equations; incorrect process signs must be detectably worse under a preregistered evaluation.

## 2. Evidence and formulation

### 2.1 Radiation-limited growth

A standard light-use-efficiency formulation relates dry-matter production to intercepted radiation:

\[
\Delta B_t = \epsilon_t\, APAR_t\,\Delta t,
\qquad
APAR_t = PAR_t\, f_{APAR,t}.
\]

When only global shortwave radiation is available, a common energy-form approximation is:

\[
PAR_t = f_{PAR}\,R_{s,t},
\]

so the current code's structure is:

\[
\Delta B_t =
RUE\; f_{PAR}\;R_{s,t}\;f_{APAR,t}\;
f_T(T_t)\;f_W(t)\;f_N(t).
\]

Dimensional check: `RUE` [g DM MJ⁻¹ APAR], `Rs` [MJ m⁻² d⁻¹], and all fractions are dimensionless; therefore `dB/dt` is [g DM m⁻² d⁻¹]. With a one-day step, the daily increment has units [g DM m⁻²].

The Monteith framework links crop dry-matter production to intercepted radiation and the efficiency of its use; the paper also identifies temperature and water supply as major constraints and notes that efficiency varies across crops and environments. Gallagher & Biscoe report exponential canopy interception behavior and measured wheat/barley efficiencies that differed between pre-ear-emergence and whole-season periods; drought-stressed and unfertilized crops had lower efficiencies. This is direct evidence against assuming one universal, time-invariant RUE across crops and conditions.

### 2.2 Interception and optical proxy

Beer-Lambert interception is commonly written:

\[
f_{IPAR}=1-\exp(-k\,LAI).
\]

The synthetic simulator uses this relationship with a fixed extinction coefficient. The RUE baseline does **not** invert LAI or use this latent fAPAR; it linearly maps NDVI between configurable thresholds to an fAPAR proxy. That empirical NDVI mapping has no calibration evidence in this repository and is not equivalent to the Beer-Lambert operator. It must remain explicitly labelled as a proxy.

### 2.3 Water limitation is not uniquely specified by RUE

The existing code multiplies light-limited growth by a bucket-derived factor. A distinct, authoritative alternative is the FAO AquaCrop biomass engine, which derives above-ground biomass from normalized biomass water productivity and the daily ratio of crop transpiration to reference ET:

\[
m_t=WP^*\frac{Tr_t}{ET_{0,t}},
\qquad
B=WP^*\sum_t\frac{Tr_t}{ET_{0,t}}.
\]

AquaCrop includes explicit root-zone water balance, crop transpiration, stress response functions, canopy development and crop-specific processes. This is a separate model family, not a drop-in proof that multiplying an RUE term by the current bucket factor is correct. It should be implemented as an independent comparator only after its inputs and parameters are supported.

## 3. Source register (sources actually inspected)

1. **Monteith, J. L. (1977).** *Climate and the efficiency of crop production in Britain.* Philosophical Transactions of the Royal Society B, 281(980), 277–294. DOI: [10.1098/rstb.1977.0140](https://doi.org/10.1098/rstb.1977.0140). Primary framework for intercepted radiation × conversion efficiency; the abstract describes climatic constraints and crop/environment variation. Publisher record was inspected via a secondary index because the Royal Society full text was not accessible in this session.
2. **Gallagher, J. N., & Biscoe, P. V. (1978).** *Radiation absorption, growth and yield of cereals.* Journal of Agricultural Science, 91(1), 47–60. DOI: [10.1017/S0021859600056616](https://doi.org/10.1017/S0021859600056616). Cambridge publisher abstract inspected. It reports exponential interception behavior, ~3.0 g DM per MJ absorbed PAR until ear emergence, ~2.2 g DM per MJ over the season, and lower efficiency in drought-stressed/unfertilized crops.
3. **McCree, K. J. (1972).** *Test of current definitions of photosynthetically active radiation against leaf photosynthesis data.* Agricultural Meteorology, 10, 443–453. DOI: [10.1016/0002-1571(72)90045-3](https://doi.org/10.1016/0002-1571(72)90045-3). Publisher abstract inspected. It compares radiometric and quantum definitions of PAR; it does not, by itself, validate a universal fixed 0.48 energy fraction for all skies/locations.
4. **FAO (2001).** *BAMnut — A Simulation Model for Bambara Groundnut*, in *A Resource Guide for Crop Modelling*. [FAO chapter](https://www.fao.org/4/y0494e/y0494e05.htm). Inspected §§ “Radiation Limited Growth” and “Water Limited Growth”. It describes LLG = RUE × incoming radiation × intercepted fraction × temperature factor, Beer-Lambert interception, and a water-limited growth calculation; its crop-specific constants are not transferable to sugarcane.
5. **Raes, D., Steduto, P., Hsiao, T. C., & Fereres, E. (2024).** *AquaCrop Reference Manual, Chapter 3: Calculation Procedures, Version 7.2.* FAO. [Official PDF](https://www.fao.org/media/docs/aquacroplibraries/default-document-library/chapter3aquacropversion7-2.pdf), §§3.1–3.5 and 3.11, especially Eqs. 3.11a–b (PDF pp. 119–121). Inspected. This supports the alternative transpiration/WP* growth engine and its water-stress/canopy process structure.
6. **de Roos, S., De Lannoy, G. J. M., & Raes, D. (2021).** *Performance analysis of regional AquaCrop (v6.1) biomass and surface soil moisture simulations using satellite and in situ observations.* Geoscientific Model Development, 14, 7309–7328. DOI: [10.5194/gmd-14-7309-2021](https://doi.org/10.5194/gmd-14-7309-2021). Full article page and abstract inspected. It provides an independent regional evaluation context using satellite and in-situ comparisons; it is not validation of this repository's RUE implementation.

## 4. Current code contract and unvalidated assumptions

| Quantity | Current implementation | Unit / role | Evidence status |
|---|---|---|---|
| Global radiation | simulator `Rs`, 3–30 | MJ m⁻² d⁻¹ forcing | synthetic only |
| PAR fraction | fixed `0.48` | dimensionless conversion | assumption; no local spectral validation |
| fAPAR in simulator truth | Beer-Lambert from latent LAI, `k=0.55` | dimensionless latent | synthetic construction |
| fAPAR in RUE baseline/PIML | linear NDVI threshold mapping | dimensionless optical proxy | uncalibrated, non-universal |
| Crop RUE prior | maize 2.8, wheat 2.2, sugarcane 2.4 | g DM MJ⁻¹ APAR | synthetic generator constants, not agronomic priors |
| Pixel RUE truth | crop mean × random spatial multiplier | g DM MJ⁻¹ APAR | hidden simulator heterogeneity; not observed by model |
| Temperature response | Gaussian centered 29°C, width 11°C | dimensionless | unvalidated generic assumption |
| Water response | bucket theta transformed by `clip((theta-0.08)/0.22,0,1)` | dimensionless proxy | not FAO Ks; soil-specific parameters absent |
| Nutrient response | baseline/PIML largely omit it | dimensionless factor | incomplete |
| Senescence | biomass-dependent empirical first-order loss | d⁻¹ coefficient | uncalibrated |
| Initial biomass | simulator draws 20–45 g m⁻²; baseline uses a fixed/calibrated scalar | g DM m⁻² | major latent-state uncertainty |
| Harvest | simulator fixed at 97% of duration; baseline late-season gate | event | simulator-specific, not real event detection |

## 5. Identified structural defects / consequences

1. **Target/proxy mismatch:** the simulator generates biomass using latent LAI-derived fAPAR, while the baseline/PIML uses NDVI-derived fAPAR. The observation operator is not calibrated to reproduce the simulator's latent APAR. This is a structural mismatch, not just an optimizer problem.
2. **RUE heterogeneity is hidden:** the simulator samples pixel-level RUE around crop means; model inputs expose only crop domain and the mean prior. A single global multiplier cannot recover each pixel's latent efficiency.
3. **Initial state is confounded with RUE:** simulator initial biomass varies by pixel (20–45 g m⁻²), while the analytical baseline begins from one scalar. Pairwise profile diagnostics already show broad near-optimal RUE/initial-state combinations.
4. **Water factor is not independently constrained:** the current one-layer bucket lacks drainage, capillary rise, irrigation and field-specific hydraulic observations. Its theta-to-factor mapping is an uncalibrated proxy, not a validated crop water-stress coefficient.
5. **Temperature and nutrient response are incomplete:** the Gaussian temperature function is not cultivar-calibrated; nutrient stress is not consistently represented in the RUE/PIML RHS.
6. **Senescence and harvest are conflated:** the current harvest gate is tuned to the synthetic generator's fixed harvest time. It cannot be generalized to operational fields without management-event information or a validated event model.
7. **Offline reconstruction leakage boundary:** NDVI interpolation uses observations across the full sequence. These models are retrospective smoothers/reconstruction baselines, not causal nowcasts or forecasts.
8. **Current trainable PIML does not falsify physics successfully:** the three-arm CI smoke has nearly indistinguishable correct- and wrong-sign physics performance and poor independent-generator R². Do not increase network capacity or tune to the smoke; the equation/observation mismatch must be resolved first.

## 6. Dimensional and limiting-case checks

- ( [RUE]\,[R_s]\,[f_{PAR}]\,[f_{APAR}] = (g\,MJ^{-1})(MJ\,m^{-2}\,d^{-1}) = g\,m^{-2}\,d^{-1} ).
- (R_s=0\Rightarrow APAR=0\Rightarrow\Delta B_{light}=0) (before non-radiative transfers/events).
- (f_{APAR}=0\Rightarrow\Delta B_{light}=0).
- (RUE=0\Rightarrow\Delta B_{light}=0).
- For fixed non-negative factors, increasing (R_s), fAPAR or RUE cannot reduce the light-limited increment.
- Decreasing a true multiplicative limitation factor cannot increase the increment.
- These are algebraic/unit checks, not evidence that the factor values or their functional forms are correct.

## 7. Decision and implementation gates

**Decision:** retain the current RUE code only as an explicitly synthetic baseline. Do not calibrate it on real KSC fields or call its output biomass truth. Do not replace the current model with AquaCrop/WP* merely because it is authoritative; first verify the required transpiration and soil inputs.

Before any physical equation change:
1. independently review the dossier and the actual implementation;
2. define a synthetic generator variant with independently parameterized fAPAR, RUE, initial biomass and water processes;
3. run parameter-recovery/profile tests with disjoint parameter draws and held-out seeds;
4. compare the RUE engine against a separate WP*/transpiration engine only when all required forcings and state variables are explicit;
5. add full runtime physics contracts and update `ARCHITECTURE.md` before training or scientific reporting.

**Claim ceiling:** synthetic software validation only; no real-world crop validity, stress diagnosis, yield or ET claim.


## 8. Oracle-versus-proxy recovery result (2026-12-10)

Command: `PYTHONPATH=scratch python -m synthetic_piml_lab.cli rue-recovery --fields 3 --pixels 8 --days 120 --seed 742 --crop-types maize wheat sugarcane`; NumPy CPU workflow [48619277113](https://github.com/Mahdikalantari555/PINN/actions/runs/48619277113), Python 3.11; 24 pixel trajectories.

- Oracle arm (uses latent APAR and all true limitation factors): true mean RUE 2.46084234; estimated mean 2.46084235 g DM MJ⁻¹ APAR; RMSE 2.26e-8, R² approximately 1. This is a positive-control identity check, not model skill.
- Observation-proxy arm (NDVI threshold fAPAR + assumed bucket): estimated mean RUE 2.00920633 vs true mean 2.46084234; bias −0.451636, RMSE 0.597017, R² −4.03 g DM MJ⁻¹ APAR units for RMSE/bias. This confirms that the current optical/water proxy cannot recover the simulator's latent RUE on this smoke configuration.
- Interpretation: the dominant issue is not optimizer failure in this controlled experiment; the observation-to-APAR mapping and water-factor assumptions are structurally mismatched. Do not treat this one synthetic run as a field estimate or generalize its numerical bias beyond this configuration.

### Independent-twin proxy result

The same CLI was run against the independent twin: `PYTHONPATH=scratch python -m synthetic_piml_lab.cli rue-recovery --generator twin --fields 2 --pixels 6 --days 90 --seed 743 --crop-types sugarcane` (12 pixel trajectories; NumPy CI [48619656181](https://github.com/Mahdikalantari555/PINN/actions/runs/48619656181)). Oracle RUE recovery RMSE = 9.90e-8 g DM MJ⁻¹ APAR. The NDVI/bucket proxy estimated mean RUE 2.24005 vs true 2.15000 (bias +0.09005, RMSE 0.44879); R² is undefined because the configured twin RUE is constant across these pixels. The proxy bias changes sign between the primary and twin operators, which is evidence of operator/domain dependence, not a universal correction factor.


## Monotone NDVI-to-fAPAR calibration experiment (2026-12-10)

The NumPy CPU workflow [48619987850](https://github.com/Mahdikalantari555/PINN/actions/runs/48619987850) passed all tests and CLI smokes. Command used 1,080 calibration pixel-days (primary generator, seed 821), 1,080 primary holdout pixel-days (seed 822), and 1,080 independent-twin holdout pixel-days (seed 823), with 16 quantile bins and weighted isotonic regression.

| Holdout | Fixed linear RMSE | Isotonic RMSE | Fixed linear R² | Isotonic R² |
|---|---:|---:|---:|---:|
| Primary generator | 0.2401 | 0.3346 | 0.5744 | 0.1736 |
| Independent twin | 0.2618 | 0.2950 | 0.1670 | −0.0576 |

The single-seed isotonic calibration worsened RMSE on both holdouts and increased primary bias. This result was not stable across seeds and must not be used alone to reject the method. The paired multi-seed follow-up below supersedes that provisional conclusion.


### Paired multi-seed follow-up

NumPy CPU workflow [48620388106](https://github.com/Mahdikalantari555/PINN/actions/runs/48620388106) passed. Three disjoint train/primary-validation/twin-validation seed pairs (831–833 / 841–843 / 851–853), 8 quantile bins, and 100 pixel-days per holdout per fold produced:

| Holdout | Fixed linear RMSE (mean ± SD) | Isotonic RMSE (mean ± SD) | Mean paired ΔRMSE (isotonic − fixed) | Isotonic worse fraction |
|---|---:|---:|---:|---:|
| Primary | 0.3486 ± 0.0063 | 0.2112 ± 0.0138 | −0.1374 | 0/3 |
| Independent twin | 0.3062 ± 0.0206 | 0.2626 ± 0.0245 | −0.0436 | 0/3 |

The 3-fold sweep reverses the single-seed result: isotonic calibration improves RMSE in all three folds on both holdout families. Mean reduction is approximately 39% in-domain and 14% on the twin. This is promising evidence that a monotone observation calibration can help in this synthetic setup, but only when calibrated on separate synthetic latent fAPAR. Three tiny folds remain insufficient for a scientific claim; increase seed count and sample size before selecting the mapping. The method is not field-ready because real fAPAR labels are unavailable and the mapping may be sensor-, soil- and crop-dependent.


### Eight-fold, larger-sample follow-up (supersedes the 3-fold twin result)

NumPy CPU workflow [48620739192](https://github.com/Mahdikalantari555/PINN/actions/runs/48620739192) passed. Eight disjoint seed triplets (train 831–838, primary validation 841–848, twin validation 851–858), 16 quantile bins, and 1,080 pixel-days per holdout per fold:

| Holdout | Fixed linear RMSE (mean ± SD) | Isotonic RMSE (mean ± SD) | Mean paired ΔRMSE | Isotonic worse fraction |
|---|---:|---:|---:|---:|
| Primary | 0.3034 ± 0.0196 | 0.2348 ± 0.0479 | −0.0686 | 1/8 |
| Independent twin | 0.2724 ± 0.0178 | 0.3220 ± 0.0480 | +0.0496 | 8/8 |

Conclusion: the isotonic calibration improves the primary-generator holdout on average (about 23% lower RMSE), but **fails to transfer** to the independent twin, where it is worse in every fold (about 18% higher RMSE). The earlier 3-fold twin improvement was not robust to the larger 8-fold protocol. Do not adopt a single global NDVI→fAPAR isotonic mapping. This is evidence for observation-operator dependence; future work must either calibrate separately for a known sensor/soil regime with real reference data, or use a physically grounded observation operator with uncertainty. The current model-facing dataset has no real fAPAR labels, so the synthetic calibrator is not deployable as-is.
