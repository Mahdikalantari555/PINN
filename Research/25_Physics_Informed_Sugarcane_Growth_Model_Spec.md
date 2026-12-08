<!--
Provenance note (added by the agent, 2026-12-08): this document is the owner's
attached Technical Research Specification, copied verbatim from the owner's message
in the project session of 2026-12-08. It records the owner's confirmed direction
for the thesis (owner decision of 2026-12-08: core = Physics-Informed Modeling of
Sugarcane Growth Dynamics and Crop Condition). It is `[design-only]`; it grants no
implementation authority, changes no gate, and leaves the frozen pre-registration
(`Research/15_`) and all D2–D8 thresholds untouched. Claim ceiling **L2**. Any
execution against real data requires an explicit owner authorization (G-level) and a
new pre-registration; `G3` remains forbidden.
-->

# Physics-Informed Sugarcane Growth Model
## Technical Research Specification, Data Inventory, Modeling Capabilities, and Proposed Architecture

**Research Domain:** Agricultural Remote Sensing, Crop Growth Modeling, and Physics-Informed Machine Learning  
**Target Crop:** Sugarcane (*Saccharum officinarum*)  
**Study Region:** Khuzestan Sugarcane Complex (KSC), Iran  
**Core Data:** Multi-sensor satellite time series and meteorological observations  
**Proposed Computational Framework:** Python, PyTorch, and geospatial processing tools

---

# 1. Research Overview

## 1.1. Research Concept

The objective is to develop a physics-informed model capable of estimating and modeling sugarcane growth dynamics and crop condition by integrating multi-sensor satellite observations with meteorological data and physiological growth relationships.

Rather than directly mapping spectral indices to predefined stress labels, the model will estimate a representation of the crop's evolving state and evaluate whether its observed development is consistent with expected physiological behavior under the prevailing environmental conditions.

The central idea is to combine three complementary sources of information:

1. **Satellite observations:** Measurements of vegetation properties, canopy structure, moisture-related characteristics, and surface conditions.
2. **Meteorological forcing:** Environmental variables that influence crop growth, radiation absorption, atmospheric demand, and water availability.
3. **Physiological relationships:** Mechanistic equations describing radiation interception, biomass production, and environmental growth limitations.

A lightweight learnable component will connect these sources while preserving interpretable physiological constraints.

The resulting framework should be modular enough to support different downstream applications without requiring a redesign of the underlying growth model.

## 1.2. Proposed Research Title

**Physics-Informed Modeling of Sugarcane Growth Dynamics and Crop Condition Using Multi-Sensor Satellite Time Series and Meteorological Data**

## 1.3. Central Research Question

How can multi-sensor satellite observations and physiological growth relationships be integrated to construct a physically consistent representation of sugarcane growth dynamics and crop condition?

## 1.4. Research Objectives

- Develop a multi-sensor representation of sugarcane canopy and crop condition.
- Estimate relevant vegetation and canopy state variables from satellite observations.
- Incorporate radiation-use efficiency and environmental response relationships into a mechanistic growth model.
- Develop a learnable component that estimates uncertain growth-limitation factors.
- Enforce physiological, temporal, and spatial consistency through model constraints.
- Produce interpretable growth-state estimates and uncertainty-aware spatial outputs.
- Preserve the ability to support future applications such as growth monitoring, stress assessment, anomaly detection, and yield-related modeling.

**Important architectural principle:** The core model should remain independent of any single downstream task. Stress detection and anomaly mapping are optional application modules rather than mandatory components of the fundamental growth model.

---

# 2. Study Data and Input Inventory

## 2.1. Study Dataset Overview

The current operational dataset is based on a multi-sensor archive covering approximately:

- 32 agricultural farms within the KSC study area.
- Five years of observations.
- HLS Landsat-derived observations (HLS.L30).
- HLS Sentinel-2-derived observations (HLS.S30).
- Sentinel-1 SAR observations.

The archive contains separate sensor-specific observations. Consequently, observations acquired on the same calendar date should not automatically be assumed to form a perfectly synchronized multi-sensor observation.

The model must support asynchronous observations and variable acquisition intervals.

The farm boundaries are provided through a geographic vector dataset, `Farms_subset.geojson`. Spatial processing should use the appropriate projected coordinate reference system for the study region, currently UTM Zone 39N.

## 2.2. Satellite Data Sources

### A. HLS Landsat (HLS.L30)

**Role:** Optical vegetation monitoring, spectral condition estimation, and thermal-related observations where product characteristics permit.

Expected input bands:

| Band | Description | Potential contribution |
|---|---|---|
| Blue | Blue reflectance | Atmospheric and vegetation information |
| Green | Green reflectance | Vegetation and canopy characteristics |
| Red | Red reflectance | Chlorophyll absorption |
| NIR | Near-infrared reflectance | Canopy structure and vegetation vigor |
| SWIR1 | Short-wave infrared | Vegetation and moisture-related information |
| SWIR2 | Short-wave infrared | Vegetation and surface condition |
| LWIR11 | Thermal infrared-related band | Surface thermal information, subject to product specification |
| Fmask | Quality and masking information | Cloud, shadow, and invalid-observation screening |

**Primary derived features:**

- NDVI
- EVI
- SAVI
- NDMI
- Other validated spectral indices
- LAI estimates
- FAPAR estimates
- Thermal observations, where valid

**Important distinction:** The availability of an LWIR band does not automatically establish that the stored values are physically corrected land surface temperature. The exact product metadata, radiometric units, and processing level must be checked before interpreting these values as LST.

### B. HLS Sentinel-2 (HLS.S30)

**Role:** High-frequency optical vegetation monitoring and spectral characterization.

Expected spectral bands:

| Band | Description | Potential contribution |
|---|---|---|
| Blue | Blue reflectance | Atmospheric and vegetation information |
| Green | Green reflectance | Vegetation characteristics |
| Red | Red reflectance | Chlorophyll-related information |
| NIR | Near-infrared reflectance | Canopy structure |
| SWIR1 | Short-wave infrared | Moisture-related characteristics |
| SWIR2 | Short-wave infrared | Vegetation and surface condition |

Additional bands may be included where available and useful.

**Primary derived features:**

- NDVI
- SAVI
- EVI
- NDMI
- LAI proxies
- FAPAR proxies
- Spectral temporal derivatives
- Vegetation growth-rate indicators

HLS.L30 and HLS.S30 should be harmonized before their observations are treated as a common optical time series.

Sensor-specific differences, acquisition timing, cloud contamination, and observation quality must be retained as part of the data representation.

### C. Sentinel-1 SAR

**Role:** Independent structural and moisture-sensitive observations that complement optical remote sensing.

Expected polarization channels:

| Channel | Description | Potential contribution |
|---|---|---|
| VV | Vertical transmit, vertical receive | Surface and canopy scattering |
| VH | Vertical transmit, horizontal receive | Volume scattering and vegetation structure |
| VV/VH | Polarization relationship | Canopy and surface condition |
| VV - VH | Polarization difference | Complementary structural information |

Potential derived features:

- VV backscatter
- VH backscatter
- VV/VH ratio
- Temporal backscatter differences
- Backscatter trends
- SAR-based structural change indicators
- SAR-based canopy development features

Sentinel-1 observations can provide useful information about canopy structure and surface conditions under conditions where optical observations are unavailable.

However, SAR backscatter is affected by vegetation structure, soil conditions, surface roughness, incidence geometry, and moisture. It must not be interpreted as a direct measurement of LAI, biomass, or root-zone soil moisture without an appropriate retrieval model and validation.

---

# 3. Meteorological Data

## 3.1. Purpose

Meteorological observations provide the environmental forcing required to interpret crop growth and estimate potential growth limitations.

The weather component should operate at a daily temporal resolution wherever possible.

## 3.2. Required and Recommended Variables

| Variable | Symbol | Unit | Role |
|---|---|---|---|
| Daily minimum temperature | Tmin | °C | Temperature response |
| Daily maximum temperature | Tmax | °C | Heat exposure |
| Daily mean temperature | Tmean | °C | Crop development |
| Solar radiation | Rs | MJ m⁻² day⁻¹ | Radiation availability |
| Photosynthetically active radiation | PAR | MJ m⁻² day⁻¹ | Photosynthesis-related modeling |
| Precipitation | P | mm day⁻¹ | Rainfall input |
| Relative humidity | RH | % | Atmospheric moisture |
| Wind speed | u2 | m s⁻¹ | Evaporative demand |
| Reference evapotranspiration | ET0 | mm day⁻¹ | Atmospheric water demand |
| Vapor pressure deficit | VPD | kPa | Atmospheric dryness |
| Growing degree days | GDD | °C day | Optional thermal development indicator |

Where PAR is not directly available, it can be estimated from global solar radiation using an appropriate conversion coefficient. The conversion and its assumptions should be documented.

## 3.3. Derived Meteorological Features

The following variables can be derived:

### Growing Degree Days

\[
GDD_t = \max\left(0,\frac{T_{\max,t}+T_{\min,t}}{2}-T_b\right)
\]

Where:

- \(T_b\) is the selected base temperature.
- The base temperature must be justified using sugarcane literature or calibrated against available observations.

Accumulated GDD can be used as an optional representation of thermal development.

### Vapor Pressure Deficit

VPD can be estimated from temperature and relative humidity:

\[
VPD_t = e_s(T_t)-e_a(T_t)
\]

Where:

- \(e_s\) is saturation vapor pressure.
- \(e_a\) is actual vapor pressure.

VPD represents atmospheric evaporative demand, not direct plant water status.

### Cumulative Precipitation

\[
P_{n,t}=\sum_{j=t-n+1}^{t}P_j
\]

This can provide information about recent rainfall conditions over multiple temporal windows.

### Atmospheric Water Demand

ET0 and VPD can be used to represent atmospheric demand and identify periods of potentially elevated evaporative stress.

**Important limitation:** ET0 is reference evapotranspiration. It is not actual crop evapotranspiration (ETa).

Actual evapotranspiration requires a suitable independent product or a validated estimation procedure.

## 3.4. Meteorological Data Quality

The weather pipeline should include:

- Temporal alignment with satellite observations.
- Missing-value handling.
- Unit harmonization.
- Plausibility checks.
- Spatial assignment to farms or grid cells.
- Temporal aggregation where necessary.
- Documentation of the spatial resolution and source uncertainty.

A coarse meteorological grid should not be treated as if it contains independent 30 m weather measurements.

If weather data are spatially uniform across multiple farms, this should be represented explicitly in the model.

---

# 4. Derived Crop and Environmental Variables

The following variables form the intermediate representation between raw observations and the growth model.

| Variable | Source | Status |
|---|---|---|
| NDVI | Optical satellite data | Directly calculated |
| SAVI | Optical satellite data | Directly calculated |
| EVI | Optical satellite data | Directly calculated |
| NDMI | Optical satellite data | Directly calculated |
| LAI | Optical retrieval or model | Estimated |
| FAPAR | Optical retrieval or model | Estimated |
| APAR | PAR and FAPAR or LAI | Mechanistically calculated |
| Biomass | Growth model and calibration | Estimated |
| LST | Thermal product | Product-dependent retrieval |
| VV | Sentinel-1 | Observed SAR feature |
| VH | Sentinel-1 | Observed SAR feature |
| VPD | Weather data | Calculated |
| ET0 | Weather data or derived product | Observed or calculated |
| ETa | Suitable evapotranspiration product | Optional estimate |
| GDD | Weather data | Calculated |
| Growth rate | Temporal vegetation observations | Derived |
| Canopy condition | Multi-sensor observations | Estimated |
| Water limitation | Weather, satellite, and model | Inferred |

The model must distinguish between directly observed quantities, derived features, and latent variables estimated by the model.

---

# 5. Modeling Capability Assessment

The following capability map describes the intended scope of the model. Feasibility levels refer to the availability of relevant observations and the ability to construct meaningful estimates. They do not imply that every variable can be measured directly or validated without additional data.

## 5.1. Growth Dynamics and Phenology

**Feasibility: High**

Potential capabilities:

- Detection of growth-cycle initiation.
- Estimation of canopy development rate.
- Identification of maximum canopy development.
- Characterization of growth stabilization.
- Characterization of natural decline.
- Estimation of potential harvest timing.
- Estimation of growth-cycle duration.

Potential methods:

- Temporal vegetation-index analysis.
- Smoothed vegetation trajectories.
- Temporal derivatives.
- Change-point detection.
- Optional GDD-based temporal alignment.

Phenology should be implemented as an optional auxiliary module.

The core growth model should not depend on accurate phenological classification at every pixel.

Harvest detection should be treated as a management-event estimation problem rather than automatically interpreting every vegetation decline as biological senescence.

## 5.2. Radiation Interception and Biomass Production

**Feasibility: High, with calibration**

Potential capabilities:

- LAI estimation.
- FAPAR estimation.
- APAR calculation.
- Relative biomass-growth estimation using RUE.
- Comparison between expected and observed growth.
- Estimation of cumulative biomass production.

This is one of the most important mechanistic components of the proposed framework.

Absolute biomass estimation requires calibration and preferably independent field measurements.

Without such measurements, the model should emphasize relative biomass production, biomass increments, and physically constrained growth trajectories rather than claiming validated absolute biomass.

## 5.3. Weather-Driven Crop Response

**Feasibility: High**

Potential capabilities:

- Heat-related growth limitation.
- Effects of insufficient precipitation.
- Atmospheric evaporative demand estimation.
- VPD-related growth limitation.
- Combined heat and atmospheric dryness effects.
- Delayed vegetation responses to meteorological conditions.

The model should account for temporal response delays.

For example, the effect of a period of elevated VPD may not be immediately visible in vegetation indices. Distributed temporal windows or lagged meteorological features can represent these effects.

## 5.4. Water Status and Potential Water Stress

**Feasibility: Medium to High**

Potential capabilities:

- Monitoring of canopy moisture-related changes.
- Thermal-response analysis.
- ET0-based atmospheric demand estimation.
- ETa integration when a suitable product is available.
- Evaluation of growth response under potentially water-limited conditions.
- Identification of evidence consistent with water limitation.

Potential evidence sources:

- NDMI and other moisture-sensitive optical indices.
- Sentinel-1 backscatter dynamics.
- Thermal observations where valid LST is available.
- ET0 and VPD.
- Rainfall history.
- Mechanistic growth-response estimates.

The model should report **evidence consistent with water limitation**, not definitive root-zone water stress, unless independent soil-water or crop-water measurements are available.

## 5.5. Canopy Structure and Condition

**Feasibility: High**

Potential capabilities:

- Structural changes inferred from VV and VH.
- Canopy development monitoring.
- Canopy-density proxies.
- Spatial heterogeneity analysis.
- Identification of unusual within-field patterns.
- Multi-sensor assessment of canopy condition.

SAR observations are particularly useful as complementary structural evidence, especially when optical observations are limited.

## 5.6. Yield and Sugar Accumulation

**Feasibility: Requires Independent Data**

Potential capabilities:

- Harvestable biomass estimation.
- Sugarcane yield estimation.
- Sucrose accumulation estimation.
- Recoverable sugar estimation.
- Sugar yield estimation.

These outputs require additional information, including one or more of:

- Field-level harvested biomass.
- Cane yield records.
- Sucrose measurements.
- Cultivar information.
- Harvest dates.
- Management records.
- Appropriate calibration and validation data.

The proposed growth model may eventually provide useful inputs for yield estimation, but yield and sugar accumulation should not be claimed as validated outputs without independent reference data.

---

# 6. Proposed Model Architecture

## 6.1. Architecture Overview

The proposed system consists of four primary modeling engines and a flexible application layer.

1. Phenology Engine.
2. Mechanistic Growth Engine.
3. Multi-Sensor State Estimator.
4. Physics-Informed Learning Module.

The order of computation may be implemented as a modular computational graph. Phenology is optional and should not be a mandatory dependency of the other components.

### Conceptual Architecture

```text
                    DATA ACQUISITION
                           |
          +----------------+----------------+
          |                |                |
       HLS L30          HLS S30         Sentinel-1
       Optical          Optical             SAR
          |                |                |
          +----------------+----------------+
                           |
                      WEATHER DATA
                       Daily Inputs
                           |
                           v
                DATA PREPROCESSING
       Quality Control / Harmonization / Alignment
                           |
                           v
             MULTI-SENSOR STATE ESTIMATOR
          +----------------+----------------+
          |                |                |
      Spectral State   Structural State   Weather State
          |                |                |
          +----------------+----------------+
                           |
                           v
              MECHANISTIC GROWTH ENGINE
          APAR / RUE / Temperature Response
                / Environmental Limitation
                           |
                           v
             PHYSICS-INFORMED LEARNING
          Learnable Growth Limitation Factors
          Biological and Physical Constraints
                Spatial Regularization
                           |
                           v
                 CROP STATE MODEL
           Expected Growth / Estimated State
                           |
                           v
                APPLICATION OUTPUTS
       Growth Monitoring / Stress Evidence /
       Anomaly Detection / Prediction / Mapping
```

The Phenology Engine provides optional temporal information to the state estimator and growth model.

---

# 7. Module 1: Phenology Engine

## 7.1. Purpose

The Phenology Engine extracts temporal growth characteristics from satellite observations.

Its purpose is to provide additional temporal context, not to define the entire architecture.

## 7.2. Potential Inputs

- NDVI time series.
- SAVI time series.
- LAI estimates.
- FAPAR estimates.
- Sentinel-1 temporal features.
- GDD.
- Harvest-event evidence, where available.

## 7.3. Potential Outputs

- Growth-cycle initiation.
- Growth rate.
- Growth acceleration or deceleration.
- Maximum canopy development.
- Growth stabilization.
- Decline characteristics.
- Estimated harvest timing.
- Optional growth-phase labels.

## 7.4. Candidate Methods

- Whittaker smoothing.
- Double Logistic fitting.
- Asymmetric Gaussian fitting.
- Temporal derivatives.
- Change-point detection.
- GDD-based temporal alignment.

The final method should be selected according to data quality, computational cost, and the actual temporal behavior of the study region.

## 7.5. Architectural Status

**Optional auxiliary module.**

The model must remain operational when phenological phase labels are unavailable or uncertain.

Continuous temporal features, such as growth rate and recent vegetation trajectory, may be used instead of discrete growth-phase classification.

---

# 8. Module 2: Mechanistic Growth Engine

## 8.1. Purpose

The Mechanistic Growth Engine represents the physiological relationships governing radiation interception and crop growth.

It provides the scientific foundation of the physics-informed model.

The initial implementation should use a small number of well-established physiological relationships rather than attempting to reproduce an entire process-based crop simulator.

## 8.2. Radiation Interception

A central relationship is the Beer–Lambert law:

\[
FAPAR_{i,t} \approx 1-\exp(-k\,LAI_{i,t})
\]

Where:

- \(LAI_{i,t}\) is the leaf area index.
- \(k\) is an effective light-extinction coefficient.
- \(FAPAR_{i,t}\) represents the fraction of incoming photosynthetically active radiation absorbed by the canopy.

The exact interpretation depends on the assumptions used for canopy structure and the selected parameterization.

## 8.3. Absorbed Photosynthetically Active Radiation

\[
APAR_{i,t}=PAR_t \times FAPAR_{i,t}
\]

Alternatively:

\[
APAR_{i,t}=PAR_t\left(1-\exp(-kLAI_{i,t})\right)
\]

This relationship connects canopy development with available solar energy.

## 8.4. Radiation Use Efficiency

The initial biomass-production relationship can be expressed as:

\[
\Delta B_{i,t}^{pot}
=
RUE_{max}\times APAR_{i,t}
\]

Where:

- \(RUE_{max}\) is the maximum or reference radiation-use efficiency.
- \(APAR\) is absorbed photosynthetically active radiation.
- \(\Delta B^{pot}\) is potential biomass increment under the selected reference conditions.

The units of RUE must be consistent with the units of APAR and biomass.

## 8.5. Environmental Growth Limitations

Actual growth can be represented as:

\[
\Delta B_{i,t}
=
RUE_{max}\times APAR_{i,t}
\times f_T
\times f_W
\times f_{VPD}
\]

Where:

- \(f_T\) represents temperature limitation.
- \(f_W\) represents water-related limitation.
- \(f_{VPD}\) represents atmospheric evaporative-demand effects.

The factors should be constrained to physically meaningful ranges, generally between zero and one.

The formulation is an initial conceptual model. The exact environmental response functions must be selected and calibrated using appropriate sugarcane literature and available data.

## 8.6. Temperature Response

A temperature-response function can represent the reduction in growth outside a favorable temperature range.

A simple initial formulation is:

\[
f_T = g(T;T_{min},T_{opt},T_{max})
\]

Where:

- \(T_{min}\) is a lower temperature threshold.
- \(T_{opt}\) is an optimum temperature.
- \(T_{max}\) is an upper temperature threshold.

A piecewise or smooth response function can be implemented.

The parameters should not be arbitrarily selected. They require literature-based initialization and, where possible, calibration.

## 8.7. Water Limitation

A mechanistic water-limitation factor may be expressed conceptually as:

\[
f_W \approx
\operatorname{clip}
\left(
\frac{T_a}{T_p},
0,1
\right)
\]

Where:

- \(T_a\) is actual transpiration.
- \(T_p\) is potential transpiration.

This is a useful physiological representation, but it introduces a major observability problem.

Actual transpiration and root-zone water availability are not directly measured by the current satellite and weather inputs.

Therefore, the initial model should estimate a water-limitation factor using available evidence and explicitly retain its uncertainty.

It must not claim that \(T_a/T_p\) is directly measured.

## 8.8. Growth-State Dynamics

The model can represent biomass dynamics as:

\[
B_{i,t+1}
=
B_{i,t}
+
\Delta B_{i,t}
-
L_{i,t}
\]

Where:

- \(B_{i,t}\) represents the estimated biomass state.
- \(\Delta B_{i,t}\) is modeled biomass production.
- \(L_{i,t}\) represents losses or management-related changes where relevant.

This formulation should initially focus on growth increments and relative trajectories.

Harvest, senescence, and other management events must be handled separately from ordinary physiological growth.

---

# 9. Module 3: Multi-Sensor State Estimator

## 9.1. Purpose

The Multi-Sensor State Estimator converts heterogeneous satellite and meteorological observations into a common representation of crop condition.

The model should not assume that every sensor directly observes the same physical variable.

Instead, each sensor contributes evidence about different aspects of the crop system.

## 9.2. Spectral State

Potential inputs:

- NDVI.
- SAVI.
- EVI.
- NDMI.
- LAI estimates.
- FAPAR estimates.
- Spectral temporal derivatives.

Potential outputs:

- Vegetation condition.
- Canopy greenness.
- Leaf-area-related state.
- Moisture-sensitive spectral state.

## 9.3. Structural State

Potential inputs:

- VV.
- VH.
- VV/VH.
- Temporal SAR differences.
- SAR backscatter trends.

Potential outputs:

- Canopy structural characteristics.
- Structural development.
- Spatial heterogeneity.
- Evidence of structural change.

## 9.4. Thermal and Environmental State

Potential inputs:

- Validated LST observations.
- Air temperature.
- VPD.
- ET0.
- Precipitation.
- Solar radiation.

Potential outputs:

- Thermal condition.
- Atmospheric demand.
- Environmental growth constraints.
- Evidence consistent with potential water limitation.

## 9.5. Sensor Fusion

A lightweight fusion strategy is recommended.

Each sensor group can first be transformed into a compact feature representation:

\[
h^{opt}_{i,t}=E_{opt}(x^{opt}_{i,t})
\]

\[
h^{sar}_{i,t}=E_{sar}(x^{sar}_{i,t})
\]

\[
h^{met}_{i,t}=E_{met}(x^{met}_{t})
\]

These representations can then be combined:

\[
h_{i,t}=
F(h^{opt}_{i,t},h^{sar}_{i,t},h^{met}_{i,t})
\]

Where:

- \(E_{opt}\), \(E_{sar}\), and \(E_{met}\) are lightweight encoders or feature transformations.
- \(F\) is a fusion operation.

The initial implementation can use feature-level fusion and a small multilayer perceptron.

A large CNN or Transformer is not required for the first version.

## 9.6. Asynchronous Observations

Because optical and SAR observations may occur on different dates, the model should support:

- Sensor-specific acquisition timestamps.
- Observation masks.
- Missing-data indicators.
- Time since previous valid observation.
- Temporal interpolation only where justified.
- Uncertainty associated with temporal gaps.

Cloud-contaminated optical observations should not be treated as valid measurements.

---

# 10. Module 4: Physics-Informed Learning

## 10.1. Purpose

The Physics-Informed Learning Module combines the mechanistic growth model with a learnable component.

The objective is to estimate uncertain growth-limitation factors and correct model discrepancies without allowing the learned component to violate basic physiological constraints.

## 10.2. Learnable Growth-Limitation Factor

A small neural network can estimate environmental limitation factors:

\[
s_{i,t}=\sigma(MLP(h_{i,t}))
\]

Where:

- \(h_{i,t}\) is the fused multi-sensor representation.
- \(s_{i,t}\in[0,1]\).
- \(\sigma\) is a sigmoid activation.

The modeled growth increment becomes:

\[
\Delta B_{i,t}^{pred}
=
\Delta B_{i,t}^{pot}\times s_{i,t}
\]

The learnable factor represents the combined growth limitation not fully explained by the initial mechanistic formulation.

It should not automatically be interpreted as a direct measurement of physiological stress.

If the model needs to distinguish temperature, water, and other limitations, separate learnable factors may be introduced:

\[
s_{i,t}=s_{T,i,t}\,s_{W,i,t}\,s_{other,i,t}
\]

However, this decomposition should only be used when the available observations can support meaningful identification of the individual components.

Otherwise, the model should estimate a combined growth-limitation factor.

## 10.3. Physics-Informed Constraints

The model should incorporate:

- Non-negative biomass increments under ordinary growth conditions.
- Bounded environmental limitation factors.
- Consistency between APAR and canopy absorption.
- Consistency between growth increments and estimated biomass trajectories.
- Plausible temperature responses.
- Physically meaningful parameter ranges.
- Appropriate treatment of harvest and other management events.

Phenological and spatial information may be included as additional biological and spatial constraints.

They should not be described as physical laws.

## 10.4. Spatial Regularization

Spatial regularization can encourage consistency among genuinely comparable neighboring pixels.

For pixel \(i\), define a neighborhood:

\[
\mathcal{N}(i)
\]

A spatial weight can be defined as:

\[
w_{ij}=
w_{distance}
\times
w_{field}
\times
w_{similarity}
\]

A robust spatial loss is:

\[
L_{spatial}
=
\sum_i
\sum_{j\in\mathcal{N}(i)}
w_{ij}\rho(s_{i,t}-s_{j,t})
\]

Where \(\rho\) may be a robust function such as Huber loss.

The model must not force all adjacent pixels to behave identically.

Real differences may occur because of:

- Field boundaries.
- Irrigation patterns.
- Soil heterogeneity.
- Crop age.
- Management differences.
- Local environmental conditions.

Spatial regularization should therefore be selective and boundary-aware.

---

# 11. Proposed Physics-Informed Loss Function

The proposed initial objective function is:

\[
\mathcal{L}
=
\lambda_1L_{obs}
+
\lambda_2L_{growth}
+
\lambda_3L_{bio}
+
\lambda_4L_{spatial}
+
\lambda_5L_{management}
+
\lambda_6L_{bounds}
\]

Each component has a distinct role.

## 11.1. Observation Consistency Loss

\[
L_{obs}
\]

Ensures that the estimated crop state is consistent with available satellite observations.

It may compare predicted spectral or structural observations with their measured counterparts.

A robust loss is preferable when observations contain residual noise.

## 11.2. Growth Consistency Loss

\[
L_{growth}
\]

Penalizes disagreement between the predicted growth trajectory and the mechanistic growth relationships.

For example:

\[
L_{growth}
=
\left(
\Delta B_{i,t}^{pred}
-
RUE_{max}APAR_{i,t}f_Tf_Wf_{VPD}
\right)^2
\]

This is an illustrative formulation. If the learned factor \(s_{i,t}\) is included in the growth equation, the target expression must be adjusted consistently.

## 11.3. Biological Consistency Loss

\[
L_{bio}
\]

Encourages plausible temporal behavior and, when enabled, consistency with crop development.

This term may incorporate:

- Growth-rate constraints.
- Optional phenological information.
- Plausible temporal transitions.
- Biological bounds.

It should not enforce a fixed phenological sequence where the data do not support one.

## 11.4. Spatial Consistency Loss

\[
L_{spatial}
\]

Encourages appropriate spatial coherence while preserving genuine local differences.

## 11.5. Management Consistency Loss

\[
L_{management}
\]

Prevents management events, particularly harvest, from being automatically interpreted as abnormal physiological decline.

Where possible, management constraints should use independent harvest records or strong external evidence.

The model should not use its own uncertain harvest prediction as unquestionable ground truth.

## 11.6. Parameter-Bounds Loss

\[
L_{bounds}
\]

Ensures that learnable parameters remain within physically meaningful ranges.

Examples include:

- \(0\leq s_{i,t}\leq1\)
- Non-negative biomass.
- Valid LAI ranges.
- Plausible extinction coefficients.
- Plausible temperature-response parameters.

## 11.7. Training Strategy

The loss terms should not necessarily be activated with equal weights from the beginning.

A staged training strategy is recommended:

1. Establish a stable observation and state-estimation baseline.
2. Introduce mechanistic growth constraints.
3. Introduce learnable growth-limitation factors.
4. Add spatial and optional biological constraints.
5. Calibrate loss weights and evaluate ablations.

This strategy makes it easier to determine whether each additional constraint improves the model.

---

# 12. Model Outputs

The architecture should support a general set of crop-state outputs and optional application-specific outputs.

## 12.1. Core Growth Outputs

- Estimated crop-state representation.
- Expected growth trajectory.
- Relative biomass-growth trajectory.
- APAR estimates.
- Growth-limitation factor.
- Canopy condition maps.
- Uncertainty estimates.

## 12.2. Optional Phenology Outputs

- Growth-cycle initiation.
- Growth-rate maps.
- Growth-phase maps.
- Maximum development date.
- Decline period.
- Estimated harvest timing.

## 12.3. Optional Stress and Anomaly Outputs

- Pixel-level anomaly map.
- Growth-limitation map.
- Stress-consistent anomaly map.
- Anomaly onset date.
- Anomaly duration.
- Local contextual anomaly score.
- Farm-level anomaly summaries.

A critical distinction must be maintained:

An anomaly is a deviation from expected behavior. It is not automatically a crop-stress event.

A stress-consistent anomaly requires additional supporting evidence, such as:

- Reduced growth relative to expected growth.
- Environmental conditions consistent with growth limitation.
- Supporting spectral, structural, or thermal observations.
- Persistence across observations.
- Exclusion of likely management-related events.

## 12.4. Optional Prediction Outputs

- Short-term expected growth.
- Future canopy-state estimates.
- Growth trajectory forecasts.
- Expected development under alternative environmental conditions, where the model has been appropriately validated.

## 12.5. Uncertainty Outputs

The system should provide uncertainty information for important estimated quantities.

Potential uncertainty layers include:

- LAI uncertainty.
- FAPAR uncertainty.
- APAR uncertainty.
- Biomass-growth uncertainty.
- Water-limitation uncertainty.
- Overall crop-state uncertainty.

Uncertainty should reflect observation quality, temporal gaps, parameter uncertainty, and model limitations.

---

# 13. Implementation Strategy

## 13.1. Recommended Computational Framework

| Component | Recommended implementation |
|---|---|
| Geospatial processing | Python, rasterio, GDAL, geopandas |
| Numerical computation | NumPy, SciPy |
| Data organization | xarray, Zarr, Parquet |
| Machine learning | PyTorch |
| Time-series processing | SciPy and specialized time-series methods |
| Spatial analysis | geopandas, rasterio, scipy.spatial |
| Visualization | matplotlib, plotly |
| Model evaluation | scikit-learn and custom metrics |

## 13.2. Model Complexity

The first implementation should prioritize a lightweight architecture.

Recommended initial components:

- Vectorized mechanistic equations.
- Small MLP.
- Simple temporal feature extraction.
- Feature-level multi-sensor fusion.
- Robust spatial regularization.
- Explicit observation masks.

A large CNN, Transformer, or computationally expensive PINN is not required initially.

The model should be designed to support CPU-based development and experimentation.

## 13.3. Suggested Implementation Phases

| Phase | Main task | Expected result |
|---|---|---|
| 1 | Data audit and quality control | Validated multi-sensor data cube |
| 2 | Spectral and SAR feature extraction | Multi-sensor feature dataset |
| 3 | Weather integration | Daily environmental forcing dataset |
| 4 | State estimation baseline | Initial crop-state representation |
| 5 | Mechanistic growth modeling | APAR and expected growth |
| 6 | Physics-informed learning | Learnable growth-limitation model |
| 7 | Spatial and optional temporal constraints | Spatially consistent crop-state estimates |
| 8 | Validation and ablation experiments | Evaluated model |
| 9 | Application development | Growth, stress, or anomaly products |

The order of implementation should be modular. The Phenology Engine can be developed independently and integrated when it adds measurable value.

---

# 14. Experimental Design and Validation

## 14.1. Baseline Models

The physics-informed model should be compared against simpler alternatives.

Recommended baselines:

1. Satellite-only statistical growth model.
2. Weather-conditioned growth model.
3. Mechanistic growth model without a learnable component.
4. Mechanistic growth model with a learnable limitation factor.
5. Full model with optional spatial and biological constraints.

## 14.2. Ablation Study

The contribution of each model component should be evaluated independently.

| Experiment | Model configuration | Research question |
|---|---|---|
| A | Satellite observations only | What can remote sensing explain? |
| B | Satellite + weather | Does environmental context improve state estimation? |
| C | Mechanistic growth model | What is gained from physiological relationships? |
| D | Mechanistic + learnable limitation | Does learning improve the mechanistic model? |
| E | Model + spatial regularization | Does spatial context improve consistency? |
| F | Model + optional phenology | Does phenological information add measurable value? |

The purpose is not to maximize model complexity.

The purpose is to demonstrate which components provide measurable improvements.

## 14.3. Validation Strategy

Validation should distinguish between:

- Temporal generalization.
- Spatial generalization.
- Sensor robustness.
- Physical consistency.
- Application-specific performance.

Potential strategies:

- Temporal holdout.
- Farm-level holdout.
- Spatial-block validation.
- Multi-seed experiments.
- Sensor ablation.
- Missing-observation robustness tests.

Random pixel-level train/test splitting should be avoided when it causes spatial or temporal leakage.

## 14.4. Evaluation Metrics

Metrics should be selected according to the output being evaluated.

**For continuous state and growth estimates:**

- MAE.
- RMSE.
- \(R^2\), where appropriate.
- Bias.
- Correlation.
- Temporal consistency.

**For anomaly detection, if implemented:**

- AUPRC.
- Precision and recall.
- False-alarm rate.
- Detection delay.
- Spatial stability.

**For uncertainty estimation:**

- Prediction interval coverage.
- Calibration.
- Uncertainty versus prediction error.

**For physical consistency:**

- Constraint violation rate.
- Fraction of physically implausible predictions.
- Growth-equation residuals.
- Parameter-bound violations.

The absence of independent field measurements must be stated explicitly. Internal physical consistency alone is not proof of agronomic accuracy.

---

# 15. Scientific Limitations and Identifiability

A central challenge is that several important crop variables are not directly observed by the available sensors.

The model should explicitly distinguish measurement from inference.

| Variable | Directly observed? | Main limitation |
|---|---|---|
| Spectral reflectance | Yes, after product processing | Atmospheric and observation-quality effects |
| SAR backscatter | Yes | Multiple scattering contributions |
| LAI | No | Requires retrieval or calibration |
| FAPAR | No | Requires retrieval or calibration |
| APAR | No | Depends on PAR and FAPAR/LAI |
| Biomass | No | Requires a growth model and calibration |
| Root-zone soil moisture | No | Not directly measured by the current data |
| Actual transpiration | No | Requires a suitable estimation method |
| ET0 | Usually derived or supplied | Represents reference atmospheric demand |
| ETa | Product-dependent estimate | Requires an appropriate retrieval or external product |
| Crop stress | No | Inferred from multiple observations and constraints |
| Harvest event | Not directly guaranteed | Requires records or reliable event detection |
| Sugar content | No | Requires independent crop or laboratory measurements |
| Final yield | No | Requires harvest reference data |

## 15.1. Important Scientific Distinctions

### A. Growth Limitation Is Not Identical to Stress

A low estimated growth-limitation factor indicates that the observed or inferred growth is below the modeled potential.

It does not automatically establish a specific physiological stress mechanism.

### B. VPD Is Not Soil Moisture

VPD describes atmospheric evaporative demand.

It does not directly measure water availability in the root zone.

### C. SAR Is Not a Direct Biomass Measurement

SAR provides complementary structural evidence but requires careful interpretation.

### D. NDVI Decline Is Not Necessarily Stress

Natural senescence, harvest, crop-cycle transitions, and observation artifacts can also produce declines.

### E. Internal Consistency Is Not Independent Validation

A model can satisfy its own mechanistic equations and still produce inaccurate crop-state estimates.

Independent validation remains important.

---

# 16. Relationship to Process-Based Crop Models

The proposed framework can draw on established sugarcane crop-modeling principles, especially:

- APSIM-Sugarcane.
- Canegro.

These models provide useful physiological foundations for crop development, radiation use, biomass accumulation, and environmental limitations.

However, the proposed architecture is not intended to reproduce the entire APSIM or Canegro modeling systems.

A full process-based crop simulator typically requires detailed information about:

- Soil profile properties.
- Soil hydraulic parameters.
- Cultivar characteristics.
- Planting and ratoon management.
- Irrigation.
- Fertilizer and nitrogen availability.
- Crop management events.
- Additional calibration and validation data.

Where such information is unavailable, the appropriate approach is to implement selected, defensible physiological relationships inspired by established crop models.

The research should therefore be described as a **physics-informed or physiology-guided growth model**, not as a complete APSIM implementation.

---

# 17. Recommended Initial Scope

To ensure that the thesis remains scientifically defensible and computationally feasible, the first model version should focus on a limited set of core processes.

## Core Components

1. Multi-sensor crop-state estimation from HLS optical and Sentinel-1 SAR observations.
2. Weather-conditioned environmental representation.
3. LAI/FAPAR estimation or suitable proxies.
4. APAR calculation.
5. RUE-based relative biomass-growth modeling.
6. Learnable environmental growth-limitation factor.
7. Physics-informed and observation-consistency constraints.
8. Uncertainty-aware outputs.

## Optional Components

- Detailed phenological phase classification.
- Harvest-event detection.
- Advanced graph-based spatial modeling.
- Actual evapotranspiration integration.
- Separate estimation of water and heat limitations.
- Yield and sucrose estimation.

These optional components should be included only when data availability, validation, and measurable research value justify their implementation.

---

# 18. Final Proposed Research Direction

The proposed research is centered on constructing a physically informed representation of sugarcane growth and crop condition through the integration of multi-sensor satellite observations, meteorological forcing, and physiological growth relationships.

The model is designed around three complementary principles:

**1. Observation-based state estimation**

Satellite observations provide evidence about vegetation, canopy structure, and crop condition.

**2. Mechanistic growth modeling**

Physiological relationships describe how radiation absorption and environmental conditions influence potential crop growth.

**3. Physics-informed learning**

A lightweight learnable component estimates uncertain growth limitations while respecting biological and physical constraints.

The architecture should first establish a reliable crop-state and growth representation. Once that foundation is validated, application-specific modules can be developed without changing the fundamental model.

These applications may include:

- Crop growth monitoring.
- Growth limitation assessment.
- Stress evidence mapping.
- Growth anomaly detection.
- Early warning.
- Harvest-related monitoring.
- Future yield-related modeling, subject to independent data availability.

## Final Architectural Principle

**The primary scientific contribution should be the integration of multi-sensor observations with interpretable physiological growth relationships through a learnable, physically constrained modeling framework.**

The objective is not simply to detect unusual vegetation-index patterns.

It is to estimate what the crop is doing, what growth would be expected under the observed environmental conditions, and how confidently the available evidence supports that estimate.

This provides a flexible foundation for multiple agricultural remote-sensing applications while keeping the core research scientifically interpretable, modular, and computationally feasible.
