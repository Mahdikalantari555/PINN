# Candidate physics kernel dossier: RUE / APAR

- Kernel ID: cpgnet-rue-apar-v0
- Status: **candidate / not approved for real-data training**
- Intended role: process prior for latent vegetation-development dynamics.

## Theoretical basis

The light-use-efficiency family relates accumulated biomass/productivity to absorbed photosynthetically active radiation and an efficiency term. A common decomposition is:

`APAR = PAR × fAPAR`

`productivity ≈ APAR × LUE × environmental scalars`

Monteith (1972) developed a radiation/productivity framework and reported overestimation during reproductive growth, indicating that the simple proportional relation has a limited domain. FAO WaPOR methodology explicitly distinguishes shortwave radiation, PAR fraction, fAPAR, light-use efficiency, temperature and soil-moisture stress. MODIS MOD17 ATBD describes APAR-based productivity and notes vegetation-type dependence. Published RUE values cannot be transferred indiscriminately across PAR/solar-radiation definitions or absorbed/intercepted radiation definitions.

## Candidate implementation contract

The current differentiable kernel receives interval-integrated APAR in an explicitly configured unit, dimensionless temperature response in [0,1], interval duration in days, and optional senescence/management gate in [0,1].

Candidate relation:

`dB_proxy = proxy_scale × (RUE × APAR × fT + residual - senescence)`

RUE is bounded and learnable. The conversion proxy_scale is fixed and mandatory to avoid freely co-learning a second multiplicative scale with RUE. Its value must be externally justified. The latent state remains a normalized proxy unless independently calibrated.

## Not approved / missing evidence

- No approved method currently maps MPC HLS reflectance to green fAPAR for these farms and seasons.
- NDVI is not a direct measurement of fAPAR; any empirical mapping requires calibration and domain checks.
- The archive's shortwave radiation must be converted to PAR with a sourced and unit-consistent assumption, then integrated to the satellite observation interval.
- The temperature-response function, thresholds and crop/domain validity must be specified from an authoritative source and independently checked.
- RUE bounds and priors must be justified for the target vegetation domain; a single universal crop-independent RUE is not assumed.
- No direct soil/plant water measurement is present in the stated archive. q or residual terms cannot be called soil moisture, water availability or water stress.
- Harvest, cutting, senescence and regrowth need event-aware treatment; a generic negative-growth prohibition is invalid.

## Dimensional and identifiability review

Before approval, record the units of PAR, fAPAR, APAR, RUE, time integration, productivity and proxy conversion. Demonstrate that RUE × APAR yields the intended process units and that proxy_scale converts those units to the chosen latent state. Assess confounding among RUE, fAPAR, APAR scaling, temperature scalar and proxy scale. Do not optimize all multiplicative factors freely.

## Falsification tests required

1. Zero APAR implies zero radiation-driven production (before residual/senescence terms).
2. Temperature scalar zero suppresses radiation-driven production.
3. Doubling APAR doubles the radiation-driven component at fixed RUE and fT.
4. Increasing RUE increases only the radiation-driven component.
5. Senescence/management can produce a negative net increment.
6. Missing APAR or temperature forcing disables the physical increment rather than imputing it.
7. Out-of-domain inputs and inconsistent units fail closed.
8. Held-out simulator mechanisms and independent field evidence are required before physical claims.

## References

- Monteith, J. L. (1972). Solar radiation and productivity in tropical ecosystems. Journal of Applied Ecology, 9(3), 747–766. https://doi.org/10.2307/2401901
- FAO. Using Remote Sensing in support of solutions to reduce agricultural water productivity gaps (WaPOR methodology). https://www.fao.org/fileadmin/user_upload/faoweb/RS-WP/pdf_files/Web_WaPOR-beta_Methodology_document_Level1.pdf
- NASA MODIS. MOD17 Algorithm Theoretical Basis Document. https://modis.gsfc.nasa.gov/data/atbd/atbd_mod16.pdf
- Sinclair, T. R., & Muchow, R. C. (1999). Radiation use efficiency. Advances in Agronomy. https://doi.org/10.1016/S0065-2113(08)60914-1

## Decision

**Not approved for MPC training.** This dossier supports implementing a configurable candidate kernel and synthetic falsification tests only. Independent scientific review and archive-specific APAR/temperature calibration are still required.


## Sources inspected and evidence extracted (2026-12-12)

1. **FAO WaPOR Level-1 methodology, May 2017**, section 2.1.5, Eq. (25)–(26), pp. 24–25: NPP is represented as a product of shortwave radiation, PAR fraction, fAPAR, soil-moisture stress, land-cover-specific LUE and temperature/CO2/respiration factors. The document gives PAR fraction 0.48 as its adopted mean, identifies fAPAR as unitless absorbed PAR fraction, and states LUE is land-cover-specific. This supports separating APAR, LUE and environmental scalars; it does not support a universal crop-independent RUE.
2. **FAO WaPOR Level-1 methodology**, section 2.2.4, pp. 46–49: fAPAR is the fraction of 400–700 nm PAR absorbed by the vegetation canopy; green fAPAR counts live leaves. WaPOR derives its fAPAR from NDVI through a direct relation to a global fAPAR product. This is not a validated HLS-specific fAPAR retrieval for KSC.
3. **NASA MODIS MOD17 Algorithm Theoretical Basis Document v3.0 (1999)**, section 2.1, pp. 5–6: APAR-to-productivity relationships vary among vegetation types and growth conditions; the document describes differences in maximum conversion efficiency and separates gross production from autotrophic respiration. This argues against assuming one globally transferable RUE.
4. **Blatchford et al. (2019), Remote Sensing of Environment 234, 111413**, DOI 10.1016/j.rse.2019.111413, section 2.2, Eq. (2)–(5): presents GPP as LUE × PAR × fAPAR with environmental scalars and notes LUEmax is crop-specific in agricultural applications. This is an independent review source supporting crop-specific efficiency and careful distinction among GPP, NPP, dry matter and yield.

The original Monteith paper was not directly inspected in this pass; its role is supported here through the FAO/NASA documents and the independent review. This dossier is a candidate research record, not an approval.
