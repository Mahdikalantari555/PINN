# RADIANT soil-water parameter ordering — evidence dossier

**Status:** structural parameter constraint; soil parameters remain uncalibrated priors.

## Scientific question
Can the learned volumetric soil-water thresholds represent a valid plant-available water interval?

## Definitions
- theta_FC: volumetric water content at field capacity [m3 m-3], upper limit of plant-extractable water.
- theta_WP: volumetric water content at permanent wilting point [m3 m-3], lower limit of plant-extractable water.
- TAW = 1000 * (theta_FC - theta_WP) * Zr [mm], with root depth Zr [m].

The required ordering is 0 <= theta_WP < theta_FC <= theta_sat. FAO AquaCrop defines total available water as water held between FC and PWP (Reference Manual v4.0, Ch. 3, Eq. 3.1c). Indicative values depend on soil texture and are not local measurements.

## Implemented parameterization
theta_WP = 0.04 + 0.18 * sigmoid(a)
theta_FC = theta_WP + (0.42 - theta_WP) * sigmoid(b)

This enforces strict ordering for finite raw parameters while preserving differentiability. The ranges are experimental priors already present in code, not locally measured soil characteristics. No minimum available-water interval is imposed because no local soil profile has been verified.

## Falsification tests
- Random raw draws satisfy bounds and strict ordering.
- Gradients are finite.
- Downstream water-stress calculations remain finite.
- Future calibration assesses identifiability; ordering alone does not establish identifiable soil parameters.

## Sources
- FAO AquaCrop Reference Manual v4.0, Ch. 3, Eq. 3.1c: https://www.fao.org/fileadmin/user_upload/faowater/docs/AquaCropV40Chapter3.pdf
- FAO soil moisture glossary: https://www.fao.org/4/Y4690E/y4690e04.htm

**Claim level:** structural numerical validity only; no calibrated soil hydraulics or crop-stress evidence.
