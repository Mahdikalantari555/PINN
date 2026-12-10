# RADIANT Event Semantics and Sugarcane Biomass-Pool Evidence

**Status:** literature-informed design note; not a calibration record  
**Date:** 2026-12-10  
**Scope:** event jumps, harvest bookkeeping, and the limits of the current aggregate-biomass state

## Findings

1. The APSIM-Sugarcane model does not represent the crop as one undifferentiated above-ground biomass pool. Its documented dry-matter pools include root, leaf, structural stem, cabbage, and sucrose. Senescent leaf/cabbage can remain attached or detach to surface residues, which are handled by a residue decomposition module.
2. APSIM describes radiation-use-efficiency-driven biomass accumulation, phenology-dependent partitioning, and limitations from temperature, soil water and nitrogen. A one-state RADIANT model cannot reproduce these partitioning and residue pathways merely by adding a fixed harvest jump.
3. Sugarcane trash is heterogeneous. Franco et al. report separate tops and dry-leaf fractions and show that their moisture and nutrient composition differ materially. Their results do not justify a universal 70% residue-return coefficient.
4. Harvest management varies (green harvest, trash retention/removal, burning, windrowing, collection). Therefore a single universal residue-return fraction is not defensible without local management records.

## Consequences for RADIANT

- The B state remains an aggregate above-ground canopy/biomass proxy. It must not be interpreted as stalk yield, sucrose yield, or total crop dry matter.
- canopy_removal_fraction and residue_return_fraction are now explicit bounded configuration parameters. Their defaults are placeholders for software experiments only; they are not calibrated sugarcane parameters.
- The R_brown state is a simplified dead/brown pool. Senescence now transfers live biomass into it and first-order decay removes mass explicitly. It does not distinguish attached senescent tissue, surface trash, roots, or residue decomposition compartments.
- planting and unknown event probabilities currently do not impose an arbitrary instantaneous biomass jump. Planting/ratoon establishment needs an explicit crop-cycle/stand-establishment state transition and supporting event semantics before it is activated.
- Do not use this model to estimate commercial cane yield or sucrose yield. HLS reflectance alone does not identify those pools.

## Recommended next model revision

Only if data and scope justify the additional complexity, introduce a hierarchical state vector with at least:
- live leaf/canopy pool,
- structural stalk pool,
- root pool,
- senescent leaf/cabbage pool,
- surface trash/residue pool.

Sucrose should be a separate pool only if there are suitable calibration/validation observations. Harvest should remove stalk and selected trash pools according to a management event, while senescence transfers live leaf/cabbage to litter. Residue decomposition should be a separate process, not an instantaneous arbitrary sink. Use APSIM as a process reference, not as ground truth.

## Sources

- APSIM Initiative. (2022). *APSIM Sugarcane model documentation*, version 2022.1. Sections 1.1–1.2 and 1.8 (biomass accumulation and partitioning). https://apsimdev.apsim.info/ApsimX/Releases/2022.1.21.7059/Sugarcane.pdf
- Franco, H. C. J., Pimenta, M. T. B., Carvalho, J. L. N., Magalhães, P. S. G., Rossell, C. E. V., Braunbeck, O. A., Vitti, A. C., Kölln, O. T., & Rossi Neto, J. (2013). Assessment of sugarcane trash for agronomic and energy purposes in Brazil. *Scientia Agricola*. https://www.scielo.br/j/sa/a/cxYbvx35jqnJJTFLrcfz9DL/?lang=en
- Basanta, M. V., et al. (2003). Management effects on nitrogen recovery in a sugarcane crop grown in Brazil. *Geoderma, 116*, 235–248. https://doi.org/10.1016/S0016-7061(03)00103-4

## Decision

Keep the current aggregate model small and clearly experimental. Preserve the harvest fractions as explicit configuration inputs, but do not claim the defaults are physically validated. A multi-pool sugarcane model is a distinct research increment and should be justified by data availability, not introduced solely to make the architecture look more mechanistic.
