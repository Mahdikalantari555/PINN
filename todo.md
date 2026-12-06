# TODO — PINN Research Workspace

**Updated:** 2026-12-06
**Scope:** Research-only. No implementation authorized. Claim ceiling L2.

## Current decision

- [x] Capture PI-SSL-GRU vision as knowledge source (`Research/00_Knowledge_Source_PI_SSL_GRU_Vision.md`).
- [x] Record "do not defer PINN; add S1; lwir11 can be scaled" owner decision.
- [x] Save LLM handover prompt and answer (`Research/10_LLM_Handover_Prompt_PINN_M0.md`).
- [x] Synthesize answer and record M0 candidate direction (`Research/11_Synthesis_M0_Review_And_Decision.md`).
- [x] Fix the data contract to the zarr alone and correct every document (owner decision 2026-12-06); S1, weather, METRIC, the 490-field archive and the raw MPC archive are out.
- [ ] Owner reviews synthesis and marks M0 direction as accept/revise/reject in `Research/10_...md` and `Research/11_...md`.

## M0 candidate (not execution-approved)

Process-constrained latent-growth state-space M0 (PINN-inspired priors): latent greenness `g=sigmoid(z)`, regime reference `z_ref(age,tau_c)`, OU deviation `u_f`, event-time NDVI + cohort-relative `lwir11` likelihood, reset hypothesis, A1 open-loop deviation score. Thermal is admission-gated (G5). (Corrected 2026-12-06: S1 is not in the zarr and is out of the data contract.)

## Next actions (ordered)

### A. Pre-registration (owner decisions, no code)
- [ ] Fix FAR target, coverage tolerance, MDM severity ladder, and detection-delay rule.
- [ ] Fix `c(t)` minimum valid-field count and gap "not assessable" limit.
- [ ] Fix the G5 admission margin for thermal (cross-sensor prediction + MDM non-degradation).
- [ ] Fix reset/harvest coherence rule and pending-state window.
- [ ] Fix `tau_c` ambiguity rule (when to fall back to DOY/OU baseline).
- [ ] Fix invariance/causality checks and split buffers.

### B. Data-contract verification (must pass before modeling)
- [ ] Verify HLS `fmask` bit layout against HLS v2.0 spec; confirm water-bit behavior over cane fields.
- [ ] Verify `lwir11` units/scale from the zarr's own attributes and by plausibility (the zarr carries no thermal unit); confirm the seasonal cycle after scaling.
- [x] Scene composition read from the zarr `time` coordinates: L30 315, S30 317, 57 dual dates (575 unique); checked 2026-12-06. The upstream manifest is not a data source.
- [ ] Verify farm pixel counts after 1 px erosion (and larger thermal erosion).
- [ ] Verify 57 L30/S30 same-day pair scatter and sensor offset.
- [ ] Verify gap distribution and valid-pixel fraction distribution; set G0 from distributions only.

### C. Research/spec drafting (after A+B)
- [ ] Draft M0 data-contract spec (zonal table schema, QA flags, support fields).
- [ ] Draft M0 model spec with equations, parameter table, identifiability status, and fallback ladder.
- [ ] Draft evaluation protocol (injection harness, controls, splits, G0-G5).
- [ ] Update OpenSpec change or create new M0-specific change in `PINN/openspec/`.

### D. Only if owner authorizes diagnostic code later
- [ ] Build zonal table and QC report (no model). 
- [ ] Run optical-only M0 diagnostic after G0 pass.
- [ ] Run injection/controls and G1-G4 checks.
- [ ] Test thermal admission (G5).

## Hard guards

- Single data source: the zarr. No METRIC, weather, S1, labels or cycle-truth assumptions.
- No stress/biomass/causal claims.
- No implementation in production repos from this workspace.
- No code/run before A+B checks are written and owner authorizes diagnostics.
