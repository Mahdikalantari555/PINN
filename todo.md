# TODO — PINN Research Workspace

**Updated:** 2026-12-05
**Scope:** Research-only. No implementation authorized. Claim ceiling L2.

## Current decision

- [x] Capture PI-SSL-GRU vision as knowledge source (`Research/00_Knowledge_Source_PI_SSL_GRU_Vision.md`).
- [x] Record "do not defer PINN; add S1; lwir11 can be scaled" owner decision.
- [x] Save LLM handover prompt and answer (`Research/10_LLM_Handover_Prompt_PINN_M0.md`).
- [x] Synthesize answer and record M0 candidate direction (`Research/11_Synthesis_M0_Review_And_Decision.md`).
- [ ] Owner reviews synthesis and marks M0 direction as accept/revise/reject in `Research/10_...md` and `Research/11_...md`.

## M0 candidate (not execution-approved)

Process-constrained latent-growth state-space M0 (PINN-inspired priors): latent greenness `g=sigmoid(z)`, regime reference `z_ref(age,tau_c)`, OU deviation `u_f`, event-time NDVI + cohort-relative `lwir11` + S1 VH likelihood, reset hypothesis, A1 open-loop deviation score. Thermal/S1 are admission-gated (G5).

## Next actions (ordered)

### A. Pre-registration (owner decisions, no code)
- [ ] Fix FAR target, coverage tolerance, MDM severity ladder, and detection-delay rule.
- [ ] Fix `c(t)` minimum valid-field count and gap "not assessable" limit.
- [ ] Fix S1 noise-floor rule and G5 admission margin (cross-sensor prediction + MDM non-degradation).
- [ ] Fix reset/harvest coherence rule and pending-state window.
- [ ] Fix `tau_c` ambiguity rule (when to fall back to DOY/OU baseline).
- [ ] Fix invariance/causality checks and split buffers.

### B. Data-contract verification (must pass before modeling)
- [ ] Verify HLS `fmask` bit layout against HLS v2.0 spec; confirm water-bit behavior over cane fields.
- [ ] Verify `lwir11` units/scale from source metadata; confirm seasonal plausibility after scaling.
- [ ] Verify S1 VH/VV processing level (DN/linear sigma0/dB), grid/resolution, orbit/direction metadata.
- [ ] Verify manifest composition (996 rows total; actual L30/S30/S1 counts).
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
- [ ] Test thermal then S1 admission (G5).

## Hard guards

- No METRIC/weather/labels/cycle-truth assumptions.
- No stress/biomass/causal claims.
- No implementation in production repos from this workspace.
- No code/run before A+B checks are written and owner authorizes diagnostics.
