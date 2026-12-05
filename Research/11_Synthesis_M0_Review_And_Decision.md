# 11 — Synthesis: M0 Answer Review and Decision

**Date:** 2026-12-05
**Status:** Review synthesis (research-only). No implementation authorized.
**Inputs:** `00_Knowledge_Source_PI_SSL_GRU_Vision.md`, `07_Technical_Review_v2.md`, `08_Phenology_Module_Acceptance_Gate.md`, `09_Research_Question_Prompt.md` (answer), `10_LLM_Handover_Prompt_PINN_M0.md` (answer), current data reality (HLS zarr + MPC raw S1; no METRIC/weather/labels).

## 1. Decision summary

**Accept as the M0 candidate direction, with revisions before any spec drafting.**

Accepted direction: a **process-constrained latent-growth state-space model** (PINN-inspired priors, not a PDE-solving PINN) with:
- relative latent greenness state `g = sigmoid(z)`;
- regime-ordered reference `z_ref(age)` conditioned on latent reset time `tau_c`;
- mean-reverting field deviation `u_f(t)` with gap-aware OU variance;
- event-time multi-sensor observation model (NDVI primary, L30 `lwir11` cohort-relative thermal anomaly, Sentinel-1 VH);
- explicit reset hypothesis (harvest/management) separate from anomaly;
- primary anomaly score = standardized negative deviation from an open-loop reference (A1), not innovation (A3).

Rejected as-is: any claim that this is a mechanistic crop/biomass model, any use of thermal as LST/CWSI, any use of S1/thermal as stress proof without G5 admission, any treatment of the 159-row cycle table as ground truth.

## 2. Why this answer is better than the previous one

| Topic | Previous answer (`09`) | New answer (`10`) | Assessment |
|---|---|---|---|
| PINN line | Deferred to empirical baseline first | M0 is process-constrained/PINN-inspired state-space | Matches owner decision |
| S1 | Excluded from first model | Included as event-time VH likelihood, admission-gated | Matches owner decision |
| L30 thermal | Cohort-relative difference, optional | Cohort-relative `lwir11` anomaly, unit-checked, admission-gated | Matches owner decision |
| Persistent anomaly absorption | Mentioned as M1 risk | Solved by design: A1 uses open-loop reference, not innovation | Strong improvement |
| Reset/harvest | Phase-reset mentioned | Explicit continue-vs-reset mixture with pending state and coherence rules | Strong improvement |
| Dual L30/S30 dates | Merge/collapse, hold out together | Same, plus conservative `rho=1` variance rule | Good |
| Uncertainty | Gap-dependent, decomposed | OU variance with saturation + phase/reset uncertainty | Good |
| Validation | G0-G5, injection, controls | Same plus reset-vs-anomaly confusion and channel-admission gate | Good |

## 3. What to keep (defensible)

- L2 claim boundary is explicit and repeated.
- O/D/M/A tagging makes evidence status auditable.
- `g=sigmoid(z)` gives bounded state with no absolute biomass claim.
- OU deviation gives gap-aware uncertainty that saturates at `sigma_inf`.
- A1 (open-loop reference deviation) is the right primary score for persistent anomalies.
- A3/PIT kept as diagnostics, not decision score.
- Thermal is scene-relative `DeltaT` (not absolute temperature, not LST/CWSI).
- S1 is event-time (not resampled to optical dates), per-orbit intercept, linear-power aggregation then dB, noise-floor censoring.
- Channel admission gate G5 prevents "added S1/thermal" from becoming unsupported evidence.
- Reset is a model state, not a validated harvest label; 159-row table is seed only.

## 4. Issues / required revisions

### R1 — Name the model honestly
The answer says "PINN/process-constrained" and also admits the ODE penalty becomes an OU prior in the parametric solution. Keep the implementation name **process-constrained state-space M0**. "PINN-inspired prior" is acceptable as explanation; "PINN" alone is overstated.

### R2 — `tau_c` identifiability is the central risk
`z_ref(age; theta_c)` depends on reset time `tau_c`, and `theta_c` is partly confounded with `tau_c`. With no validated cycle labels and only ~5 candidate cycles per field, alignment can absorb anomalies or create false phase errors. Revision: make G1 include `tau_c` posterior width/stability; require DOY+year-effect fallback (rung 2) when `tau_c` is ambiguous.

### R3 — Cohort-common term `c(t)` needs anti-leakage rule
`c(t)` is leave-field-out median of concurrent cohort deviations. Good start, but with 32 same-estate fields this can remove estate-wide real events and can be unstable when few fields are valid on a date. Revision: require minimum valid-field count for `c(t)`, log when `c(t)` is undefined/low-support, and report ablation without `c(t)`.

### R4 — Thermal/S1 causality is weaker than optical
`DeltaT` can respond to irrigation timing, wet soil, emissivity/background, and view geometry; VH can respond to soil moisture/row direction/orbit. The answer notes this, but the observation equations risk implying a clean canopy-state link. Revision: keep `kappa` and `b` as weak, admission-gated coefficients; never interpret their sign/magnitude physiologically.

### R5 — Reset blind spot must stay visible
A stress-driven total loss that reaches bare level is classified as reset. This is acceptable only if reported as a declared blind spot in every run summary and confusion checks (G4) include partial-vs-full-drop cases.

### R6 — Data-contract checks must be executable
Before modeling, verify: `lwir11` units/scale from source metadata (not assumed), `fmask` bit layout against HLS v2.0 spec, S1 processing level/units/orbit metadata, actual S1 scene count in manifest, farm pixel counts after erosion, and water-bit behavior over cane fields. No model run before these pass.

### R7 — Metric/threshold pre-registration is still missing
G0-G5 are structured but numeric thresholds are placeholders. Before any run: fix FAR target, coverage tolerance, MDM severity ladder, minimum valid-field count for `c(t)`, gap "not assessable" limit, S1 noise-floor rule, and G5 admission margin.

### R8 — Weather extension is secondary
The no-weather version is the default and correct for current data. ERA5 may explain year-to-year common variation but not field-level water/salinity cause. Any weather use is a contract extension.

## 5. Synthesized M0 spec (working)

### M0 name
Process-constrained latent-growth state-space M0 (PINN-inspired priors).

### Default inputs
- Optical: NDVI likelihood; SAVI/EVI2/NDWI/NBR as diagnostics.
- Thermal: L30 `lwir11` cohort-relative `DeltaT` (admission-gated).
- Sentinel-1: VH event-time likelihood (admission-gated), VV/VV-VH diagnostics.
- QA/support: `fmask`, valid fraction, pixel count, max gap, orbit/sensor IDs.

### State and score
- `z = z_ref(age,tau_c) + c(t) + u_f(t)`, `g=sigmoid(z)`.
- OU deviation `u_f` for gap-aware uncertainty.
- A1 primary score: standardized negative deviation from open-loop reference.
- A2 CUSUM for persistent evidence; A3 innovation/PIT diagnostics.

### Hard guards
- No future leakage.
- No same-day L30/S30 pseudo-replication.
- No thermal/S1 physiological claims.
- No reset interpreted as validated harvest.
- No stress/biomass/causal claim.

### Fallback ladder
1. Optical-only M0.
2. DOY/OU baseline without reset regime.
3. Empirical phase-aligned baseline.

## 6. Final result

**Result:** M0 candidate direction is scientifically promising for the available data and satisfies the owner's constraints (PINN not deferred, S1 included, `lwir11` included), but it is **not yet execution-approved**.

Execution approval requires pre-registered thresholds and completion of data-contract checks G0/R6.

## 7. Evidence and claim boundary

- **Evidence used:** owner vision note, v2 technical review, phenology acceptance gate, two LLM answers, local zarr/manifest data inspection.
- **Claim ceiling:** L2 only.
- **No new experiment was run.**
