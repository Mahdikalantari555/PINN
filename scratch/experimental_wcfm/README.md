# WCFM — Weather-Conditioned, Crop-agnostic Foundation Model (EXPERIMENTAL)

> **Status: EXPERIMENTAL / PROPOSED (2026-12-10).** Not part of the PINN core, not in `ARCHITECTURE.md`'s component list,
> and nothing here may be cited as a thesis result. Kept in its own folder so it never mixes with the core.
> All repo rules still apply: AGENTS.md (Physics Integrity Gate), claim ceiling, no long training by agents
> (smoke + full command with manifest to the owner), every number with its split and the strongest baseline.
>
> **Agent rule for this folder:** when a decision needs the owner, ask through the agent's question UI tool
> (multiple choice with a recommended default), not inline in prose.

Literature: see `LIT_REVIEW.md` in this folder (36 works, 2026-12-10).
Advanced proposal: see `PROPOSAL_RADIANT.md` (physics/maths/agronomy synthesis, 2026-12-10; EXPERIMENTAL).

## 1. Idea (owner, 2026-12-09)
A model that learns **how vegetation behaves over time** from optical spectra + SAR + weather time series alone,
**without being told the crop or its cycle**. It becomes the base for downstream heads:
soil-moisture index (calibration), biomass (needs labels), and growth deficit:
- **temporal**: weaker than its own before/after;
- **conditional**: weaker than what the weather says it should be.
Until labels exist, both are *anomalies*, not *stress* (L2 wording).

## 2. Data
| Source | Role | Note |
|---|---|---|
| HLS v2 L30+S30 zarr (32 fields, 100x164 px, 2020-01-05..2025-12-30) | input tokens | `fmask` bit-packed; `lwir11` = TOA BT, not LST |
| **New: HLS over a few wheat and rice fields (Khuzestan)** | input tokens, cross-crop test | owner downloads; provenance must be declared before use (field polygons, dates, crop type per field from owner) |
| Open-Meteo era5 daily (Tmax/Tmin/Tmean, precip, ET0, Rs, wind) | conditioning | no causal dew point/VPD in archive yet (see Research/26, F9) |
| Sentinel-1 GRD RTC VV/VH (Stage 2) | input tokens | cloud-independent |
| METRIC ETaDaily | probe **target only** | never input |
| Farm polygons | free label for probe (farm vs non-farm) | |
| Cycle tables | **not used** | method is cycle-free by design |

Absent: harvest dates, irrigation logs, yield, soil/ECe, in-situ soil moisture, biomass.

**Data issue to check first:** the current zarr is an MPC *clear-scene* subset. If cloudy scenes were excluded upstream,
the cloud-robustness experiment (§4) needs the cloudy HLS scenes re-downloaded. Read `cloud_fraction`/`status` in the zarr.

## 3. Architecture (CPU-light)
1. **Tokens = one pixel acquisition** (not one day; ~100 tokens/year). Each token: harmonised reflectance bands + a few indices,
   `fmask` bits (as features, not as a filter), sensor id, S1 VV/VH if within ±6 d, and weather **aggregated since the previous
   acquisition** (sum GDD, sum Rs, sum ET0, sum precip, mean VPD), continuous time encoding in days.
2. **Encoder:** tiny continuous-time Transformer (Presto-like), d=64, 2–3 layers (order of a few hundred k parameters);
   alternative: GRU-D. Outputs `z_static` (8–16 dims, pixel "traits", constant over the season) and dynamic state `z_t`.
3. **Decoder = generic process core, same equation for every cover:**
   `dB/dt = r(z)·fAPAR(B)·Rs/Rs_ref·f_T(T; Tb(z), Topt(z))·f_W(D) − sen(z)·B`,
   parameters bounded by C3/C4 literature ranges (`Research/crop_params`). Planting/harvest/irrigation are **latent events**
   (state-jump probability; light switching model) — no cycle input. Small bounded residual, its share reported.
   Observation operators: B → bands/indices; (B, wetness) → VV/VH (water-cloud).
4. **Self-supervised objectives:** masked-acquisition reconstruction (random + 15–60 d blocks); weather-conditioned forecast
   16–32 d ahead; cross-sensor prediction (S1↔optical); physics residual with λ>0 (contract C1–C5).
5. **Downstream:** frozen encoder + small heads: gap-fill, ET emulation, cover clustering from `z_static`, soil-moisture index,
   biomass (when labels arrive), two anomaly maps (temporal, conditional) divided by the model's predictive σ.
6. **CPU budget:** daily Euler on the physics core vectorised over 365 steps; weather precomputed once per cell; float32,
   `torch.set_num_threads(8)`, batches of 512 pixels, sampled windows. Runtime to be measured by smoke test, not assumed.

## 4. Clouds — no scene filtering (owner requirement)
Target: **scenes with up to 30 % cloudy pixels enter the model unfiltered**; the model must detect and ignore contaminated
observations itself.
- **No hard filter at scene level.** Every acquisition becomes tokens; `fmask` bits (cloud, shadow, adjacent, cirrus) are
  given as *input features*, not used to drop data.
- **Learned quality head:** per token, predicts `p_contaminated`. Weak supervision from `fmask`, plus self-consistency
  (a token that disagrees with its neighbours in time *and* is bright in blue/cirrus/low in TIR is likely cloud). Dust/haze,
  which Fmask often misses in Khuzestan, is the main hidden risk.
- **Robust likelihood:** Student-t or heteroscedastic loss with learned per-token σ; reconstruction/forecast weighted by
  `1 − p_contaminated`, so cloud never becomes "growth signal" and never becomes "anomaly".
- **Augmentation:** synthetic contamination injected into clear scenes (thick cloud, thin cirrus/haze, shadow, dust spectra)
  at 0–30 % of a scene's pixels, spatially clustered like real clouds.
- **S1** fills cloudy periods (radar sees through cloud).
- **Anomaly guard:** a low-vegetation residual with cloud-like spectral signature is flagged *cloud*, not *deficit*.

**Evaluation (E-cloud):** gap-fill MAE and anomaly false-alarm rate vs injected scene cloud fraction 0/10/20/30 %, compared with
(a) fmask-filtered input and (b) calendar interpolation in the same harness. Also on real cloudy scenes with fmask withheld.
Success = degradation curve stays within a pre-registered tolerance up to 30 % (tolerance set before running).

## 5. Evaluation with current data
1. Gap-fill vs calendar interpolation (current reference MAE 0.0192, same harness).
2. Weather-conditioned forecast vs climatology and persistence.
3. Free probe: does `z_static` separate sugarcane / wheat / rice / non-farm without ever being told?
4. METRIC ET probe from frozen encoder vs ridge and the current ET PINN.
5. Spatial block held out + year 2025 held out.
6. Synthetic twin with known harvest and stress events: can the model separate harvest from deficit without a cycle input?
7. Ablations: no weather, no physics, no S1, no quality head, GRU-D vs Transformer.
8. E-cloud (§4).

## 6. Open decisions
- Wheat/rice field list and crop labels (owner).
- Whether cloudy scenes exist in the zarr or must be re-downloaded.
- Tolerance for E-cloud, fixed before the first run.

## 7. Next steps (when approved)
1. Data provenance for new fields + cloudy scenes.
2. Token builder (pixel × acquisition) with tests.
3. Synthetic twin + cloud injector with tests.
4. Smoke model + audit (`physics_audit.py`) before any training command is handed to the owner.

## 8. RADIANT files
- `PROPOSAL_RADIANT.md`: idea and rationale.
- `RELATED_WORK_RADIANT.md`: 24 closest works (2026-12-10).
- `SPEC_RADIANT.md`: implementation spec v0.1 (requirements, tests, gates R0–R6, kill criteria).
- Owner decision (2026-12-10): METRIC removed from loss **and** validation.
