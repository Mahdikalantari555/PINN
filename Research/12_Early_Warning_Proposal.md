# 12 — Proposal: Physics-Guided Early Warning for Sugarcane Stress / Growth Anomaly

**Date:** 2026-12-06
**Status:** DESIGN PROPOSAL ONLY (`[design-only]`). Not approved for implementation; no experiment run; claim ceiling **L2** until independent Stage-3 field validation exists.

---

## 1. Motivation & Operational Goal

Standard vegetation-index (`NDVI`) anomaly detectors are mostly **reactive**: `NDVI` drops only days to weeks *after* chlorophyll/leaf-area degradation, and saturates under dense sugarcane canopies (`LAI > 3–5`; Keating 1999 failure mode in `Papers/COMPREHENSIVE_READING_NOTES.md`, Bégué et al. 2010). Moreover, in the 490-field external study (`Research/README.md` Table 2, **E3**), the earlier `physics_hybrid` arm performed poorly on the gradual-growth-stall early-warning family (`0.116` detection with `65 d` delay vs `0.565` with `39 d` delay for the simple `E1_gdd_phase` baseline).

**Owner request (2026-12-06):** Register a dedicated **Early Warning** proposal that fits the staged data contract (`AGENTS.md`), uses physics-guided signals and causal phenology, handles irregular satellite revisit spacing $\Delta t$ (including transient 1-date stress events), runs on CPU, and outputs an interpretable pixel- and field-level score alongside timelines.

---

## 2. Strict Definition: Nowcast vs Early Warning (Anti-Leakage Rule)

Per `Research/08_Phenology_Module_Acceptance_Gate.md` (`AC-05`, `§2`), any retrospective smoothing or future-seeing posterior (`w_{1:T}`, `y_{t+1:T}`) disqualifies an early-warning claim. Every output must carry one of two explicit labels:

1. **`causal_nowcast_early` (at acquisition $t$):** Uses **only** satellite observations $y_{\le t}$ (with pre-observation prior $\gamma^{\text{prior}}_{i,t}$ using $y_{<t}$) and observed/analysis weather $w_{\le t}$. "Early" here means **pre-visual / pre-NDVI-collapse** (detecting stomatal, moisture, red-edge, or growth-rate slowdowns *before* gross greenness collapse).
2. **`true_forecast_risk` (between acquisitions, horizon $t \to t+h$):** Uses state $x_{t|t}$ plus **genuine issued forecast weather** $w^{\text{fcst}}_{t+1:t+h}$ (never historical reanalysis `ERA5` or `0h`-stitched initial hours masquerading as multi-day forecasts) to project atmospheric demand / water-deficit / growth-suppression risk before the next clear satellite pass arrives. Per `Open-Meteo` archive boundaries (`Research/13_`), fixed `1–7 d` lead-time archived forecasts (`Previous Runs API`, `ECMWF IFS HRES` 9 km) start **March 2024**, so genuine `true_forecast_risk` evaluation covers `2024-03..2025-12` (+ live Forecast API), while `2020–2023` reports `causal_nowcast_early` (`w_{\le t}`) or explicitly tagged `forecast_proxy_perturbed`.

---

## 3. Why Standard Multi-Pass Gates Fail Under Irregular $\Delta t$

A rigid rule requiring $\ge 2$ consecutive anomalous scenes fails when HLS cloud gaps stretch to 10–30 days: a brief irrigation delay or water-stress episode may appear in **only 1 image** before recovery. Instead, single-date evidence must be evaluated using **interval length $\Delta t$** and **physical cross-channel consistency**:

| Diagnostic cue | Missed thin cloud / shadow | Short-lived transient water stress |
|---|---|---|
| **Spatial pattern** | Isolated pixel or cloud-shaped edge artifact | Coherent sub-field cluster or whole-field/block response (two-level spatial check) |
| **Optical + SWIR** | Bright Blue/Red spike (cloud) or across-the-board NIR+SWIR drop (shadow) | NIR/Red-Edge slows or dips, `NDMI/SWIR` drops (leaf/canopy water loss) |
| **Thermal `lwir11` (L30)** | Drops sharply (**cold** cloud top) | Rises relative to cohort (**warmer** canopy, $\Delta T > 0$, from stomatal closure) |
| **Weather context (Stage 1)** | Independent of recent $\text{ET}_0/\text{VPD}$ load | Preceded by high $\text{ET}_0/\text{VPD}$ demand or heat surge |
| **Gap context $\Delta t$** | Small $\Delta t$ to clean flanking scenes with zero persistence | Large $\Delta t$ flanking window allows transient stress between passes |

---

## 4. Staged Architecture of the Early Warning Module

### Stage 0 — HLS Zarr Only (`hls_farms_subset_2020_2025.zarr`)
- **Biophysical continuous-time state-space dynamics (no discrete regime-switching label):** Propagate latent canopy vigor $B_{p,t} \in [0,1]$, smooth causal physiological progress $\phi_{p,t}$ ($\gamma^{\text{prior}}$ using only $y_{<t}$), latent stress attenuation state $s_{p,t}$, and gap-aware uncertainty $\sigma^2(\Delta t)$ explicitly over irregular intervals $\Delta t = t_k - t_{k-1}$ (no synthetic daily VI interpolation; see `Research/13_External_Search_Literature_Log.md` §2).
- **Pre-saturation & pre-visual optical/SWIR cues (no LAI required):**
  - `S30` Red-Edge (`rededge05/06/07`, e.g. `NDRE` / `CIRE`) for chlorophyll change above NDVI saturation;
  - `SAVI/EVI2` for early-stage growth slope $dB/dt$;
  - `NDMI/NDWI` (SWIR-based) for canopy moisture drop and harvest-residue separation (`SWIR` vs `NIR`);
  - `L30` `lwir11` cohort-relative $\Delta T$ (`G5`-gated) — specifically because stomatal closure heats leaves days before chlorophyll breaks down (opposite thermal sign to clouds).
- **Physics-informed innovation & two-level spatial coherence:** Negative state-space innovation (observed greenness/moisture falling behind biophysical expectation) weighted by $\Delta t$ and checked at two spatial scales (pixel anomaly computed vs own temporal/biophysical state first; local neighborhood used to suppress isolated 1-pixel noise without cancelling whole-field stress).
- **Fallow & harvest disturbance separation:** Low-vigor fallow/short green-up pulses (`spatial_check_191_192.md` lesson) are suppressed by developmental energy gating, and harvest/reset impulses (abrupt drop + SWIR residue signature within a valid thermal-age window) are modeled as management reset events rather than stress alerts.

### Stage 1 — Declared Weather Extension (e.g., Station or Open-Meteo `ERA5`/`ERA5-Land`/`IFS`)
Once declared with provenance (`AGENTS.md` §Data, `todo.md` §A):
1. **Thermal-time clock (`AGDD`):** Replaces/augments calendar `DAE` for winter slowdowns and staggered Khuzestan harvest dates, turning slope expectation into $\Delta \hat{V} / \Delta \text{AGDD}$ modulated by cardinal temperatures and atmospheric demand (`VPD`, `ET0`).
2. **Process stress prior ($K_s(t)$ / root-zone water balance):** Simple FAO-56 / AquaCrop-style soil-water depletion budget provides an exogenous risk score (`depletion > RAW` or cumulative $\text{ET}_0 - P$ anomaly) that operates *even across multi-week cloud gaps*.
3. **Optional `LST → CWSI_LST` (staying on MPC HLS without Level-2):** Apply Improved Mono-Window (Qin et al. 2001; Wang et al. 2015 for Landsat 8 Band 10) or Generalized Single-Channel (Jiménez-Muñoz et al.) to `L30` `lwir11` TOA BT using NDVI-derived emissivity $\varepsilon(\text{NDVI})$, near-surface air temperature $T_2$, and total column water vapor (`tcwv`) / humidity from weather data. **Mandatory caveats:** `lwir11` is 100 m TIRS resampled to 30 m (apply ≥1–2 px interior erosion); single-channel accuracy degrades when water vapor $w > 2\text{–}3\ \text{g/cm}^2$ in hot irrigated summers; no circular use of METRIC products; still `L2` proxy until Stage 3 validation.
4. **Forecast risk propagation:** Between acquisitions, combine current latent state + weather forecast `w_fcst` to output `true_forecast_risk` (`t → t+h`).

### Stage 2 — Declared Sentinel-1 (`VV/VH`) Extension
- Event-time SAR features (`VV`, `VH`, `VH/VV`, RVI/DPRVIc families) aligned per-orbit to bridge long optical cloud gaps and flag sub-canopy waterlogging / dielectric moisture shifts.

### Stage 3 — Field Ground Truth (If Acquired)
- Real irrigation delays, harvest dates, soil salinity (`ECe`), stalk/biomass or yield records convert L2 early-warning alerts into L3/L4 validation (evaluating true **lead time in days** prior to management log or visible damage).

---

## 5. Evaluation Protocol & Falsification (L2 Ceiling Until Stage 3)

Any early-warning prototype must be pre-registered against `todo.md` §A and evaluated on:
1. **Detection delay $\Delta_{\text{delay}}$ & early-stage AUPRC** on **gradual onset**, **transient 1-to-2-pass drought recovery**, and **sudden heat+VPD growth-stall** synthetic injections (distinct from pretext tasks).
2. **Negative controls:** isolated single-pixel cloud/shadow glitches (must be suppressed), winter slowdown (must not fire under `AGDD`), short fallow green-up (must stay suppressed), and harvest/reset impulses (must classify as harvest/reset via SWIR + age window, not stress).
3. **Mandatory ablations:** compare against `A2` (`DAE/AGDD` empirical baseline), optical-only without thermal/SWIR, rigid `≥2-pass` rule vs $\Delta t$-aware single-date coherence, and weather-forcing removal. **Falsification rule:** if early-warning physics/pre-visual terms fail to shorten detection delay or beat `A2` on held-out fields/years (fixing `E3` failure), reject the complex arm and report honestly.

---

## 6. Key Open Questions for Research & Supervisor Consultation

1. Can sugarcane's multi-date, plant-vs-ratoon, winter-slowdown calendar in Khuzestan be modeled causally without knowing variety (`CP69-1062` / `CP48-103` / `CP57-614`) and ratoon age per field?
2. Over Khuzestan summers (`tcwv` & irrigation humidity), what is the error floor of Improved Mono-Window `LST` on HLS `lwir11`, and is `ΔT` cohort-relative safer than absolute `CWSI_LST`?
3. What precision–lead-time trade-off (and alert budget per field-season) is acceptable to an agronomist / farm manager?
