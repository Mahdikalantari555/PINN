# Research matrix — four papers → PINN work

**Purpose.** Convert the four papers in `Papers/` into decisions for the PINN line of this repo. This is a *design/gap matrix*, not a result table. Companion document: `Papers/COMPREHENSIVE_READING_NOTES.md` (all `[LIT]` claims are line-cited there).

**Status legend (our work, not the papers)**
- **ADOPT** — implementable with data already in contract.
- **ADAPT** — needs modification to fit our 32-field/30 m/label-free setting.
- **BLOCK** — needs data or scope that is `absent` under `PINN/AGENTS.md`; requires an explicit contract extension first.
- **REJECT** — conflicts with the Truthfulness Contract or the validation-ladder rules.
- **owner?** — requires a decision before implementation.


> **Status revision (owner, 2026-12-06, supervisor consultation):** rows that mark weather/AGDD and Sentinel-1 as `BLOCK` are superseded by the staged data contract in `AGENTS.md` — Stage 1 (declared weather) and Stage 2 (declared Sentinel-1) are admissible extensions when explicitly added and verified. The zarr remains the Stage-0 verified source; METRIC-as-input and field labels remain absent until separately declared.

**Claim legend.** `[LIT]` = reported by the paper; `[design-only]` = our proposal, not implemented; `[unvalidated]` = our current `cycles/` outputs; `absent` = not available in contract. No performance number in this file belongs to our fields.

---

## A. Design-dimension matrix

| Dimension | Keating 1999 | Vinayaka 2025 | Zhao 2025 | Cao 2026 | PINN decision |
|---|---|---|---|---|---|
| **A1 Target** | Simulate growth/yield pools; stress acts as rate suppression (`keating.txt:201-267`) | Detect/map water, salinity, N "stress" with indices + AI (`vinayaka.txt:33-60`) | VI *condition anomaly* at comparable stages; yield anomaly correlation (`zhao.txt:19-39`) | County yield regression with official labels (`cao.txt:31-52`) | **ADOPT** phase-aware anomaly as target; **REJECT** "stress detected" language before L4. No labels ⇒ target is deviation from a stage-matched reference, not diagnosis |
| **A2 Time axis** | Thermal time °C·d, base 9/opt 32/max 45 °C (`keating.txt:115-131`) | Mostly per-date or growth-stage descriptions; no single time axis | DOY vs DAE vs AGDD; AGDD wins (`zhao.txt:277-319, 677-699`) | Weekly steps matched to crop model; 20-week padded sequences (`cao.txt:217-227`) | **ADOPT** DOY→DAE with WISE-like green-up on our HLS. **BLOCK** AGDD: no Tair in contract (owner? declare extension). **ADAPT** thermal-time *proxy* only if declared process-constrained, never called observed GDD |
| **A3 Physical core** | RUE + Beer–Lambert k=0.38, C4 RUE 1.80/1.65 g MJ⁻¹, SWDEF factors, N dilution, stalk water (`keating.txt:183-226`) | Energy balance (SEBAL/METRIC/TSEB), CWSI, FAO-56 Kc (`vinayaka.txt:233-391`) | GDD accumulation; no crop growth model | Optimality GPP layers + carbon-balance LAI loss + prior loss (`cao.txt:237-311`) | **ADAPT** Keating's process set as differentiable constraints (residuals/penalties), not as labelled truth. **ADOPT** Cao's three-way embedding pattern (layers / residual loss / bounded priors) |
| **A4 Signals we have** | Needs Tair, soil water/N, management: mostly **absent** | Needs thermal/LST, Hyperion, soil ECe: **absent** (S1 is available in raw source) | HLS red/NIR/EVI2: **available**; Daymet/CDL/NASS: **absent** | ERA5-Land, MODIS FPAR/NDVI, soil grids, yield labels: **absent** | **ADOPT** HLS reflectance → EVI2/SAVI; S1 vv/vh from raw GeoTIFFs. **BLOCK** thermal/ET/CWSI (`lwir11` = TOA BT, not LST), weather, ECe, yield |
| **A5 Reference / baseline** | Calibrated on same 35 datasets; authors warn validity is population-limited (`keating.txt:77-93`) | Not applicable (review) | 5-year crop-masked mean, simple difference, anomaly at 30 m then aggregate (`zhao.txt:313-348, 403-406`) | Supervised by statistical yield (`cao.txt:198-207`) | **ADAPT** Zhao's baseline with our 6 years (2020–2025): exclude held-out year; crop mask = `Farms_subset.geojson` + 1 px erosion + `valid_frac`/Fmask. Simple difference only; no z-scores from 6 years |
| **A6 Architecture** | Deterministic simulator, no learning | Catalogued RF/SVR/CNN/UNet etc., no single recommended architecture | Signal processing + statistics | End-to-end LSTM-CNN + physical layers, dynamic parameters (`cao.txt:255-311`) | **design-only** start simple: process-derived features + shallow temporal model with residual penalties; add Cao-style physical layer only after L1 smoke |
| **A7 Splits / extrapolation** | No independent test set in modern sense (`keating.txt:82-93`) | Heterogeneous, mostly unreported splits | Leave-year 2023 evaluation implicit; explicit 2018–2022 baseline (`zhao.txt:482-485`) | Random 5-fold + leave-one-province (5) + leave-one-year (19), 7:3 train/val, no overlap (`cao.txt:312-328`) | **ADOPT** Cao's split trio: random (in-distribution), leave-one-field-out, leave-one-year-out. Hold out both L30/S30 of a dual date together; collapse/weight the 57 dual-sensor dates first |
| **A8 Evaluation reference** | Observed time-courses of LAI/biomass/sucrose/N (`keating.txt:324-350`) | Primary-study R², often no held-out detail | PhenoCam + 9 km CCI + county yield detrended (`zhao.txt:353-396`) | r/RMSE/NRMSE/MAE vs statistics (`cao.txt:320-328`) | **ADOPT** synthetic controlled deviations + spatial coherence + leave-field/year holdouts. **REJECT** CCI/yield proxies as ground truth — we have neither |
| **A9 Validation ladder** | L1-type, calibration-dependent — literature only | Mixed L1/L2 primary reports | L2–L3; L4 explicitly not established at 30 m (`zhao.txt:614-621`) | L3 for yield; not L4/L5 for stress | Our honest ceiling today: **L1 → L2**. `cycles/` boundaries stay `[unvalidated]`; no L4 claim without independent stress evidence |

---

## B. Extraction ledger — what we take, and the guard

| # | Paper | Transferable item (evidence) | Status | Guard / source |
|---|---|---|---|---|
| P1-1 | Keating | Thermal-time control of development; °C·d with base/opt/max (`keating.txt:115-131`) | ADAPT | Use as process constraint only; no Tair ⇒ do not call it observed GDD (`PINN/AGENTS.md` data contract) |
| P1-2 | Keating | Two-stage water stress factors, supply/demand ratio, different sensitivity of expansion vs photosynthesis (`keating.txt:201-238`) | ADOPT | This is the cleanest "physics-guided residual" candidate; do **not** map a single index to stress |
| P1-3 | Keating | Water deficit can *raise* sucrose and lower stalk water (`keating.txt:213-226, 261-267`) | ADOPT | Breaks any "low greenness = stress" heuristic; encode as process knowledge, not label |
| P1-4 | Keating | C4 RUE 1.80/1.65 g MJ⁻¹, k=0.38, critical N dilution curves (`keating.txt:183-197, 269-274`) | ADAPT | Published parameter values, not universal constants; authors restrict validity to calibration population (`keating.txt:82-93`) |
| P1-5 | Keating | Failure modes: late-season LAI>5, ratoon early growth, rainfed sucrose, lodging/stalk death (`keating.txt:326-339, 428-457, 530-534`) | ADOPT | Use as explicit exclusion/uncertainty regions in our anomaly interpretation |
| P2-1 | Vinayaka | Index inventory (Tables 1–3): SAVI/MSAVI, NDWI/NDII, CWSI formula families, red-edge N indices (`vinayaka.txt:233-391, 415-466, 493-591`) | ADAPT | Feature candidates only. Never treat index value as stress label |
| P2-2 | Vinayaka | Confounding warning: SWSI is salinity **and** water stress by construction (`vinayaka.txt:420-466`) | ADOPT | Supports our "disentanglement" premise: a single scalar cannot separate concurrent stresses |
| P2-3 | Vinayaka | Khuzestan salinity precedent (Hamzeh 2012/2013/2016; Alavi 2024; Soltanikazemi 2022) (`vinayaka.txt:874-886, 853-863, 980-985`) | ADAPT | Same geography, different data (Hyperion/Sentinel-2 + soil ECe + weather). Use as *design context*, not validation evidence |
| P2-4 | Vinayaka | Same-variety N-model R² can drop ~50% across sites/harvests (`vinayaka.txt:987-994, 996-1006`) | ADOPT | Strong argument for leave-field-out and leave-year-out tests in our work |
| P2-5 | Vinayaka | CWSI/ET route requires thermal + emissivity/weather (`vinayaka.txt:255-273, 795-833`) | BLOCK | `lwir11` is TOA BT not LST; weather `absent`. Needs contract extension, plus Fmask/cloud handling |
| P2-6 | Vinayaka | S1 dual-pol SAR index family (RVI/DPRVIc/DPSVI/DPDD) (`vinayaka.txt:363-391`) | ADAPT | S1 vv/vh exists in raw `mpc_clear_farms_subset_2020_2025`; must be aligned/collapsed with HLS dates |
| P3-1 | Zhao | WISE within-season green-up from 30 m HLS EVI2; ≤10-day usable observations sufficient (`zhao.txt:250-272`) | ADOPT | Direct fit to our HLS zarr; align to field mask and valid-fraction rules first |
| P3-2 | Zhao | DOY/DAE/AGDD comparison; AGDD > DAE > DOY (`zhao.txt:277-319, 677-699`) | ADOPT (DOY/DAE) / BLOCK (AGDD) | AGDD needs Daymet-like Tair, `absent` in contract (owner?) |
| P3-3 | Zhao | Anomaly computed at 30 m then spatially aggregated, to preserve pixel-level emergence (`zhao.txt:336-348`) | ADOPT | Our bbox-clipped zarr demands mask + 1 px erosion before any aggregation |
| P3-4 | Zhao | Simple difference rather than standardized anomaly with only 5 years (`zhao.txt:321-331, 403-406`) | ADOPT | We have 6 years; same reasoning applies — no z-scores |
| P3-5 | Zhao | Corrected alignment can *disagree* with the reference (2019 CCI) because observers use DOY (`zhao.txt:512-516`) | ADOPT | We have no reference labels; use spatial coherence + synthetic controls and disclose the limitation |
| P3-6 | Zhao | No field-scale ground truth; 9 km/county validation does not test 30 m (`zhao.txt:614-621`) | ADOPT | Caps our own claims at L2; never call 30 m maps "stress diagnosis" |
| P4-1 | Cao | Physics embedded in layers + loss + bounded priors, end-to-end (`cao.txt:237-311`) | ADOPT | This matches our repo's definition of physics-guided (process-constrained/residual), not PDE PINN |
| P4-2 | Cao | Dynamic, climate-conditioned physical parameters with prior-deviation loss (`cao.txt:289-302, 526-537`) | ADAPT | Authors call for identifiability/disentanglement work; start with static bounded parameters |
| P4-3 | Cao | Random / leave-one-province / leave-one-year split trio (`cao.txt:312-328`) | ADOPT | Map province→field, year→year; no spatial/temporal overlap; dual-sensor dates held out together |
| P4-4 | Cao | Ablations: remove physics ⇒ RMSE +21%; remove CNN ⇒ +11% (`cao.txt:556-589`) | ADOPT | Make module-removal ablations mandatory before any L2 claim |
| P4-5 | Cao | Mechanistic checks: carbon balance ~10% with physical loss; SHAP follows phenology (`cao.txt:445-473`) | ADAPT | Substitute our own checks: thermal-time monotonicity, VI envelope, residual distributions |
| P4-6 | Cao | Yield labels, ERA5-Land, MODIS FPAR, CO₂, ChinaCropPhen1km (`cao.txt:193-218`) | BLOCK | All `absent` in PINN contract; do not silently substitute proxies |

---

## C. Data-compatibility matrix (our side)

| Signal / artifact | In our contract? | Needed by | Implication |
|---|---|---|---|
| HLS L30+S30 surface reflectance, 30 m, 100×164, 2020-01-05…2025-12-30 | Yes (`../Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`) | Zhao EVI2; Vinayaka optical indices | Primary source. Apply `Farms_subset.geojson` + 1 px erosion, `valid_frac`/Fmask before aggregation |
| 57 dual L30/S30 same-day observations | Yes, but must be collapsed/weighted | Zhao daily interpolation; all index work | Collapse/weight; hold out **both** sensors together in splits; never double-count |
| HLS `lwir11` | Yes, but TOA brightness temperature, **not LST** | Vinayaka CWSI/ET/energy balance | BLOCK thermal stress indices; no emissivity/atmospheric correction available |
| Sentinel-1 GRD vv/vh | Yes, in raw source `../Data/mpc_clear_farms_subset_2020_2025/` | Vinayaka SAR indices | ADAPT: legitimate extension; needs date alignment with HLS |
| Air temperature / ERA5 / Daymet | **absent** | Keating thermal time; Zhao AGDD; Cao climate | BLOCK until owner declares contract extension |
| Soil ECe / salinity, irrigation, harvest, yield labels | **absent** | Vinayaka salinity/N studies; Cao yield | BLOCK; caps claim at L2 (no L4) |
| Official crop condition (CCI-like), county yields | **absent** | Zhao evaluation | BLOCK; cannot import their reference-based validation |
| Field polygons (32 farms) | Yes | Field masking and leave-field-out | Use for mask + 1 px erosion + grouping in splits |
| Cycle boundaries from `cycles/` | Produced but `[unvalidated]`; spatial checks contradict reviewed examples | Any stage alignment | ADAPT only as candidate segmentation; never as truth or as label source |

---

## D. Concrete design backlog `[design-only]`

Ordered; each item is a proposal, not committed work. Gates follow `PINN/AGENTS.md` (pytest + smoke before any longer run).

| Step | Action | Inputs | Papers | Gate / output |
|---|---|---|---|---|
| D0 | Decide scope extension: is weather/Tair added? Is S1 brought into the zarr workflow? | — | P1, P3, P4 | **owner?** — until decided, AGDD and energy-balance paths stay `BLOCK` |
| D1 | Freeze a masked, deduplicated analysis cube: field mask + 1 px erosion, `valid_frac`/Fmask, dual-date collapse, per-field flags | HLS zarr, `Farms_subset.geojson` | P3-3 | Deterministic manifest (seed, git SHA, paths); pytest for mask/collapse logic |
| D2 | Implement per-pixel green-up detector (WISE-like SG gap-fill + trend change) on EVI2/SAVI; output VE per field-year | D1 | P3-1 | Smoke on 2–3 fields; visual/spatial coherence audit; **not** a cycle label |
| D3 | Build DOY / DAE baselines: crop is uniformly sugarcane, so mask = field polygon; baseline = leave-year-out mean, simple difference | D1, D2 | P3-2, P3-3, P3-4 | Anomaly maps; no standardized anomaly |
| D4 | Define controlled synthetic deviations at matched stages (phenology shift, magnitude suppression, sensor dropouts) with fixed seeds | D1–D3 | P3, P4-3 | Synthetic set clearly labelled; guard against pretext/evaluation overlap |
| D5 | Process-constrained learner: Keating-style residual penalties (thermal-time progression, RUE/LAI envelope, water-supply/demand suppression) with bounded parameters | D1–D4 | P1-2, P1-3, P4-1, P4-2 | Unit tests for residual signs; smoke on 1 field-year; no yield target |
| D6 | Splits: random (reference), leave-one-field-out, leave-one-year-out; dual sensor dates together | D1–D5 | P4-3, P2-4 | Split hashes recorded; explicitly no overlap |
| D7 | Ablations: remove each physics term; remove S1; remove DAE alignment | D5, D6 | P4-4 | Mandatory before any L2 claim; report deltas, not just best score |
| D8 | Mechanistic audit: does learned response follow stage, not DOY? residual diagnostics; parameter-perturbation uncertainty | D5–D7 | P4-5, P3-5 | SHAP-equivalent or simpler sensitivity curves; disclose where alignment disagrees with coherence heuristics |
| D9 | Honest report: rung L1/L2 only; n fields, n years, seeds, git SHA, command, data paths, output paths; `absent` fields stated | all | AGENTS.md §2/§7/§8 | No "stress detected", no L4, no metric without provenance |

---

## E. Traps register (file:line of our contract + paper evidence)

| Trap | Contract | Paper evidence | Guard |
|---|---|---|---|
| Index magnitude presented as stress/diagnosis | `PINN/AGENTS.md` Truthfulness Contract; proxy rule in parent AGENTS | `vinayaka.txt:33-60`; `zhao.txt:86-103` | Call it anomaly/deviation until L4 |
| Cycle boundaries used as truth or labels | `PINN/AGENTS.md` §Scientific/Data Traps | — | Keep `[unvalidated]`; candidate segmentation only |
| `lwir11` treated as LST → CWSI/ET | `PINN/AGENTS.md` §Data | `vinayaka.txt:255-273, 795-833` | BLOCK; declare extension or drop |
| DOY anomaly read as condition anomaly | parent AGENTS proxy rule; `zhao.txt:86-103, 486-503` | `zhao.txt:512-516` | Align by stage (DAE) before differencing |
| AGDD added silently | `PINN/AGENTS.md`: weather absent unless added | `zhao.txt:275-311` | owner decision first; label as contract extension |
| Dual-sensor double counting / leakage across splits | `PINN/AGENTS.md` §Data | `zhao.txt:158-169` (L30+S30 fusion) | Collapse/weight 57 dual dates; hold out both sensors |
| bbox-clipped zarr treated as polygon-masked | `PINN/AGENTS.md` §Data | — | Apply geojson mask + 1 px erosion, `valid_frac`/Fmask |
| Circular validation (same perturbation as pretext and test) | parent AGENTS §8 | `cao.txt:312-328` (overlap-free LOO) | Separate pretext and evaluation perturbation families |
| Same-seed / single-split claims | parent AGENTS §8 | `cao.txt:312-328` | Multiple seeds; report mean ± std; n, dates, hashes |
| "Physics-guided" misrepresented as PDE PINN or as validation against model-derived products | `PINN/AGENTS.md` scope note | `cao.txt:120-145, 237-311` | Say process-constrained/residual; keep model outputs out of the reference |
| C3 equations applied to C4 sugarcane | — | `cao.txt:538-542`; `keating.txt:183-197` | Use C4 RUE/TUE from Keating if needed |

---

## F. Open questions for the owner

1. **Weather extension?** AGDD and any energy-balance/CWSI route need Tair (and emissivity for LST). Add ERA5/Daymet to the PINN contract, or stay with DOY/DAE only? ([BLOCK] in rows A2, P3-2, D0)
2. **S1 inclusion?** Pull vv/vh from `mpc_clear_farms_subset_2020_2025` into the analysis cube now, or keep it as a later ablation? (P2-6, D1)
3. **Baseline policy?** With 6 years (2020–2025), use leave-year-out 5-year mean per evaluation year (Zhao-style), or a fixed 2020–2024 baseline with 2025 as the single test year? (P3-4, D3)
4. **Green-up detector choice?** Reimplement WISE-like SG+MACD from `zhao.txt:250-272` on EVI2, or first test a simpler SAVI threshold and compare? (D2)
5. **Synthetic perturbation families?** Which controlled deviations are acceptable as L2 evidence without overlapping the pretext task? (D4, traps register)
6. **Claim ceiling sign-off?** Confirm that all outputs from this line are labelled L1/L2 until independent stress evidence exists. (A9, D9)

---

## G. Provenance

- Literature claims: line-cited in `Papers/COMPREHENSIVE_READING_NOTES.md`; full texts in `Papers/text/`.
- Our constraints: `PINN/AGENTS.md` (data contract, traps, verification gates) and `/home/mahdi/RS/Thesis/AGENTS.md` (truthfulness contract, validation ladder, review checklist).
- Nothing in this matrix has been executed. Every `[design-only]` item is a proposal. No metric, result, or label is asserted for our fields.
