# APSIM (Agricultural Production Systems sIMulator) — Deep Dive

**Date:** 2026-12-08  
**Status:** research/reading note — `[design-only]` for this project; grants nothing, changes no gate.  
**Claim ceiling:** **L2** unchanged. `G3` remains **FORBIDDEN** (`Research/23_G2_Owner_Decision_2026-12-08.md`).  
**Method & evidence base:** (i) `Papers/text/b-a-keating-1999-modelling-sugarcane-production-systems-I.txt` + `Papers/COMPREHENSIVE_READING_NOTES.md §1` (in-repo, primary APSIM-Sugarcane paper); (ii) GitHub: `APSIMInitiative/ApsimX` (repo metadata, `README.md`, `CITATION.cff`, `LICENSE.md`, `Models/Sugarcane/Sugarcane.cs`, `SugarcaneCultivar.cs`, `Models/Resources/Sugarcane.json`, `Models/Soils/**`, `Models/Management/**`, `Examples/Sugarcane.apsimx`, `Tests/Validation/Sugarcane/**`), `APSIM.DocsFiles` (validation-page HTML, e.g. `Validation/Sugarcane.html`, `Validation/SoilWater.html`; docs-version-control repo for `docs.apsim.info`), `APSIM710`, `ApsimOnR`, org repo list; (iii) bibliographic verification via web search (Holzworth 2014/2018 DOIs) and the `apsimx` CRAN package entry. The policy-blocked hosts `*.apsim.info` / `sciencedirect.com` were **not** fetched; every externally checkable fact below is tied to a primary artifact listed in §9.  
**Companion notes:** `Research/13_External_Search_Literature_Log.md` (general), `Research/23_G2_Owner_Decision_2026-12-08.md` (why we are looking at process models now).

---

## 1. What APSIM is — one paragraph

APSIM is a **farming-systems modelling framework** from Australia, operated by the APSIM Initiative (CSIRO, University of Queensland, Queensland DAF, NSW DPI and partners). It simulates the **soil–crop–pasture–livestock–management system end-to-end at daily time step**: crop growth/development from first principles (thermal time, radiation-use efficiency, water and nitrogen supply/demand balance), soil water and nitrogen balance, surface residue decomposition, and rule-based farm management (sowing, fertilising, irrigating, harvesting, ratooning). It is a *hypothesis machine*, not a calibrated oracle: its sugarcane module predicts biomass/yield/sucrose, not "stress" as a label. Its three decades of history run from **APSIM 7** (classic FORTRAN/C++, now `APSIM710` repo, archived-ish, last push 2024-02) to **APSIM Next Generation (ApsimX)** — a ground-up re-write in .NET/C# (`APSIMInitiative/ApsimX`), released Oct 2014, current and actively maintained (last push 2026-12-08).

Key references (verified):
- McCown, R.L. et al. 1996, **Agric. Syst. 50:255–271** — the original APSIM concept paper ("a novel software system … for model development, model testing, and simulation in agricultural systems research").
- Holzworth, D.P. et al. 2014, *Environ. Model. Softw.* 62:327–350 — **doi:10.1016/j.envsoft.2014.07.009** — the design/rationale of Next Generation (79 authors; the README's own "Publications" link).
- Brown, H.E. et al. 2014, *Environ. Model. Softw.* 62:385–398 — the **Plant Modelling Framework (PMF)** for building crop models (title verified via Holzworth 2018; DOI not verified — do not fabricate one).
- Holzworth, D. et al. 2018, *Environ. Model. Softw.* 103:43–51 — **doi:10.1016/j.envsoft.2018.02.002** ("APSIM Next Generation: Overcoming challenges in modernising a farming systems model"; cited in `CITATION.cff`).
- Keating, B.A. et al. 1999, *Field Crops Research* 61:253–271 — **APSIM-Sugarcane itself** (annotated in-repo: `Papers/text/b-a-keating-1999-modelling-sugarcane-production-systems-I.txt`).

## 2. Governance, licensing, availability

| Aspect | Fact (verified at source) |
|---|---|
| Source | GitHub org `APSIMInitiative`; Next Gen = `ApsimX` (2,061,359 KB; 222★/213 forks as of retrieval; 548 open issues; default branch `master`; C#/.NET; UI separated from models; Jenkins CI) |
| Licence | `ApsimX/LICENSE.md` = **General Use Licence Agreement** between State of Queensland (DAF), UQ, CSIRO (and partners) — a custom licence; downloads imply acceptance. "Open source … for **non-commercial use**" per the APSIM team's own 2022 ASA note; the GitHub licence is machine-read as `other`/`NOASSERTION`. Treat commercial/consulting use as **requiring explicit DAF/CSIRO permission**. |
| Distribution | Installers + date-versioned releases via the APSIM sites (current: `docs.apsim.info` documentation hosting per `APSIM.DocsFiles`; `apsimnextgeneration.netlify.app` cited in the CRAN package and ASA 2022 note). The GitHub repo itself carries **no GitHub releases** (`releases/latest` → null; `tags` are fossils from the classic era, e.g. `APSIM2014.10`/`BrasicaPhenology`). |
| Classic (APSIM 7.10) | `APSIMInitiative/APSIM710` (~1.85 GB, last push 2024-02-14) — legacy; sugarcane model lives on inside ApsimX as a **direct port** |
| Programmatic access | R: `apsimx` (CRAN **2.8.271**, 2026-07-13, GPL-3, DOI **10.32614/CRAN.package.apsimx**, by F. Miguez) — inspect/edit/run `.apsimx` (Next Gen JSON) and `.apsim` (classic XML) simulation files. `ApsimOnR` exists but is stale (pushed 2025-07). .NET `ApsimNG`/`APSIM.Cli` run headless; `Integration` via `APSIM.Server`/Docker (`APSIM.Docker`). **No Python binding provided by the initiative** — Python users go through CLI/R or re-implement (this project: gym-style re-implementation is banned as drift; see §7). |
| Documentation | In-code XML-doc comments are the *source of truth*; the site `docs.apsim.info` is generated from them (repo `APSIM.DocsFiles`, "version control of documentation files for https://docs.apsim.info"). In-sandbox the host was unreachable; behavioural/technical facts here are grounded in code + HTML validation pages committed to `APSIM.DocsFiles`. |

## 3. Architecture of the Next-Generation framework

`ApsimX` composition (verified from tree listings): `APSIM.Core`/`ApsimNG` (engine, GUI), `APSIM.Cli` (headless), `APSIM.Server`, `Models/` (~80 models), `Examples/`, `Tests/Validation` (103 validation suites; `Tests/Validation/Sugarcane`, `…/SoilWater` directly relevant). Simulation files are **`.apsimx` JSON documents**; the worked example `Examples/Sugarcane.apsimx` (27,800 B) shows the canonical tree:

```
DataStore (reporting DB) → Simulation → Weather (met) → Clock → SummaryFile (.db)
  └─ Zone "Field"
       ├─ Sugarcane (crop model + cultivar defaults Q117/Q117_ratoon)
       ├─ fertiliser (Fertiliser)
       ├─ Folder "Manager folder" → Manager scripts (C#/PMF) e.g. "SUGAR management"
       │     (planting_day 1-apr, plantlen 450 d, variety q117, sowing_depth 150 mm, …),
       │     "Fertilise on fixed date" (1-Sep, 200 …)
       ├─ SurfaceOrganicMatter (residue, trash retention/burn at harvest)
       ├─ Soil "Macknade 923 1R" (ll15/dul/sat layers, initial SWC, solutes NO3/NH4)
       └─ Report (columns × dates into DataStore) ; Graph (Cane Wt) …
```

Load-bearing facts for understanding what we'd be adopting:

1. **The crop model is not PMF.** The header of `Models/Sugarcane/Sugarcane.cs` (14,636 lines) states: *"Sugarcane model is ported from APSIM 7.10 and does not have a PMF structure. Default values for cultivars are based of Q117 and Q117_ratoon."* i.e. it is legacy science re-homed in the new runtime.
2. **Management is Turing-complete-ish.** `Manager` = user C# scripts executed at daily events (`[EventSubscribe]`-style PMF pattern); crop-stage events (`Sow`, `HarvestCrop`, `EndCrop`, `LodgeTheCane`, `HillUpTheSoil`, `BiomassRemovalComplete`) are callable from manager scripts; `Irrigation.cs` exposes amount/depth/duration/efficiency applied either on trigger or by rule; `RotationManager` handles multi-crop rotations; `RotationManager`/`FertiliserApplication*` for N.
3. **Water balance is swappable.** `Models/Soils/` contains the cascading `SoilWater` (CERES/PERFECT lineage; per-layer `swcon`; ll15/dul/sat), `WaterModel/` (Runoff, EvaporationModel, Saturated/Unsaturated/LateralFlow, …), an alternative **simultaneous-solution `SWIM`** model (`Models/Soils/SWIM`), `Waterlogging.cs`, `MultiPoreWater`, `SoilTemp`. The `Water` class stores initial/current profile water.
4. **Fertilisation N**: mass-flow + pseudo-diffusion uptake (van Keulen & Seligman 1987 as "surrogate for uncertainty"), CERES-type demand from critical/max/min tissue N curves — the APSIM textbook stress factor construction.
5. **Reporting**: `Report` writes arbitrary columns × scoping rules into a SQLite datastore; predicted-vs-observed analysis pages are auto-generated (HTML validation pages per suite, committed to `APSIM.DocsFiles`).
6. **Performance**: Next Gen is ~**10× faster** than 7.10 (ASA 2022 proceedings quoting the team; a 100-yr continuous-wheat run ≈ 4 s). CI gates changes on validations (acceptance = non-inferior RMSE/NSE/RSR; the developer must justify regressions) — i.e. validation-governed versioning.
7. **Docs are in code**: every model is documented via inline `///` markdown that becomes `docs.apsim.info` pages automatically; **Sugarcane.md-equivalent content is embedded at the top of `Sugarcane.cs`** (shown in Keating-consistent detail, §4).

## 4. The sugarcane model — what it actually computes (from `Models/Sugarcane/Sugarcane.cs` + `Resources/Sugarcane.json` + Keating 1999)

**State & time base.** Daily step; temperature estimated 3-hourly from a sine curve on Tmax/Tmin (Jones & Kiniry 1986 method); thermal time uses **base 9 °C / optimum 32 °C / max 45 °C** (sited to maize coefficients; sugarcane literature 8–15 °C; the 9 °C choice matches Inman-Bamber 1994 and Robertson 1998).

**Phenology — 6 stages:** `sowing → sprouting (lag 350 °C·d plant / 100 °C·d ratoon) → emergence → begin_cane → flowering → crop_end`. A 0.8 mm per °C·d emergence elongation assumed with adequate layer water. Emergence→stalk initiation is a genotype coefficient (1200–1800 °C·d). **Flowering is structurally present but deactivated** (physiological basis not understood; `crop_end` terminates).

**Canopy.** LAI = leaf area × stalk number (conceptual constant stalk number, default 10 stalks m⁻², with a calibrated **tillering factor** absorbing early tiller dynamics). Unfolded leaf appearance declines 80→150 °C·d (leaf 1→40). Annual senescence = **max** of four regulators: ageing (>13 fully-expanded green leaves/stalk), light competition (≥85% fIPAR), **water stress** (SWDEF_photo < 1.0), frost (10→100 % LAI/d from 0 → −5 °C).

**Radiation–biomass.** Beer–Lambert **k = 0.38** (Muchow 1994; Robertson 1996). **RUE = 1.80 g MJ⁻¹ plant / 1.65 ratoon** (field-calibrated upward), reduced outside 15–35 °C, zero at 5/50 °C.

**Partitioning.** Leaf/cabbage before stalk growth (1.7:1 ratio → 0.63 above-ground to leaves); afterwards 0.70 to **stem** (structural + **sucrose**, framework of Muchow 1996 / Robertson 1996). **Stem water 9 → 5 g H₂O g⁻¹** over life; **sucrose displaces 1 g H₂O per g deposited**; this is how cane fresh weight and CCS% are produced.

**Water deficit — the part we care most about.** Two **CERES/Ritchie-style SWDEF factors**:
- `SWDEF1` (photosynthesis), less sensitive to drying → scales RUE → transpiration demand,
- `SWDEF2` (expansion), more sensitive → scales daily expansion,
- Demand = **growth-rate / TUE**, with **TUE = 8 g kg⁻¹ at VPD 1 kPa**, declining linearly with VPD (Tanner & Sinclair) — vs 9 g kg⁻¹ for other C4.
- Potential soil water supply = root-weighted sum over profile layers (Monteith 1986 framework; extraction rate constants per layer); if supply < demand ⇒ SWDEF2 < 1 in proportion; actual uptake = min(potential, demand).
- Water stress also (a) lowers the stem-biomass threshold for sucrose onset and (b) shifts partitioning **toward sucrose** (`sugarcane.cs` line ≈ 130–135), and (c) induces senescence (above).
**Water excess:** root-zone-saturated fraction → **waterlogging factor** → RUE suppression; explicitly flagged **preliminary**, and no calibration dataset included waterlogging.

**Nitrogen.** Demand = max tissue N × biomass increment (+ accumulated deficit); critical leaf N (photo) 1.2→0.5 %, expansion 1.3→0.5 %, stem 1.5→0.5 %; uptake mass-flow + van Keulen pseudo-diffusion; luxury uptake via critical–max contrast; root death 17 % at harvest; root allocation 0.30→0.20 over life; SRL 18,000 mm g⁻¹; root front 15 mm d⁻¹.
**Variety:** currently only individual-leaf-area profile + stem sucrose partitioning distinguish varieties (NCo376/N14 distributions from Inman-Bamber & Thompson 1989; Q117/Q96 fitted to LAI time-course).
**Ratoon cycle:** model re-sows as ratoon after harvest unless `EndCrop`/`KillCrop`; all ratoons treated identically (no first/second-ratoon distinction; documented caveat).

**Validation (all we can honestly say).** Developed/calibrated on **35 treatment-datasets**, Australia/Hawaii/South Africa/Swaziland (19 irrigated; plant+ratoon; 5 varieties) — see Keating 1999, including its own honest limits: worse post-peak LAI (>5), Ayr early-ratoon over-prediction, Harwood spring regrowth over-prediction after cold lag, rainfed-treatment sucrose under-prediction (observed 0.54 g DW gDW⁻¹ beyond the model's stress-boost on partitioning), unvalidated waterlogging/flowering. **There is no independent hold-out**: calibration performance only (r²: LAI 0.79 abstract / 72 % body — internally inconsistent in the source, report both; green biomass 0.93; sucrose 0.83; N 0.86; fresh-cane RMSD 1.9 t ha⁻¹; LAI RMSD 0.08 (0–8)). In Next Gen the same datasets ship as the test suite `Tests/Validation/Sugarcane/` (10 `.met` weather files + `Sugarcane.apsimx` + `Observed/All_Observed.txt` — 200 observed rows incl. `Harwood 1993_94 Q117 P`, `Ingham 1992_93`, plant & 1R ratoons), with an explicit note **"Dataset 18 was not included as irrigation records were missing"** and harvest dates shifted +1 day vs observation (harvest executes at start-of-day). `Tests/Validation/SoilWater/` does the same for the soil routines. **Validation is thus calibration-population performance** — exactly the caveat Keating 1999 places on the model ("expected valid only for the same population of data used in development").

## 5. What APSIM is genuinely good at (i.e. what it could add here)

1. **Process-consistent drought storyline**: SWDEF/supply–demand gives a physically meaningful "water stress" trajectory for any weather series + soil + management — including our FAO-56/`s_prior` analogue, but mechanistically richer (integrates until soil → which layers dry, when RUE vs expansion switches).
2. **Scenario/attribution simulation**: plant vs ratoon, rainfed vs irrigated, lodging/hill-up/trash retention, N and ECe-ish management variants → produces *counterfactual* cane performance; useful for yield-gap and AWD analysis. For this estate (Khuzestan), the regional empirical literature already ranks **CWSI/water stress dominant (40.6 %)** over salinity (27.1 %) over age (9.0 %) for yield variance (Heidari Motlagh et al., Smart Agric. Technol. 14:102391, 2026 — in-repo); process simulation is the missing generative link in that chain.
3. **Synthetic-data generation**: `Tools/Scenario`-style factorials + `Sensitivity`/`Optimisation` models (Morris/Sobol/ANOVA wired as example `.apsimx`s) → ensembles of physics-consistent daily sugarcane trajectories. This directly addresses the two failing gates we just documented: **D3** (our synthetic DGP is too well-specified → coverage 1.000 > 0.98; APSIM-class misspecification would widen it honestly) and the **AC-20 ΔAUPRC saturation** (a non-saturating, physiologically meaningful benchmark ladder instead of amplitude-shift z-score injections).
4. **Forcing QA**: cross-check Open-Meteo ET₀/T/Precip against what APSIM would ingest (met format), and AGDD/base-temperature conventions (we already use Keating base 9 °C / AGDD clip lower bound 0 — consistent).
5. **Scientific governance**: validation-governed releases (RMSE/NSE/RSR non-regression), in-code generated docs, OpenSpec-style explicit limitation callouts (waterlogging/flowering unvalidated) — a template discipline worth mirroring, not a science you can inherit.

## 6. What APSIM will NOT give us

1. **A stress *label* or a detection method.** It simulates biomass/yield dynamics; extracting "water-stress alert for day t" requires additional definition and calibration against observations — exactly the hard part our G2 gates test.
2. **Independent validation on this estate.** We hold **no ll15/dul/sat profiles, no irrigation schedule, no variety/ratoon class/harvest dates** for the 32 fields. Keating's own validity bound is the calibration population; transposition to Khuzestan Vertisols with chaotic irrigation, without Stage-3 records, is a modelling *assumption*, not a result (L2 ceiling applies to any APSIM output here until Stage-3 anchoring).
3. **Independence from weather quality.** Open-Meteo IFS/ERA5-Land features are usable, but APSIM calibrations were built on station met files; systematic bias (VPD, radiation, rain interception) propagates non-trivially.
4. **Free licence-and-device deployment.** Custom General Use Licence (non-commercial orientation; commercial use needs DAF/CSIRO permission), .NET runtime hosting or wrapper (R `apsimx` is GPL-3, CLI/Docker path is practical), SQLite datastores; each `.apsimx` is a JSON file ≈ fitting an arrangement of models — hand-orchestration for 32 fields × scenarios is scriptable but real work.
5. **Resistance to "looks like skill" traps.** Predicted/observed plots on Australian/S African/Hawaii **calibration** datasets flatter; our failure mode from Research/21 (A2 saturating AUPRC 1.000) shows how easily benchmark "success" dissolves under honest gates. APSIM outputs are inputs to evaluation, never a verdict.

## 7. Implications for this project (honest, post-G2)

**Verdict of this review:** APSIM is the right *reference system* for the physics our PISSM approximates, and the best available *generator* of non-saturating stress storylines — but it is **not** a drop-in fix for the failing gates; it cannot certify this estate without Stage-3 data. Concretely:

1. **A2/AGDD alignment is confirmed, not superceded.** Our fallback already stands on Keating's base-9 °C thermal time; APSIM validates that choice (AGDD lower clip = 9 °C convention) — no change needed to the fallback.
2. **Potential role (each requires explicit owner authorisation before use, i.e. a new G-level record):**  
   (a) **D3 fix**: replace the too-clean synthetic DGP with an APSIM-driven cohort (rainfed + deficit-irrigation scenarios over 32 synthetic soils), pre-register coverage/bias evaluation — this is the honest response to Research/23 §3.2, not a relaxed band.  
   (b) **AC-20 benchmark re-registration**: APSIM-generated stress onsets (e.g. LAI decline beyond senescence expectation) as matched/**subtle** non-saturating injections for A2 vs any candidate detector; pre-register before unblinding.  
   (c) **Weak priors**: SWDEF_photo/SWDEF_expansion as *diagnostics* (never as gate inputs or truth) to test whether our residual-based PISSM ranks irrigated/stressed fields more coherently than chance on Stage-3-scale data.  
   (d) **Yield-gap/AWD framing** for the mill/estate stakeholder communication — only if Stage-3 records land.
3. **Blocked on estate data.** Without Stage-3 (irrigation events, harvest dates, ECe, variety, yield), any APSIM run on these 32 fields is an **unanchored scenario family** — legitimate as a synthetic probe, dishonest as an estate claim. The single highest-value action remains the pending owner decision: **request Stage-3 records** (Research/23 §4.1).
4. **Integration path, if authorised later:** build `.met` files from our fetched Open-Meteo hourly/daily series (nearest-centroid, as G1), generic Khuzestan soil profiles from published textures (to be sourced, not invented), run `Sugarcane.apsimx` × (plant/ratoon) × (rainfed/deficit/full) factorials headlessly (`ApsimNG CLI` or Docker; R `apsimx` for orchestration from R, or subprocess from Python), compare APSIM SWDEF/actual-transpiration against FAO-56 `s_prior` as a *cross-check only*, then a **separate pre-registered evaluation** — never touching the frozen D2–D8 gates.
5. **Cost estimate:** learning + harness + one scenario factorial ≈ 2–4 person-weeks and a Stage-3 fetch; value gated entirely on (3). Until then the deliverable remains **A2 + DOY/OU**, documented L2, G3 forbidden.

## 8. Alternatives considered for this project

| Option | Role vs this project | Verdict |
|---|---|---|
| **APSIM Next Gen (this review)** | Process benchmark/generator; CANNOT validate estate | adopt *only* as pre-registered synthetic probe after Stage-3 decision |
| **FAO AquaCrop** | Simpler water-driven biomass model; wide FAO-56/Khuzestan uptake (Abedinzadeh 1400, in-repo); open source-ish (free official use) | lighter path, less machinery; same anchoring problem; not better for our gate fix |
| **DSSAT/CaneCHOICE / CANEGRO** | Comparable sugarcane system model | no repo/licence advantage over APSIM; similar calibration-population limit |
| **FAO-56 Penman–Monteith + Kcb** (current `s_prior`) | Already implemented; wrong-but-transparent | keep as L2 deliverable; APSIM can only *audit* it |
| **Continue pure ML/anomaly detect (A2)** | Cheapest; honest L2 | **this is the current fallback** — see Research/23 |
| **Stage-3 acquisition first** | Irrigation/harvest/ECe/yield | **highest value**; unlocks L3 and any process-model legitimacy |

## 9. Sources (verified 2026-12-08)

**In-repo (primary):**
1. Keating, B.A., Robertson, M.J., Muchow, R.C. & Huth, N.I. 1999. Modelling sugarcane production systems. I. Development and performance of the sugarcane module. *Field Crops Research* 61:253–271. `Papers/text/b-a-keating-1999-modelling-sugarcane-production-systems-I.txt` + `Papers/COMPREHENSIVE_READING_NOTES.md §1`.
2. Vinayaka et al. 2025, *Front. Agron.* 7:1681294 — sugarcane AI/RS review incl. Khuzestan (Hakim Farabi) salinity mapping. `Papers/text/vinayaka-2025-harnessing-AI-remote-sensing-precision-sugarcane.txt`.
3. Abedinzadeh 1400 (1399 SH), AquaCrop-Sugarcane water optimisation review (incl. APSIM/SALTMED/DSSAT mentions). `Papers/text/abedinzadeh-1400-aquacrop-sugarcane-water-optimization.txt`.
4. Heidari Motlagh et al. 2026, *Smart Agricultural Technology* 14:102391 — 336-field Khuzestan sugarcane, CWSI/salinity/RF yield (R²=0.93). `Papers/text/heidari-motlagh-2026-sugarcane-yield-variability.txt`.
5. `Papers/PINN_RESEARCH_MATRIX.md` row P1-1…P1-4 (design-only physics candidates).

**GitHub (retrieved 2026-12-08; licensing/scope statements are quotas on the repos at retrieval time):**
6. `APSIMInitiative/ApsimX` — repo `repositories/33634731` (`default master`; pushed 2026-12-08): `README.md`, `CITATION.cff` (10.1016/j.envsoft.2018.02.002), `LICENSE.md` (General Use Licence — DAF/UQ/CSIRO), `Models/Sugarcane/{Sugarcane.cs,SugarcaneCultivar.cs,SugarcaneSpeciesConstants.cs}` (14,636-line port doc-comment = §4 above), `Models/Resources/Sugarcane.json` (default parameterisation; `crop_type=Sugarcane`, Q117-based), `Models/Soils/**` (`Soil.cs`, `Water.cs`, `WaterModel/**`, `SWIM/`, `Waterlogging.cs`), `Models/Management/{Irrigation.cs,Manager.cs,Fert*}`, `Examples/Sugarcane.apsimx` (+ its `Manager` C# scripts; stalk-length 450 d plant crop; `q117`; harvest + transpiration-gated management), `Tests/Validation/Sugarcane/{Sugarcane.apsimx,Observed/All_Observed.txt}` (200 obs rows; "Dataset 18 excluded (irrigation records missing)"; harvest +1-day shift), `Tests/Validation/SoilWater/`, `Models/Resources/*.json` crop parameter files (Barley…SweetPotato…`Sugarcane.json`).
7. `APSIMInitiative/APSIM.DocsFiles` — version control of docs for `docs.apsim.info` (146-entry tree); `apsim-docs-md/{Usage,Development,Install,Technical Info,User_tutorials}`; archived validation pages `apsim-docs-html/Validation/Sugarcane.html` (204 KB, reproduces the Keating-1999 overview + method notes), `…/SoilWater.html` (151 KB; SoilWater = CERES/PERFECT-lineage cascade with PERFECT-style residue/cover effects, drained-upper-limit/saturated lower-limit specification).
8. `APSIMInitiative/APSIM710` (classic; last push 2024-02-14; do not use for new work), `APSIMInitiative/ApsimOnR` (stale), `APSIMInitiative/APSIM.Docker`, `APSIM.HPC`, `APSIM.Client`, `APSIM.Server` (headless/cluster paths), `APSIM.RegistrationSystem`, `REMS`, `POAMA`.
9. Holzworth et al. 2014, *Environ. Model. Softw.* 62:327–350, doi:10.1016/j.envsoft.2014.07.009; Holzworth et al. 2018, *Environ. Model. Softw.* 103:43–51, doi:10.1016/j.envsoft.2018.02.002 — bibliographic data verified via web search (ScienceDirect/ACM/ASA-proceedings mirrors). Brown et al. 2014 PMF, *Environ. Model. Softw.* 62:385–398 (volume/page verified via Holzworth 2018 citation text; **DOI not independently verified** — left blank deliberately).
10. Holzworth, D., Huth, N. & Holzworth, D. 2022. *A New Generation of APSIM*. Australian Society of Agronomy 2022 proceedings (Geelong). https://agronomyaustraliaproceedings.org/images/sampledata/2022/TechnologyModellingAndCropSensing/ASAholzworth_d_509s.pdf — states: auto-generated documentation (`apsimnextgeneration.netlify.app/modeldocumentation`), all models validated & published, CI acceptance on **RMSE/NSE/RSR** non-regression, ~10× speed of Next Gen vs 7.10.
11. R/CRAN `apsimx` v2.8.271 (published 2026-07-13; GPL-3; DOI 10.32614/CRAN.package.apsimx; F. Miguez) — run/edit `.apsimx` & classic `.apsim` from R; `CRAN: reverse-imports pacu`.

**Explicitly NOT verified in-sandbox:** `docs.apsim.info` pages (host blocked), ScienceDirect PDFs (blocked), current installer URLs/licence text beyond the repo `LICENSE.md`, any claim about APSIM's use in Khuzestan (study §1 found none; Heidari Motlagh 2026 does not use APSIM).

**Implication for us:** APSIM's strengths (validated daily process physics; validation-governed release management; open-but-restricted licence; calibrated sugarcane defaults) are real but orthogonal to our L2 bottleneck (estate ground truth + non-saturating evaluation). Keep PISSM as research artefact, fallback stays `A2 / DOY-OU`; any APSIM engagement is a new, owner-gated, pre-registered sub-project — starting, if at all, from **Stage-3 records**.
