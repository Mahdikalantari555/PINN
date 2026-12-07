# 19 — Open Questions (Tentative, Always Open)

**Date created:** 2026-12-07
**Status:** `OPEN` — **every answer below is TENTATIVE / non-definitive (`غیرقطعی`)**.
**Source of answers:** Owner responses via structured questions on 2026-12-07 (Q1–Q5 answered; Q6 answered later the same day — G1 Option A granted; Q7+ still open).
**Rule:** This document stays open permanently. Any answer may be revised later by the owner.
When an answer changes, update this file (date + reason), then update any dependent
document (`Research/18_`, `Research/20_`, `MEMORY.md`, `todo.md`) in the same commit.
Never treat a tentative answer as frozen pre-registration — frozen values live only in `Research/15_` §1.

> **Claim boundary:** `[design-only]`. Tentative answers do not fetch weather data by
> themselves and do not change the L2 ceiling. G1 was **granted 2026-12-07 (Option A)** —
> see `Research/20_G1_Authorization_2026-12-07.md`. Diagnostics still require the recorded
> scope and are not a `G2` verdict.

---

## Tentative answers (owner, 2026-12-07)

| ID | Question (from `Research/18_` §4 unless noted) | Tentative answer | Status | Revisit trigger |
|---|---|---|---|---|
| **Q1** | Stage-1 weather source: ERA5-Land (0.1°) + IFS (9 km) both, or IFS alone? | **Both** — ERA5-Land for full 2020–2025 coverage + IFS for `tcwv` / finer resolution | OPEN / TENTATIVE | Before any Stage-1 fetch; if API availability or cost changes |
| **Q2** | ET0: accept Open-Meteo `et0_fao_evapotranspiration` directly, or recompute FAO-56 PM from T2m/RH/radiation/wind? | **Use Open-Meteo ET0 directly** (`et0_fao_evapotranspiration`) | OPEN / TENTATIVE | Before Stage-1 tensor build; if transparency audit requires recomputation |
| **Q3** | Grid alignment: nearest station-to-field centroid vs bilinear over the 100×164 zarr grid? | **Nearest** (nearest-neighbour to field centroid / grid cell) | OPEN / TENTATIVE | Before Stage-1 tensor build (`Research/15_` §4 schema); if spatial representativeness review disagrees |
| **Q4** | Is Amir Kabir station data obtainable, or should reanalysis stand as sole Stage 1? | **Unknown** — recorded as `absent` until obtained and provenance-verified | OPEN / TENTATIVE | When station data is actually obtained (or confirmed unobtainable) |
| **Q5** | Scratch prototype scope (`scratch/`): synthetic-only, skeleton-only, or synthetic + local-ready? | **Synthetic results + local-ready** — run PISSM on synthetic data in sandbox for initial results, with code structured to run on the local zarr after G1 | OPEN / TENTATIVE | After supervisor feedback; if scratch results mislead, downgrade to skeleton-only |
| **Q6** | G1 authorization (`Research/18_` §5): (a) full D2–D8, (b) fetch-only, (c) defer both? | **Granted — Option A** (full read-only D2–D8 + Stage-1 fetch + signed G2 report), recorded 2026-12-07 in `Research/20_`. Execution still pending on the workstation; not a `G2` verdict | OPEN / GRANTED (2026-12-07) | If owner narrows scope to (b)/(c) or changes Q1–Q3 before execution; after D2–D8 report for the G2 decision |
| **Q7** | Supervisor summary format: update 16-slide deck, 1-page summary doc, or both? *(new, 2026-12-07)* | **Not answered yet** — scratch report (`scratch/results/scratch_report.md`) is the interim summary for owner review | OPEN | After owner reviews scratch results |
| **Q8** | Stage 2 (Sentinel-1) and Stage 3 (field records): pursue now or defer? *(from `todo.md` §C)* | **Deferred** (default; not explicitly answered) | OPEN / TENTATIVE | After G2 decision |

---

## How to revise an answer

1. Edit the row above: new tentative answer + date + one-line reason.
2. If the change affects G1 scope, weather fetch, or the tensor schema, also update
   `Research/18_Stage1_Weather_Fetch_Plan_and_G1_Request.md` §4/§5 and `MEMORY.md` §3.
3. Move nothing to `done.md` until the corresponding execution actually happens —
   a tentative answer is not a completed task.
4. Keep this file in `Research/` (numbered `19_`) so it stays visible next to
   `16_`, `17_`, `18_` and is never archived while questions remain open.

## Change log

| Date | Change |
|---|---|
| 2026-12-07 | Created. Q1=both, Q2=Open-Meteo ET0, Q3=nearest, Q4=unknown, Q5=synthetic+local-ready (all tentative, owner answers). Q6–Q8 open. Scratch prototype started in `scratch/` (synthetic, design-only, not G1). |
| 2026-12-07 | Q6 **answered by owner: Option A granted** (full read-only D2–D8 + Stage-1 fetch + signed G2 report), recorded in `Research/20_G1_Authorization_2026-12-07.md`. Q7–Q8 remain open. No execution in sandbox. |

**Artifact:** `/home/mahdi/RS/Thesis/PINN/Research/19_Open_Questions_Tentative.md`
