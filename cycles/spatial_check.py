#!/usr/bin/env python3
"""Spatial-coherence check for the suspect cycle boundaries of fields 191/192.

The question (owner, 2026-12-05): did the greenness drops that the SAVI-led
detector turned into cycle boundaries also occur in the pixels *around* those
two farms?  If yes, a regional driver (management calendar, weather, or a
shared processing issue) is plausible; if no, the event is local to the farm.

This script is a READ-ONLY analysis of the HLS zarr.  It does not label stress,
does not claim harvest, and does not change any cycle table.  NDVI/SAVI are
computed exactly as in extract_cycles.py (median reflectances per zone, same
QA, same formulas), so the numbers are directly comparable to the panels.

Outputs (in PINN/cycles/):
  spatial_check_191_192.parquet  per-scene per-zone observations + baselines
  spatial_check_191_192.png      maps + zone time series at the suspect dates
  spatial_check_191_192.md       human-readable findings and honest limits

Run:
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 PINN/cycles/spatial_check.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import geopandas as gpd  # noqa: E402
import zarr  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
from scipy.ndimage import binary_dilation, binary_erosion  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/mahdi/RS/Thesis")
IMPL_SRC = ROOT / "thesis_implementation" / "src"
BACKEND = ROOT / "thesis_implementation" / "cropstress_agent" / "backend"
for _p in (str(HERE), str(IMPL_SRC), str(BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.science.qa import default_config, valid_mask  # noqa: E402

ZARR = ROOT / "Data" / "Processed" / "satellite" / "hls_farms_subset_2020_2025.zarr"
ROI = ROOT / "Data" / "RoI" / "Farms_subset.geojson"
CYCLES = HERE / "cycles_hls_32.parquet"
QA_MODE = "strict_cloud"
EPS = 1e-8
TARGETS = (191, 192)
# Owner-mentioned months, used only for orientation; the exact dates analysed
# below come from the cycle parquet (the actual detector boundaries).
OWNER_MONTHS = {191: ["2022-11", "2023-05", "2024-06"],
                192: ["2021-05", "2021-11", "2023-02", "2023-10", "2024"]}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "README.md"):
        h.update(str(f.relative_to(path)).encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest()


def safe_index(num: np.ndarray, den: np.ndarray, lo: float, hi: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / (den + EPS)
    return np.clip(out, lo, hi)


# --------------------------------------------------------------------------- #
# Zones
# --------------------------------------------------------------------------- #


def build_zones(grid: dict) -> tuple[dict[str, np.ndarray], dict]:
    gdf = gpd.read_file(ROI).to_crs("EPSG:32639")
    shape = tuple(int(v) for v in grid["shape"])
    transform = Affine(*grid["transform"])
    raw_labels = rasterize(
        [(geom, int(fid)) for fid, geom in zip(gdf["OGC_FID"], gdf.geometry)],
        out_shape=shape, transform=transform, fill=0, all_touched=False, dtype="int32",
    )
    fids = sorted(int(v) for v in gdf["OGC_FID"])
    raw = {fid: raw_labels == fid for fid in fids}
    eroded = {}
    for fid in fids:
        er = binary_erosion(raw[fid], structure=np.ones((3, 3), bool), border_value=0)
        eroded[fid] = er if er.any() else raw[fid]
    any_field = np.zeros(shape, bool)
    for m in raw.values():
        any_field |= m

    zones: dict[str, np.ndarray] = {}
    meta: dict = {}
    struct = np.ones((3, 3), bool)
    for fid in TARGETS:
        near = binary_dilation(raw[fid], structure=struct, iterations=3)
        neighbor_ids = sorted(k for k in fids if k != fid and (near & raw[k]).any())
        # Corridor pixels: within 7 px of the farm but outside every farm polygon.
        ring = binary_dilation(raw[fid], structure=struct, iterations=7) & ~any_field
        zones[f"field_{fid}"] = eroded[fid]
        zones[f"gaps_around_{fid}"] = ring
        for nid in neighbor_ids:
            zones[f"neighbor_{nid}_of_{fid}"] = eroded[nid]
        others = [k for k in fids if k not in neighbor_ids and k != fid]
        reg = np.zeros(shape, bool)
        for k in others:
            reg |= eroded[k]
        zones[f"regional_excl_{fid}"] = reg
        meta[str(fid)] = {
            "farm": str(gdf.loc[gdf.OGC_FID == fid, "Farm"].iloc[0]),
            "n_field_pixels": int(eroded[fid].sum()),
            "n_gap_pixels": int(ring.sum()),
            "neighbor_fids": neighbor_ids,
            "n_regional_pixels": int(reg.sum()),
        }
    return zones, meta


# --------------------------------------------------------------------------- #
# Scene extraction
# --------------------------------------------------------------------------- #


def scene_series(zones: dict[str, np.ndarray], qa_cfg) -> tuple[pd.DataFrame, dict]:
    groot = zarr.open_group(str(ZARR), mode="r")
    grid = dict(groot.attrs["grid"])
    transform = Affine(*grid["transform"])
    rows: list[dict] = []
    scene_meta: list[dict] = []
    for product in ("L30", "S30"):
        g = zarr.open_group(str(ZARR / product), mode="r")
        bands = [str(b) for b in g["bands"][:]]
        idx_red, idx_nir = bands.index("red"), bands.index("nir08")
        dates = [str(d)[:10] for d in g["dates"][:]]
        for i, date in enumerate(dates):
            cube = np.asarray(g["data"][i], dtype=np.float32)
            fmask = np.asarray(g["fmask"][i])
            valid = valid_mask(fmask, qa_cfg)
            red, nir = cube[idx_red], cube[idx_nir]
            finite = np.isfinite(red) & np.isfinite(nir)
            usable = valid & finite
            scene_meta.append({
                "product": product, "date": date,
                "item_id": str(g["item_id"][i]),
                "n_valid_total": int(usable.sum()),
            })
            for zname, mask in zones.items():
                sel = mask & usable
                nv = int(sel.sum())
                if nv == 0:
                    ndvi = savi = np.nan
                else:
                    rm = float(np.median(red[sel]))
                    nm = float(np.median(nir[sel]))
                    ndvi = float(safe_index(nm - rm, nm + rm, -1.0, 1.0))
                    savi = float(safe_index(1.5 * (nm - rm), nm + rm + 0.5, -1.5, 1.5))
                rows.append({
                    "product": product, "date": date, "zone": zname,
                    "n_valid": nv, "n_pixels": int(mask.sum()),
                    "valid_frac": nv / int(mask.sum()) if mask.sum() else np.nan,
                    "ndvi": ndvi, "savi": savi,
                })
    return pd.DataFrame(rows), {"grid": grid, "transform": list(grid["transform"]),
                               "scenes": scene_meta}


def add_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Seasonal (same DOY, other years) and local (±45 d, same year) references."""
    df = df.copy()
    dt = pd.to_datetime(df["date"])
    df["year"] = dt.dt.year
    df["doy"] = dt.dt.dayofyear
    out = []
    for zone, sub in df.groupby("zone", sort=False):
        sub = sub.sort_values("date").reset_index(drop=True)
        seas, local = [], []
        for _, r in sub.iterrows():
            other_years = (sub["year"] != r["year"]) & (abs(sub["doy"] - r["doy"]) <= 20)
            same_year = (sub["year"] == r["year"]) & (abs(sub["doy"] - r["doy"]) <= 45)
            seas.append(float(sub.loc[other_years, "ndvi"].median()))
            local.append(float(sub.loc[same_year, "ndvi"].median()))
        sub["seasonal_ndvi_ref"] = seas
        sub["local_ndvi_ref"] = local
        sub["d_ndvi_seasonal"] = sub["ndvi"] - sub["seasonal_ndvi_ref"]
        sub["d_ndvi_local"] = sub["ndvi"] - sub["local_ndvi_ref"]
        out.append(sub)
    return pd.concat(out, ignore_index=True).drop(columns=["year", "doy"])


# --------------------------------------------------------------------------- #
# Event-window analysis (the actual answer to the owner's question)
# --------------------------------------------------------------------------- #


def event_windows(df: pd.DataFrame, events: dict[int, list[str]],
                  zmeta: dict) -> pd.DataFrame:
    """Trough-centred drop comparison at each boundary, per zone.

    A detector boundary often sits *at* the low point, so a pre/post split on
    the boundary date itself misses the drop.  For each boundary we find the
    target farm's lowest observed NDVI in [d-60, d+90] — that is the drop event
    — then compare each zone's median NDVI before it ([trough-60, trough-10])
    and at/after it ([trough, trough+30]).  ``returned_to_pre_by_90d`` records
    whether the farm regained its pre-drop level within 90 days — the "drop then
    recovery" pattern the owner flagged.
    """
    d = df.copy()
    d["dt"] = pd.to_datetime(d["date"])
    # one NDVI value per date and zone (dual-sensor dates averaged)
    per_day = d.groupby(["zone", "date"], as_index=False)["ndvi"].mean()
    per_day["dt"] = pd.to_datetime(per_day["date"])
    rows: list[dict] = []
    for fid, dates in events.items():
        nbs = zmeta[str(fid)]["neighbor_fids"]
        tz = f"field_{fid}"
        tdays = per_day[per_day.zone == tz]
        zones = ([tz, f"gaps_around_{fid}", f"regional_excl_{fid}"]
                 + [f"neighbor_{n}_of_{fid}" for n in nbs])
        for day in dates:
            d0 = pd.Timestamp(day)
            win = tdays[(tdays.dt >= d0 - pd.Timedelta(days=60)) &
                        (tdays.dt <= d0 + pd.Timedelta(days=90))]
            if win.empty:
                continue
            trough = win.loc[win.ndvi.idxmin(), "dt"]
            pre = (per_day.dt >= trough - pd.Timedelta(days=90)) & \
                  (per_day.dt <= trough - pd.Timedelta(days=10))
            post = (per_day.dt >= trough) & (per_day.dt <= trough + pd.Timedelta(days=30))
            post90 = (per_day.dt >= trough) & (per_day.dt <= trough + pd.Timedelta(days=90))
            for z in zones:
                zs = per_day[per_day.zone == z]
                a = zs.loc[pre, "ndvi"]
                b = zs.loc[post, "ndvi"]
                c = zs.loc[post90, "ndvi"]
                pre_peak = float(a.max()) if len(a) else np.nan
                pre_med = float(a.median()) if len(a) else np.nan
                post_v = float(b.median()) if len(b) else np.nan
                rows.append({
                    "target_field": fid, "boundary_date": day,
                    "trough_date": str(trough.date()), "zone": z,
                    "zone_type": ("target" if z == tz else
                                  "gaps" if z.startswith("gaps_") else
                                  "regional" if z.startswith("regional_") else "adjacent"),
                    "n_pre_scenes": int(len(a)), "n_post_scenes": int(len(b)),
                    "ndvi_pre_peak": pre_peak, "ndvi_pre_median": pre_med,
                    "ndvi_post": post_v,
                    "delta_drop": post_v - pre_peak,
                    "returned_to_pre_by_90d": bool(len(c) and pre_peak - float(c.max()) <= 0.05),
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def render_figure(df: pd.DataFrame, zones: dict, targets: dict[str, dict],
                  events: dict[int, list[str]], out_path: Path) -> None:
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], hspace=0.34, wspace=0.24)
    # (a) zone time series for each target field
    for col, fid in enumerate(TARGETS):
        ax = fig.add_subplot(gs[0, col])
        zs = ([f"field_{fid}", f"gaps_around_{fid}"]
              + [k for k in zones if k.startswith(f"neighbor_") and k.endswith(f"_of_{fid}")]
              + [f"regional_excl_{fid}"])
        for z in zs:
            sub = df[df.zone == z].sort_values("date")
            ax.plot(pd.to_datetime(sub.date), sub.ndvi, lw=1.0, alpha=0.85, label=z)
        for d in events[fid]:
            ax.axvline(pd.Timestamp(d), color="k", ls="--", lw=0.8, alpha=0.7)
        ax.set_title(f"Field {fid} ({targets[str(fid)]['farm']}) — NDVI by zone")
        ax.set_ylim(-0.1, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6, loc="lower left", ncol=2)
    # (b) maps of the analysed dates, one row of small multiples per field
    axm = fig.add_subplot(gs[1, :])
    palette = {"field": "#d73027", "neighbor": "#4575b4", "gap": "#fdae61"}
    patches = []
    for fid in TARGETS:
        for z, mask in zones.items():
            if not (z.endswith(f"_{fid}") or z.endswith(f"_of_{fid}")):
                continue
            if z.startswith("field_"):
                color = palette["field"]
            elif z.startswith("gaps_"):
                color = palette["gap"]
            else:
                color = palette["neighbor"]
            ys, xs = np.nonzero(mask)
            if len(xs) == 0:
                continue
            axm.scatter(xs, ys, s=1.2, c=color, marker="s",
                        label=f"{fid}: {z}" if not any(p.get_label() == f"{fid}: {z}" for p in patches) else None)
    axm.set_title("Zone masks on the HLS grid (red = target farm, blue = adjacent farms, orange = between-field gaps)")
    axm.set_xlabel("x (30 m pixel index)")
    axm.set_ylabel("y (30 m pixel index)")
    axm.legend(fontsize=6, loc="upper right", ncol=3)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def render_zoom(df: pd.DataFrame, zmeta: dict, out_path: Path) -> dict[str, pd.DataFrame]:
    """The two owner-named dips, at scene resolution, next to adjacent farms."""
    windows = [(191, "2022-10-01", "2022-12-31"),
               (192, "2021-04-20", "2021-06-30")]
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.2))
    parts: dict[str, pd.DataFrame] = {}
    for ax, (fid, lo, hi) in zip(axes, windows):
        zs = ([f"field_{fid}"] + [f"neighbor_{n}_of_{fid}"
                                  for n in zmeta[str(fid)]["neighbor_fids"]])
        sub = df[(df.zone.isin(zs)) & (df.date >= lo) & (df.date <= hi)]
        piv = sub.pivot_table(index="date", columns="zone", values="ndvi", aggfunc="mean")
        parts[f"{fid} {lo} → {hi}"] = piv
        for col in piv.columns:
            ax.plot(pd.to_datetime(piv.index), piv[col], marker="o", ms=2.5,
                    lw=1.1, label=col.replace(f"_of_{fid}", ""))
        ax.set_title(f"Field {fid}: {lo} → {hi} (scene-level NDVI)")
        ax.set_ylim(0, 0.85)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return parts


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    qa_cfg = default_config("hls_fmask_v2", qa_filter_mode=QA_MODE)
    groot = zarr.open_group(str(ZARR), mode="r")
    zones, zmeta = build_zones(dict(groot.attrs["grid"]))
    raw, meta = scene_series(zones, qa_cfg)
    df = add_baselines(raw)

    cyc = pd.read_parquet(CYCLES)
    events: dict[int, list[str]] = {}
    for fid in TARGETS:
        sub = cyc[cyc.field == fid]
        dates = sorted(set(str(x)[:10] for x in sub.boundary_start_date.dropna())
                       | set(str(x)[:10] for x in sub.boundary_end_date.dropna()))
        events[fid] = [d for d in dates if d >= "2021-01-01"]

    # Observation rows at each detected boundary date (±4 days: scenes are not daily).
    ids = {(m["product"], m["date"]): m["item_id"] for m in meta["scenes"]}
    sel = []
    for fid, dates in events.items():
        for d in dates:
            dt = pd.Timestamp(d)
            for z in [f"field_{fid}", f"gaps_around_{fid}", f"regional_excl_{fid}"] + [
                k for k in zones if k.endswith(f"_of_{fid}")]:
                sub = df[(df.zone == z) & (abs(pd.to_datetime(df.date) - dt) <= pd.Timedelta(days=4))]
                for _, r in sub.iterrows():
                    sel.append({
                        "target_field": fid, "owner_month_hint": ", ".join(OWNER_MONTHS[fid]),
                        "boundary_date": d, "scene_date": r.date, "product": r["product"],
                        "zone": z, "ndvi": r.ndvi, "savi": r.savi,
                        "seasonal_ndvi_ref": r.seasonal_ndvi_ref,
                        "d_ndvi_seasonal": r.d_ndvi_seasonal,
                        "local_ndvi_ref": r.local_ndvi_ref,
                        "d_ndvi_local": r.d_ndvi_local,
                        "n_valid": r.n_valid, "valid_frac": r.valid_frac,
                        "item_id": ids.get((r["product"], r.date), ""),
                    })
    ev = pd.DataFrame(sel)

    evw = event_windows(df, events, zmeta)

    out_tab = HERE / "spatial_check_191_192.parquet"
    out_tab_w = HERE / "spatial_check_191_192_windows.parquet"
    out_png = HERE / "spatial_check_191_192.png"
    out_md = HERE / "spatial_check_191_192.md"
    out_js = HERE / "spatial_check_191_192.json"
    out_png_zoom = HERE / "spatial_check_zoom.png"
    ev.to_parquet(out_tab, index=False)
    evw.to_parquet(out_tab_w, index=False)
    render_figure(df, zones, zmeta, events, out_png)
    zoom = render_zoom(df, zmeta, out_png_zoom)
    for k, v in zoom.items():
        v.to_parquet(HERE / f"spatial_check_zoom_{k.split()[0]}.parquet")

    findings = []
    for fid in TARGETS:
        for d in events[fid]:
            w = evw[(evw.target_field == fid) & (evw.boundary_date == d)]
            t = w[w.zone_type == "target"]
            nb = w[w.zone_type == "adjacent"]
            gp = w[w.zone_type == "gaps"]
            rg = w[w.zone_type == "regional"]
            if t.empty or np.isnan(t.delta_drop.iloc[0]):
                findings.append(f"- **{fid} {d}**: no valid observations — **absent**.")
                continue
            t = t.iloc[0]
            n_dn = int((nb.delta_drop <= -0.10).sum())
            n_ok = int(nb.delta_drop.notna().sum())
            gtxt = f"{gp.delta_drop.iloc[0]:+.3f}" if len(gp) and pd.notna(gp.delta_drop.iloc[0]) else "absent"
            rtxt = f"{rg.delta_drop.iloc[0]:+.3f}" if len(rg) and pd.notna(rg.delta_drop.iloc[0]) else "absent"
            rec = "yes" if bool(t.returned_to_pre_by_90d) else "no"
            findings.append(
                f"- **{fid} {d}** (trough {t.trough_date}): farm drop {t.delta_drop:+.3f} "
                f"({t.ndvi_pre_peak:.3f} peak → {t.ndvi_post:.3f}, {t.n_pre_scenes}→{t.n_post_scenes} scenes; "
                f"recovered by 90 d: {rec}); adjacent farms dropping ≥0.10: {n_dn}/{n_ok}; "
                f"gaps {gtxt}; regional {rtxt}."
            )

    report = f"""# Spatial check — fields 191 (R11-18) and 192 (R11-16)

Generated {pd.Timestamp.utcnow().strftime('%Y-%m-%d %H:%M UTC')} from the unmodified
`hls_farms_subset_2020_2025.zarr` (L30+S30, EPSG:32639, 30 m). This is a **spatial
coherence observation**, not a stress label and not a harvest label. It answers
only: *do the greenness drops also appear outside the farm boundary?*

Source hashes: zarr `{sha256_tree(ZARR)}`; cycles `{sha256_file(CYCLES)}`;
ROI `{sha256_file(ROI)}`. QA: HLS Fmask v2 `{QA_MODE}`; NDVI/SAVI from median
reflectances per zone, identical to `extract_cycles.py`. The primary result is
the **trough-centred drop**: for each boundary, the farm's lowest NDVI in
[d−60, d+90] defines the event; every zone is then compared between
[trough−90, trough−10] (pre-drop peak) and [trough, trough+30] (dual-sensor dates
averaged, one value per date). "Return" = the farm got back to within 0.05 of
its pre-drop peak within 90 days. Raw per-scene values (±4 days) and seasonal/local
baselines are also kept in the parquet — they are **derived baselines**, not
observations.

Zone definitions: target = one-pixel-eroded farm polygon; adjacent farms =
eroded polygons within 3 px (90 m) of the target; gaps = pixels within 7 px of
the farm but outside every farm polygon; regional = all other farm pixels
excluding the target and its adjacent farms. Pixel counts and neighbour IDs are
in `spatial_check_191_192.json`.

## Zone masks

{json.dumps(zmeta, indent=2, ensure_ascii=False)}

## Observations at the detector boundaries

{chr(10).join(findings)}

## The two owner-named dips, scene by scene

These are the exact windows the owner flagged. Values are scene-level NDVI
(one value per date and zone; L30/S30 averaged when both overpass). The full
tables are in `spatial_check_zoom_191.parquet` and `spatial_check_zoom_192.parquet`;
the figure is `spatial_check_zoom.png`.

{chr(10).join(f"**{k}**" + chr(10) + "```text" + chr(10) + v.round(3).to_string() + chr(10) + "```" for k, v in zoom.items())}

## Reading of the two owner-named events (interpretation, not a label)

- **Field 191, 2022-11-01.** The dip is present in the target *and in all five
  adjacent farms on the same S30 scene* (farm 0.454; neighbours 0.465, 0.419,
  0.509, 0.431, 0.292 — all five lower than on the preceding 2022-10-22 scene;
  four of five meet the ≥0.10 drop criterion). The target returns to ~0.55–0.63
  by 2022-11-06…11-21.
  In December the adjacent farms 190, 192 and 234 drop to ~0.12–0.17 while the
  target stays ~0.56–0.58. This is a **one-date shared dip followed by recovery**,
  not a farm-level harvest at that date — the detector boundary is not defensible
  as a cycle end. There is no L30 scene in this window, so the shared signal
  cannot be cross-checked across sensors; it could be haze/BRDF not flagged by
  Fmask, weather, or a processing characteristic. All of those are hypotheses,
  not conclusions.
- **Field 192, 2021-05-05.** The drop (0.583 → 0.441 on S30, 0.605 → 0.522 on
  L30 on 2021-05-08) is matched by its only active neighbour 191 (0.621 → 0.473
  then 0.587 on L30), and both recover by 2021-05-15…05-30. The other three
  neighbours are already bare (~0.13–0.17) all spring, so they cannot show a
  drop. Both sensors agree, so this is not a single-sensor artifact. This again
  looks like a **short shared dip within a growing cycle**, which the owner's
  "temporary dip = anomalous intra-cycle event, not a new cycle" reading fits
  better than a harvest boundary.

Neither observation identifies stress. They only show that the two flagged
boundaries are not supported as harvest/cycle ends by the surrounding pixels.

## Interpretation limits

- A drop shared by adjacent farms is evidence for a **regional driver**
  (management calendar, weather, or a shared processing characteristic). It
  cannot by itself distinguish harvest from drought/salinity stress.
- A drop confined to the target farm is evidence for a **local event** (farm-level
  management, local stress, or a processing error confined to that area). It is
  still not a stress label. A farm-only drop that **returns** within 60 days is
  especially weak evidence for a genuine cycle end — this is exactly the
  "temporary dip" pattern the owner flagged.
- The between-field gaps are mostly bare corridors; their low NDVI is not a
  crop-state comparison and is reported only for completeness.
- Scene counts, Fmask validity and the ±4-day raw window are in the parquet;
  where observations are absent, no conclusion is drawn.
- No cycle boundary is changed by this check. The decision on whether temporary
  dips are within-cycle anomalies or cycle ends remains open pending the
  two-layer (soft phenology + anomaly) architecture and agronomic confirmation.

Artifacts: `spatial_check_191_192_windows.parquet` (primary event-window table),
`spatial_check_191_192.parquet` (raw per-scene rows),
`spatial_check_191_192.png` (zone series + masks), `spatial_check_191_192.json` (metadata).
"""
    out_md.write_text(report, encoding="utf-8")
    out_js.write_text(json.dumps({
        "zones": zmeta,
        "events": events,
        "qa_filter_mode": QA_MODE,
        "zarr_sha256": sha256_tree(ZARR),
        "cycles_sha256": sha256_file(CYCLES),
        "roi_sha256": sha256_file(ROI),
        "n_scene_rows": int(len(ev)), "n_window_rows": int(len(evw)),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "scene_rows": int(len(ev)), "window_rows": int(len(evw)),
        "events_191": events[191], "events_192": events[192],
        "out": str(HERE),
    }, indent=2))


if __name__ == "__main__":
    main()
