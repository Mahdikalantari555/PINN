#!/usr/bin/env python
"""Extract growth cycles for the 32-field HLS L30/S30 subset and render QC panels.

Data source (read-only)
-----------------------
  /home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr
  /home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson

Method
------
  SAVI-led detector in ``detect_savi.py`` — a *new, subset-specific* detector
  adapted from the reviewed design in ``ssl_anomaly.phenology.mini``:
  mean oriented z-score of Whittaker-smoothed NDVI and SAVI, harvest candidates
  as score peaks, and a bare-soil rest rule in which a cycle starts at greenup
  only when BOTH indices confirm a soil plateau and a sustained rise. Cycle
  length therefore excludes rest. This is NOT the deployed fused-v3 detector
  behind ``cycles_490_v2.parquet`` and claims no parity with it.

  Both L30 and S30 observations enter one time axis; a date with two overpasses
  is averaged per index, never duplicated.

  QA: HLS v2 Fmask, ``strict_cloud`` (cloud, adjacent cloud, cloud shadow and
  255 nodata invalidated; snow never masked), one-pixel edge erosion of each
  field polygon, minimum valid fraction 0.5 at the observation level.

  Thermal/SWIR are extracted and audited but NOT used by this detector.
  ``lwir11`` is NOT surface temperature. It is recovered to top-of-atmosphere
  brightness temperature with the project's provenance-verified recipe
  (cropstress_agent/backend/app/science/calibration.py:237-263):
      BT_K = (raw / 0.0001) * 0.01 + 273.15
  Converting it to LST needs emissivity + atmospheric correction, absent here.

Usage (geo env)
---------------
  python -X utf8 extract_cycles.py --smoke 3 --out-dir /tmp/opencode/pinn_smoke
  python -X utf8 extract_cycles.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import geopandas as gpd  # noqa: E402
import zarr  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
from scipy.ndimage import binary_erosion  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/mahdi/RS/Thesis")
IMPL_SRC = ROOT / "thesis_implementation" / "src"
BACKEND = ROOT / "thesis_implementation" / "cropstress_agent" / "backend"
for _p in (str(HERE), str(IMPL_SRC), str(BACKEND)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.science.calibration import apply_calibration  # noqa: E402
from app.science.qa import default_config, valid_mask  # noqa: E402

import detect_savi as D  # noqa: E402

ZARR = ROOT / "Data" / "Processed" / "satellite" / "hls_farms_subset_2020_2025.zarr"
ROI = ROOT / "Data" / "RoI" / "Farms_subset.geojson"
OUT_DEFAULT = HERE

BASE_DATE = np.datetime64("2020-01-01", "D")
EPS = 1e-8
SR_SCALE = 0.0001
QA_MODE = "strict_cloud"

STATE_COLORS = {
    "S1_establishment_growth": "#c7e9c0",
    "S2_peak_growth": "#238b45",
    "S3_maturity_senescence": "#fdae61",
    "S4_harvest_dormancy": "#8c510a",
}


# --------------------------------------------------------------------------- #
# Provenance helpers
# --------------------------------------------------------------------------- #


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


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(IMPL_SRC.parent), text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "absent"


def date_of(day: int) -> str:
    return str(BASE_DATE + np.timedelta64(int(day), "D"))


# --------------------------------------------------------------------------- #
# Geometry / field masks
# --------------------------------------------------------------------------- #


def build_field_masks(grid: dict) -> tuple[dict[int, np.ndarray], dict]:
    gdf = gpd.read_file(ROI)
    if "OGC_FID" not in gdf.columns:
        raise RuntimeError(f"{ROI}: OGC_FID column missing")
    gdf = gdf.to_crs("EPSG:32639")
    shape = tuple(int(v) for v in grid["shape"])
    transform = Affine(*grid["transform"])
    labels = rasterize(
        [(geom, int(fid)) for fid, geom in zip(gdf["OGC_FID"], gdf.geometry)],
        out_shape=shape, transform=transform, fill=0, all_touched=False, dtype="int32",
    )
    structure = np.ones((3, 3), dtype=bool)
    masks: dict[int, np.ndarray] = {}
    eroded_zero: list[int] = []
    for fid in sorted(int(v) for v in gdf["OGC_FID"]):
        raw = labels == fid
        er = binary_erosion(raw, structure=structure, border_value=0)
        if er.sum() == 0:
            eroded_zero.append(fid)
            er = raw
        masks[fid] = er
    info = {
        "roi": str(ROI),
        "roi_sha256": sha256_file(ROI),
        "n_fields": len(masks),
        "grid_shape": list(shape),
        "transform": list(grid["transform"]),
        "erosion": "one 3x3 iteration; fields with zero eroded pixels fall back to full polygon",
        "fields_with_zero_eroded_pixels": eroded_zero,
        "field_pixel_counts": {str(k): int(v.sum()) for k, v in masks.items()},
    }
    return masks, info


# --------------------------------------------------------------------------- #
# Time series extraction
# --------------------------------------------------------------------------- #


def safe_index(num: np.ndarray, den: np.ndarray, lo: float, hi: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / (den + EPS)
    return np.clip(out, lo, hi)


def extract_series(masks: dict[int, np.ndarray], qa_cfg, limit: int | None) -> tuple[pd.DataFrame, dict]:
    groot = zarr.open_group(str(ZARR), mode="r")
    root_attrs = dict(groot.attrs)
    rows: list[dict] = []
    cal_stats: dict[str, dict] = {}
    scenes: dict[str, int] = {}

    for product in ("L30", "S30"):
        g = zarr.open_group(str(ZARR / product), mode="r")
        bands = [str(b) for b in g["bands"][:]]
        dates = [str(d)[:10] for d in g["dates"][:]]
        scenes[product] = len(dates)
        if limit is not None:
            step = max(1, len(dates) // max(2, limit))
            idxs = list(range(0, len(dates), step))[:limit]
        else:
            idxs = list(range(len(dates)))
        idx_red, idx_nir, idx_swir = (bands.index(b) for b in ("red", "nir08", "swir16"))
        idx_lwir = bands.index("lwir11") if "lwir11" in bands else None
        cal: dict = {"scenes": 0, "quarantined": 0, "raw_min": np.nan, "raw_max": np.nan,
                     "bt_min": np.nan, "bt_max": np.nan, "n_out_of_range": 0, "methods": {}}
        for i in idxs:
            cube = np.asarray(g["data"][i], dtype=np.float32)
            fmask = np.asarray(g["fmask"][i])
            valid = valid_mask(fmask, qa_cfg)
            red, nir, swir = (cube[k] for k in (idx_red, idx_nir, idx_swir))
            finite = np.isfinite(red) & np.isfinite(nir) & np.isfinite(swir)
            thermal = cube[idx_lwir] if idx_lwir is not None else None
            date = dates[i]
            for fid, fmask_px in masks.items():
                sel = fmask_px & valid & finite
                n_all = int(fmask_px.sum())
                n_valid = int(sel.sum())
                vf = n_valid / n_all if n_all else 0.0
                if n_valid == 0:
                    ndvi = savi = swir1 = bt = np.nan
                else:
                    rm = float(np.median(red[sel]))
                    nm = float(np.median(nir[sel]))
                    sm = float(np.median(swir[sel]))
                    ndvi = float(safe_index(nm - rm, nm + rm, -1.0, 1.0))
                    savi = float(safe_index(1.5 * (nm - rm), nm + rm + 0.5, -1.5, 1.5))
                    swir1 = sm
                    bt = np.nan
                    if thermal is not None:
                        tsel = fmask_px & valid & np.isfinite(thermal)
                        if tsel.any():
                            raw_med = float(np.median(thermal[tsel]))
                            res = apply_calibration(
                                np.array([raw_med], dtype=np.float32),
                                source_dtype="float32", unit="kelvin",
                                band_name="lwir11", product="hls_l30",
                                mtl_sr_scale=SR_SCALE,
                            )
                            cal["scenes"] += 1
                            rec = res.record
                            cal["methods"][str(rec.get("calibration_method"))] = (
                                cal["methods"].get(str(rec.get("calibration_method")), 0) + 1
                            )
                            if rec.get("quarantined"):
                                cal["quarantined"] += 1
                            else:
                                bt = float(res.array[0])
                                cal["raw_min"] = raw_med if np.isnan(cal["raw_min"]) else min(cal["raw_min"], raw_med)
                                cal["raw_max"] = raw_med if np.isnan(cal["raw_max"]) else max(cal["raw_max"], raw_med)
                                cal["bt_min"] = bt if np.isnan(cal["bt_min"]) else min(cal["bt_min"], bt)
                                cal["bt_max"] = bt if np.isnan(cal["bt_max"]) else max(cal["bt_max"], bt)
                                if rec.get("out_of_range_fraction"):
                                    cal["n_out_of_range"] += 1
                rows.append({"field": fid, "date": date, "product": product,
                             "ndvi": ndvi, "savi": savi, "swir1": swir1,
                             "bt_k": bt, "valid_frac": vf, "n_valid": n_valid})
        if idx_lwir is not None:
            cal_stats[product] = cal

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["day"] = (df["date"].to_numpy().astype("datetime64[D]") - BASE_DATE).astype(int)

    # Merge same-date L30/S30 overpasses into one observation per field/date.
    grouped = []
    for (fid, day), sub in df.groupby(["field", "day"], sort=True):
        def med(col: str) -> float:
            v = sub[col].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            return float(np.median(v)) if v.size else np.nan
        grouped.append({
            "field": int(fid), "day": int(day), "date": sub["date"].iloc[0],
            "ndvi": med("ndvi"), "savi": med("savi"), "swir1": med("swir1"),
            "bt_k": med("bt_k"),
            "valid_frac": float(sub["valid_frac"].max()),
            "products": "+".join(sorted(sub["product"].unique())),
            "n_sensors": int(sub["product"].nunique()),
        })
    merged = pd.DataFrame(grouped).sort_values(["field", "day"]).reset_index(drop=True)
    info = {
        "zarr": str(ZARR),
        "zarr_sha256": sha256_tree(ZARR),
        "zarr_attrs": root_attrs,
        "scenes": scenes,
        "smoke_limit_per_product": limit,
        "qa_convention": "hls_fmask_v2",
        "qa_filter_mode": QA_MODE,
        "qa_invalid": "nodata(255), cloud(bit1), cloud_adjacent(bit2), cloud_shadow(bit3); snow never masked",
        "index_formulas": {
            "ndvi": "clip((nir08-red)/(nir08+red+1e-8), -1, 1)",
            "savi": "clip(1.5*(nir08-red)/(nir08+red+0.5+1e-8), -1.5, 1.5)",
            "swir1": "swir16 median",
            "bt_k": "(lwir11_raw / 0.0001) * 0.01 + 273.15, TOA brightness temperature (NOT LST)",
        },
        "thermal_calibration": cal_stats,
        "n_merged_observations": int(len(merged)),
        "n_dual_sensor_dates": int((merged["n_sensors"] == 2).sum()),
        "valid_frac_min": float(merged["valid_frac"].min()),
        "date_range": [str(merged["date"].min())[:10], str(merged["date"].max())[:10]],
    }
    return merged, info


# --------------------------------------------------------------------------- #
# Rendering — single annotated panel
# --------------------------------------------------------------------------- #


def render_panel(path: Path, fid: int, farm: str, s: pd.DataFrame, cycles: list[dict],
                 grid, yn, ys, weak: list[int], unresolved: list[dict],
                 lam_n: float, lam_s: float) -> None:
    """One full-series panel: NDVI/SAVI, cycle windows, S1-S4 state ribbon,
    bare-soil rest hatching, unresolved intervals, detected boundaries and a
    date-labelled x-axis.

    No lower panel: thermal/SWIR are audited separately in provenance.json.
    """
    fig, ax = plt.subplots(figsize=(16, 6.5))
    dates = pd.to_datetime(s["date"])

    # unresolved candidate intervals: evidence, explicitly not counted as cycles
    for u in unresolved:
        a = pd.Timestamp(date_of(u["t_start"]))
        b = pd.Timestamp(date_of(u["t_end"]))
        ax.axvspan(a, b, color="#d9d9d9", alpha=0.30, hatch="..", lw=0, zorder=0)
        ax.text(a + (b - a) / 2, 0.90, f"u:{u['reason']}",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6, color="#636363", zorder=6)

    for c in cycles:
        x0 = pd.Timestamp(date_of(c["t_start"]))
        x1 = pd.Timestamp(date_of(c["t_end"]))
        shade = "#dadaeb" if c["censored"] else "#fdae61"
        ax.axvspan(x0, x1, color=shade, alpha=0.13 if c["censored"] else 0.10, lw=0, zorder=0)
        # state ribbon: within-cycle progress -> S1..S4
        bounds = [c["t_start"]] + list(c["state_bounds_day"]) + [c["t_end"]]
        for i, phase in enumerate(D.PHASES):
            a = pd.Timestamp(date_of(bounds[i]))
            b = pd.Timestamp(date_of(bounds[i + 1]))
            ax.axvspan(a, b, ymin=0.83, ymax=0.875, color=STATE_COLORS[phase],
                       alpha=0.85, lw=0, zorder=1)
        # bare-soil rest between harvest and greenup: excluded from cycle length
        if c["rest_days"] > 0 and c["boundary_start"] is not None:
            rb = pd.Timestamp(date_of(c["boundary_start"]))
            ax.axvspan(rb, x0, color="#9e9ac8", alpha=0.22, hatch="///", lw=0, zorder=1)
        if c["end_harvest"]:
            ax.axvline(x1, color="#b2182b", ls="--", lw=0.9, alpha=0.85, zorder=5)
        ax.text(x0 + (x1 - x0) / 2, 0.965, f"c{c['cycle_id']}{'*' if c['censored'] else ''}",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7, color="#7f3b08", zorder=6)

    # weak peaks: reviewable evidence that never split a cycle on its own
    for idx in weak:
        ax.axvline(pd.Timestamp(date_of(int(grid[idx]))), color="#bdbdbd",
                   lw=0.8, alpha=0.7, ymax=0.045, zorder=2)

    if grid is not None:
        gdates = pd.to_datetime([date_of(int(d)) for d in grid])
        ax.plot(gdates, yn, color="#005a32", lw=1.1, label="NDVI smoothed", zorder=4)
        ax.plot(gdates, ys, color="#6a3d9a", lw=1.1, label="SAVI smoothed", zorder=4)
    ax.scatter(dates, s["ndvi"], s=12, color="#1b7837", alpha=0.65,
               label="NDVI observed", zorder=3)
    ax.scatter(dates, s["savi"], s=8, color="#7b3294", alpha=0.45,
               label="SAVI observed", zorder=2)

    ax.set_ylim(-0.02, 0.92)
    ax.set_ylabel("vegetation index (from surface reflectance)")
    ax.set_xlabel("acquisition date (L30 + S30 merged; irregular revisit)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(alpha=0.2)

    complete = sum(not c["censored"] for c in cycles)
    rested = sum(c["rest_days"] > 0 for c in cycles)
    fig.suptitle(
        f"Field {fid} — {farm} | SAVI-led candidate cycles: {len(cycles)} "
        f"({complete} complete, {rested} with rest) | lambda NDVI={lam_n:.0f}, SAVI={lam_s:.0f}",
        fontsize=10,
    )

    handles = [
        mlines.Line2D([], [], color="#1b7837", marker="o", ls="", label="NDVI observed"),
        mlines.Line2D([], [], color="#7b3294", marker="o", ls="", label="SAVI observed"),
        mlines.Line2D([], [], color="#005a32", label="NDVI smoothed"),
        mlines.Line2D([], [], color="#6a3d9a", label="SAVI smoothed"),
        mlines.Line2D([], [], color="#b2182b", ls="--", label="harvest boundary"),
        mpatches.Patch(color="#9e9ac8", alpha=0.30, hatch="///", label="bare-soil rest (excluded)"),
        mpatches.Patch(color="#d9d9d9", alpha=0.45, hatch="..", label="unresolved interval (not a cycle)"),
        mlines.Line2D([], [], color="#bdbdbd", label="weak peak (evidence only)"),
    ] + [mpatches.Patch(color=STATE_COLORS[p], label=p) for p in D.PHASES]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=(0, 0.115, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--smoke", type=int, default=None, help="limit number of fields (full time axis kept)")
    ap.add_argument("--limit-fields", type=int, default=None, help="limit number of fields only")
    args = ap.parse_args(argv)

    out = args.out_dir
    png_dir = out / "pngs"
    png_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    groot = zarr.open_group(str(ZARR), mode="r")
    grid_attrs = dict(groot.attrs)["grid"]
    masks, geom_info = build_field_masks(grid_attrs)
    qa_cfg = default_config("hls_fmask_v2", qa_filter_mode=QA_MODE)
    df, series_info = extract_series(masks, qa_cfg, None)

    fids = sorted(masks)
    n_fields = args.limit_fields if args.limit_fields is not None else args.smoke
    if n_fields is not None:
        fids = fids[:n_fields]
        df = df[df["field"].isin(fids)].copy()

    gdf = gpd.read_file(ROI).to_crs("EPSG:32639")
    farm_of = {int(r.OGC_FID): str(r.Farm) for r in gdf.itertuples()}

    cycle_rows: list[dict] = []
    field_rows: list[dict] = []
    weak_rows: list[dict] = []
    unresolved_rows: list[dict] = []
    for fid in fids:
        s = df[df["field"] == fid].sort_values("day")
        t = s["day"].to_numpy(np.int64)
        ndvi = s["ndvi"].to_numpy(float)
        savi = s["savi"].to_numpy(float)
        vf = s["valid_frac"].to_numpy(float)
        if t.size < 30:
            field_rows.append({"field": fid, "farm": farm_of.get(fid, "NA"),
                               "n_observations": int(t.size), "n_cycles": 0,
                               "n_complete": 0, "n_with_rest": 0, "n_boundaries": 0,
                               "n_weak": 0, "status": "insufficient_observations",
                               "png": ""})
            continue

        gd, yn, ys, lam_n, lam_s = D.prepare(t, ndvi, savi, vf)
        score, _, _ = D.score_series(yn, ys)
        cycles, chosen, weak, unresolved = D.build_cycles(gd, score, yn, ys)

        fname = f"field_{fid}_{str(farm_of.get(fid, 'NA')).replace('/', '_')}.png"
        render_panel(png_dir / fname, fid, farm_of.get(fid, "NA"), s,
                     cycles, gd, yn, ys, weak, unresolved, lam_n, lam_s)

        field_rows.append({
            "field": fid, "farm": farm_of.get(fid, "NA"),
            "n_observations": int(len(s)),
            "n_valid_ndvi": int(np.isfinite(ndvi).sum()),
            "n_valid_savi": int(np.isfinite(savi).sum()),
            "n_cycles": len(cycles),
            "n_complete": sum(not c["censored"] for c in cycles),
            "n_with_rest": sum(c["rest_days"] > 0 for c in cycles),
            "n_boundaries": len(chosen), "n_weak": len(weak),
            "n_unresolved": len(unresolved),
            "lambda_ndvi": lam_n, "lambda_savi": lam_s,
            "status": "detected", "png": f"pngs/{fname}",
        })

        for c in cycles:
            row = {
                "field": fid, "farm": farm_of.get(fid, "NA"), **c,
                "start_date": date_of(c["t_start"]), "end_date": date_of(c["t_end"]),
                "state_1_end_date": date_of(c["state_bounds_day"][0]),
                "state_2_end_date": date_of(c["state_bounds_day"][1]),
                "state_3_end_date": date_of(c["state_bounds_day"][2]),
                "boundary_start_date": (date_of(c["boundary_start"])
                                        if c["boundary_start"] is not None else None),
                "boundary_end_date": (date_of(c["boundary_end"])
                                      if c["boundary_end"] is not None else None),
                "n_obs_in_window": int(((t >= c["t_start"]) & (t <= c["t_end"])).sum()),
                "valid_frac_median": float(np.median(vf[(t >= c["t_start"]) & (t <= c["t_end"])]))
                if np.any((t >= c["t_start"]) & (t <= c["t_end"])) else np.nan,
            }
            cycle_rows.append(row)

        for idx in weak:
            weak_rows.append({
                "field": fid, "farm": farm_of.get(fid, "NA"),
                "day": int(gd[idx]), "date": date_of(int(gd[idx])),
                "score": float(score[idx]),
            })
        for u in unresolved:
            unresolved_rows.append({
                "field": fid, "farm": farm_of.get(fid, "NA"), **u,
                "start_date": date_of(u["t_start"]), "end_date": date_of(u["t_end"]),
                "boundary_start_date": (date_of(u["boundary_start"])
                                        if u["boundary_start"] is not None else None),
            })

    cycles_df = pd.DataFrame(cycle_rows)
    fields_df = pd.DataFrame(field_rows)
    weak_df = pd.DataFrame(weak_rows)
    unresolved_df = pd.DataFrame(unresolved_rows)
    cycles_path = out / "cycles_hls_32.parquet"
    fields_path = out / "field_summary.parquet"
    weak_path = out / "weak_candidates_hls_32.parquet"
    unresolved_path = out / "unresolved_intervals_hls_32.parquet"
    cycles_df.to_parquet(cycles_path, index=False)
    fields_df.to_parquet(fields_path, index=False)
    weak_df.to_parquet(weak_path, index=False)
    unresolved_df.to_parquet(unresolved_path, index=False)

    provenance = {
        "artifact": "PINN/cycles — HLS L30/S30 32-field growth cycles (SAVI-led)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 2),
        "python": sys.executable,
        "git_sha_implementation": git_sha(),
        "method": {
            "name": "savi_led_v1",
            "entry_point": "PINN/cycles/detect_savi.py",
            "source_design": "ssl_anomaly.phenology.mini (NDVI+SAVI oriented z-score, greenup rest rule, S1-S4 states)",
            "params": D.params_dict(),
            "time_origin": str(BASE_DATE),
            "parity_with_deployed_v2": False,
            "parity_note": "subset-specific detector; NOT segment_cycles_fused / cycles_490_v2.parquet; no v1-subset assertion applies",
            "states": {
                "definition": "within-cycle VI progress, not validated phenology",
                "bounds": list(D.PHASE_BOUNDS),
                "labels": list(D.PHASES),
            },
            "not_used": [
                "thermal and SWIR: audited but not used in detection",
                "phenofit / TIMESAT / R-rpy2: not installed; annual SOS/EOS models are a different task",
            ],
        },
        "data": {**series_info, **geom_info},
        "lwir11_audit": {
            "finding": "raw values 0.10-0.80 are NOT Kelvin and NOT unscaled HLS DN; the archive applied sr_scale=0.0001 across all float32 bands",
            "calibration": "(raw / 0.0001) * 0.01 + 273.15 [K]",
            "calibration_source": "cropstress_agent/backend/app/science/calibration.py:237-263 (tested in backend/tests/test_mpc_benchmark_and_radiometry.py:37-52)",
            "physical_quantity": "top-of-atmosphere brightness temperature",
            "is_land_surface_temperature": False,
            "lst_conversion": "absent — requires emissivity + atmospheric correction; no such product in this archive",
            "used_in_detection": False,
            "stats": series_info["thermal_calibration"],
        },
        "outputs": {
            "cycles": str(cycles_path), "cycles_sha256": sha256_file(cycles_path),
            "field_summary": str(fields_path), "field_summary_sha256": sha256_file(fields_path),
            "weak_candidates": str(weak_path), "weak_candidates_sha256": sha256_file(weak_path),
            "unresolved": str(unresolved_path), "unresolved_sha256": sha256_file(unresolved_path),
            "png_dir": str(png_dir), "png_count": len(list(png_dir.glob("*.png"))),
        },
        "limits": [
            "Candidate boundaries are unvalidated against harvest records (L4 absent).",
            "S1-S4 states are VI-progress derivations, not field-observed phenology or stress labels.",
            "Rest is claimed only from a paired NDVI+SAVI bare-soil plateau; short post-harvest V-shapes are treated as no rest.",
            "Intervals failing the 180-540 d bound are retained as unresolved_intervals_hls_32.parquet (shown dotted on panels); they are NOT promoted to cycles.",
            "Field medians hide asynchronous within-field harvest; patch/pixel analysis is out of scope here.",
            "This detector is not the deployed v2 detector; cross-archive comparison is not claimed.",
        ],
    }
    prov_path = out / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(json.dumps({
        "fields": len(fids),
        "cycles": len(cycles_df),
        "complete": int(cycles_df["censored"].eq(False).sum()) if len(cycles_df) else 0,
        "with_rest": int(cycles_df["rest_days"].gt(0).sum()) if len(cycles_df) else 0,
        "boundaries": int(fields_df["n_boundaries"].sum()),
        "weak": len(weak_df),
        "unresolved": len(unresolved_df),
        "pngs": len(list(png_dir.glob("*.png"))),
        "wall_s": round(time.time() - t0, 2), "out": str(out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
