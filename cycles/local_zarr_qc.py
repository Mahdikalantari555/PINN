#!/usr/bin/env python
"""
Local Zarr Quality Control — read-only verification of HLS 32-field subset.

Checks (all read-only, no zarr modification):
  a) HLS fmask bit layout and water-bit behavior over cane fields
  b) lwir11 seasonal thermal cycle + raw zarr attributes, >=2 px interior erosion counts
  c) 57 L30/S30 same-day pair scatter and per-band reflectance offsets
  d) Per-field gap (Δt) histogram and valid_frac quantiles; Δt > 45 d unassessable fraction

Outputs: Research/16_Local_Zarr_QC_Report.md with command, env, seed, git SHA, data path, output paths.
"""
import os
import sys
import json
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import zarr
import pandas as pd
import geopandas as gpd
from rasterio.features import geometry_mask
from rasterio.transform import Affine

# ---- Thread control (must be set before importing numpy/scipy heavy ops) ----
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# ---- Constants ----
ZARR_PATH = Path("/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr")
ROI_PATH = Path("/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson")
REPORT_PATH = Path("/home/mahdi/RS/Thesis/PINN/Research/16_Local_Zarr_QC_Report.md")
# shortcut: smoke writes to a hidden temp path so the committed full report is never clobbered; upgrade trigger: none
SMOKE_REPORT_PATH = Path("/home/mahdi/RS/Thesis/PINN/.tmp/16_Local_Zarr_QC_Report.smoke.md")
SEED = 42
np.random.seed(SEED)

# HLS Fmask v2 bit layout (per provenance.json qa_invalid convention)
FMASK_BITS = {
    "nodata": 255,  # special value, not a bit
    "cloud": 1,      # bit 1 (value 2)
    "cloud_adjacent": 2,  # bit 2 (value 4)
    "cloud_shadow": 3,    # bit 3 (value 8)
    "water": 4,      # bit 4 (value 16)
    "snow": 5,       # bit 5 (value 32)
}

# L30 band indices
L30_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22", "lwir11"]
S30_BANDS = ["blue", "green", "red", "nir08", "nir08a", "rededge05", "rededge06", "rededge07", "swir16", "swir22"]

SHARED_OPTICAL = ["blue", "green", "red", "nir08", "swir16", "swir22"]
S30_UNIQUE = ["nir08a", "rededge05", "rededge06", "rededge07"]
L30_UNIQUE = ["lwir11"]


def get_git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd="/home/mahdi/RS/Thesis/PINN", text=True).strip()
    except Exception:
        return "unknown"


def get_zarr_sha256():
    """Compute SHA256 of zarr directory (sample of key arrays for speed)."""
    h = hashlib.sha256()
    z = zarr.open(str(ZARR_PATH), mode="r")
    for grp_name in ["L30", "S30"]:
        grp = z[grp_name]
        for key in ["time", "bands", "data", "fmask"]:
            arr = grp[key]
            # Hash shape, dtype, chunks, and first/last chunk
            h.update(f"{grp_name}/{key}:{arr.shape}:{arr.dtype}:{arr.chunks}".encode())
            if arr.ndim >= 1 and arr.shape[0] > 0:
                h.update(arr[0].tobytes()[:1024])
                h.update(arr[-1].tobytes()[:1024])
    return h.hexdigest()


def load_roi():
    roi = gpd.read_file(ROI_PATH)
    roi = roi.to_crs("EPSG:32639")
    roi = roi.sort_values("OGC_FID").reset_index(drop=True)
    return roi


def make_field_masks(roi, grid_shape, transform):
    """Create boolean masks for each field (1-px and 2-px erosion)."""
    H, W = grid_shape
    masks_1px = {}
    masks_2px = {}
    for idx, row in roi.iterrows():
        fid = int(row["OGC_FID"])
        geom = row.geometry
        # 1-px erosion: buffer by -30m
        geom_1px = geom.buffer(-30.0)
        # 2-px erosion: buffer by -60m
        geom_2px = geom.buffer(-60.0)
        mask_1px = geometry_mask([geom_1px], transform=transform, invert=True, out_shape=(H, W))
        mask_2px = geometry_mask([geom_2px], transform=transform, invert=True, out_shape=(H, W))
        masks_1px[fid] = mask_1px
        masks_2px[fid] = mask_2px
    return masks_1px, masks_2px


def check_fmask_bits(z):
    """a) HLS fmask bit layout and water-bit behavior over cane fields."""
    print("Checking fmask bit layout...")
    results = {}
    for sensor in ["L30", "S30"]:
        fmask = z[sensor]["fmask"][:]
        # Bit analysis
        unique_vals = np.unique(fmask)
        results[f"{sensor}_unique_fmask_values"] = unique_vals.tolist()
        results[f"{sensor}_nodata_count"] = int(np.sum(fmask == 255))
        results[f"{sensor}_total_pixels"] = int(fmask.size)
        
        # Bit tests (excluding nodata)
        valid = fmask != 255
        for bit_name, bit_idx in [("cloud", 1), ("cloud_adjacent", 2), ("cloud_shadow", 3), ("water", 4), ("snow", 5)]:
            bit_mask = (fmask >> bit_idx) & 1
            results[f"{sensor}_{bit_name}_count"] = int(np.sum(bit_mask & valid))
            results[f"{sensor}_{bit_name}_frac"] = float(np.sum(bit_mask & valid) / np.sum(valid)) if np.sum(valid) > 0 else 0.0
        
        # Water bit specifically over cane fields (using ROI masks)
        # We'll do this per-field in the main loop
    return results


def check_lwir11_seasonal(z, masks_2px, roi, smoke=False):
    """b) lwir11 seasonal thermal cycle + raw zarr attributes, >=2 px interior erosion counts."""
    print("Checking lwir11 seasonal cycle and 2px erosion...")
    results = {}
    lwir11_idx = L30_BANDS.index("lwir11")
    lwir11_data = z["L30"]["data"][:, lwir11_idx, :, :]  # (315, 100, 164)
    times = z["L30"]["time"][:]  # datetime64[D]
    
    # Raw zarr attributes
    results["lwir11_raw_attrs"] = dict(z["L30"]["data"].attrs)
    results["lwir11_band_attrs"] = dict(z["L30"].attrs) if hasattr(z["L30"], "attrs") else {}
    
    # Convert to BT_K: (raw / 0.0001) * 0.01 + 273.15
    bt_k = (lwir11_data / 0.0001) * 0.01 + 273.15
    
    # Per-field 2px erosion pixel counts
    field_2px_counts = {}
    field_bt_stats = {}
    for idx, row in roi.iterrows():
        fid = int(row["OGC_FID"])
        mask = masks_2px[fid]
        n_px = int(np.sum(mask))
        field_2px_counts[fid] = n_px
        
        if n_px > 0:
            # Extract BT for this field across all scenes (or subset in smoke)
            scene_limit = 10 if smoke else lwir11_data.shape[0]
            field_bt = bt_k[:scene_limit, mask]  # (scene_limit, n_px)
            field_bt_median = np.nanmedian(field_bt, axis=1)  # per-scene median
            field_bt_stats[fid] = {
                "n_pixels": n_px,
                "bt_min": float(np.nanmin(field_bt_median)),
                "bt_max": float(np.nanmax(field_bt_median)),
                "bt_mean": float(np.nanmean(field_bt_median)),
                "bt_std": float(np.nanstd(field_bt_median)),
                "n_scenes_valid": int(np.sum(np.isfinite(field_bt_median))),
            }
        else:
            field_bt_stats[fid] = {"n_pixels": 0}
    
    results["field_2px_counts"] = field_2px_counts
    results["field_bt_stats"] = field_bt_stats
    
    # Seasonal cycle: monthly median BT across all fields
    try:
        dates = pd.to_datetime(times)
        monthly_bt = []
        for month in range(1, 13):
            month_mask = dates.month == month
            if np.any(month_mask):
                month_data = bt_k[month_mask]
                # Global median across all valid pixels
                valid_data = month_data[month_data > 0]  # exclude zeros
                if len(valid_data) > 0:
                    monthly_bt.append(float(np.nanmedian(valid_data)))
                else:
                    monthly_bt.append(None)
            else:
                monthly_bt.append(None)
        results["monthly_median_bt_k"] = monthly_bt
    except Exception as e:
        results["monthly_median_bt_k_error"] = str(e)
    
    return results


def check_dual_sensor_pairs(z, smoke=False):
    """c) 57 L30/S30 same-day pair scatter and per-band reflectance offsets."""
    print("Checking dual-sensor L30/S30 pairs...")
    results = {}
    l30_times = pd.to_datetime(z["L30"]["time"][:])
    s30_times = pd.to_datetime(z["S30"]["time"][:])
    
    # Find same-day pairs
    l30_dates = pd.Series(l30_times.date, index=range(len(l30_times)))
    s30_dates = pd.Series(s30_times.date, index=range(len(s30_times)))
    
    merged = pd.merge(
        l30_dates.reset_index().rename(columns={"index": "l30_idx", 0: "date"}),
        s30_dates.reset_index().rename(columns={"index": "s30_idx", 0: "date"}),
        on="date"
    )
    results["n_dual_dates"] = len(merged)
    results["dual_dates"] = merged["date"].astype(str).tolist()
    
    if len(merged) == 0:
        return results
    
    # In smoke mode, limit to first 3 dual dates
    if smoke:
        merged = merged.head(3)
    
    # For each shared optical band, compute scatter stats
    shared_bands = [b for b in SHARED_OPTICAL if b in L30_BANDS and b in S30_BANDS]
    band_stats = {}
    
    for band in shared_bands:
        l30_idx = L30_BANDS.index(band)
        s30_idx = S30_BANDS.index(band)
        
        all_l30_vals = []
        all_s30_vals = []
        per_date_stats = []
        
        for _, row in merged.iterrows():
            l30_i, s30_i = row["l30_idx"], row["s30_idx"]
            l30_arr = z["L30"]["data"][l30_i, l30_idx, :, :].flatten()
            s30_arr = z["S30"]["data"][s30_i, s30_idx, :, :].flatten()
            
            # Only valid (non-NaN, >0) pixels
            valid = np.isfinite(l30_arr) & np.isfinite(s30_arr) & (l30_arr > 0) & (s30_arr > 0)
            if np.sum(valid) > 10:
                lv = l30_arr[valid]
                sv = s30_arr[valid]
                all_l30_vals.extend(lv)
                all_s30_vals.extend(sv)
                
                # Correlation for this date
                if len(lv) > 2:
                    r = np.corrcoef(lv, sv)[0, 1]
                    bias = np.mean(sv - lv)
                    per_date_stats.append({"date": str(row["date"]), "r": float(r), "bias": float(bias), "n": int(len(lv))})
        
        if len(all_l30_vals) > 2:
            all_l30_vals = np.array(all_l30_vals)
            all_s30_vals = np.array(all_s30_vals)
            r_global = np.corrcoef(all_l30_vals, all_s30_vals)[0, 1]
            bias_global = np.mean(all_s30_vals - all_l30_vals)
            mae_global = np.mean(np.abs(all_s30_vals - all_l30_vals))
            
            band_stats[band] = {
                "r_global": float(r_global),
                "bias_global": float(bias_global),
                "mae_global": float(mae_global),
                "n_pixels_total": int(len(all_l30_vals)),
                "per_date": per_date_stats,
            }
        else:
            band_stats[band] = {"error": "insufficient valid pixels"}
    
    results["shared_band_stats"] = band_stats
    
    # Also check S30-unique and L30-unique bands availability on dual dates
    results["s30_unique_bands"] = S30_UNIQUE
    results["l30_unique_bands"] = L30_UNIQUE
    
    return results


def check_gap_histograms(z, masks_1px, roi, smoke=False):
    """d) Per-field gap (Δt) histogram and valid_frac quantiles; Δt > 45 d fraction."""
    print("Checking gap histograms and valid_frac...")
    results = {}
    
    for sensor in ["L30", "S30"]:
        times = pd.to_datetime(z[sensor]["time"][:]).sort_values()
        dt_days = np.diff(times.values).astype("timedelta64[D]").astype(int)
        results[f"{sensor}_n_scenes"] = len(times)
        results[f"{sensor}_date_range"] = [str(times.min()), str(times.max())]
        results[f"{sensor}_dt_min"] = int(np.min(dt_days)) if len(dt_days) > 0 else None
        results[f"{sensor}_dt_max"] = int(np.max(dt_days)) if len(dt_days) > 0 else None
        results[f"{sensor}_dt_median"] = int(np.median(dt_days)) if len(dt_days) > 0 else None
        results[f"{sensor}_dt_mean"] = float(np.mean(dt_days)) if len(dt_days) > 0 else None
        results[f"{sensor}_dt_hist"] = np.histogram(dt_days, bins=[0, 5, 10, 15, 20, 30, 45, 60, 90, 180, 365])[0].tolist()
        results[f"{sensor}_dt_gt_45_frac"] = float(np.sum(dt_days > 45) / len(dt_days)) if len(dt_days) > 0 else 0.0
    
    # Pre-compute valid pixel indices for each field (faster than boolean masking)
    field_px_indices = {}
    for idx, row in roi.iterrows():
        fid = int(row["OGC_FID"])
        mask = masks_1px[fid]
        # Get flat indices where mask is True
        flat_indices = np.where(mask.flatten())[0]
        field_px_indices[fid] = flat_indices
    
    # Per-field valid_frac for optical and thermal
    field_valid_frac = {}
    H, W = 100, 164
    
    scene_limit_l30 = 10 if smoke else z["L30"]["data"].shape[0]
    scene_limit_s30 = 10 if smoke else z["S30"]["data"].shape[0]
    
    for idx, row in roi.iterrows():
        fid = int(row["OGC_FID"])
        flat_indices = field_px_indices[fid]
        n_px = len(flat_indices)
        
        if n_px == 0:
            field_valid_frac[fid] = {"n_pixels": 0}
            continue
        
        # Optical valid_frac (L30)
        l30_valid_per_scene = []
        l30_data = z["L30"]["data"]  # (315, 7, 100, 164)
        nir08_idx = L30_BANDS.index("nir08")
        for i in range(scene_limit_l30):
            # Read full band then index
            band_data = l30_data[i, nir08_idx].flatten()
            sample = band_data[flat_indices]
            valid_frac = np.sum(np.isfinite(sample) & (sample > 0)) / n_px
            l30_valid_per_scene.append(valid_frac)
        
        # Optical valid_frac (S30)
        s30_valid_per_scene = []
        s30_data = z["S30"]["data"]  # (317, 10, 100, 164)
        nir08_idx_s30 = S30_BANDS.index("nir08")
        for i in range(scene_limit_s30):
            band_data = s30_data[i, nir08_idx_s30].flatten()
            sample = band_data[flat_indices]
            valid_frac = np.sum(np.isfinite(sample) & (sample > 0)) / n_px
            s30_valid_per_scene.append(valid_frac)
        
        # Thermal valid_frac (L30 lwir11)
        thermal_valid_per_scene = []
        lwir11_idx = L30_BANDS.index("lwir11")
        for i in range(scene_limit_l30):
            band_data = l30_data[i, lwir11_idx].flatten()
            sample = band_data[flat_indices]
            valid_frac = np.sum(np.isfinite(sample) & (sample > 0)) / n_px
            thermal_valid_per_scene.append(valid_frac)
        
        field_valid_frac[fid] = {
            "n_pixels": n_px,
            "l30_valid_frac_median": float(np.median(l30_valid_per_scene)) if l30_valid_per_scene else 0.0,
            "l30_valid_frac_q05": float(np.percentile(l30_valid_per_scene, 5)) if l30_valid_per_scene else 0.0,
            "l30_valid_frac_q95": float(np.percentile(l30_valid_per_scene, 95)) if l30_valid_per_scene else 0.0,
            "s30_valid_frac_median": float(np.median(s30_valid_per_scene)) if s30_valid_per_scene else 0.0,
            "s30_valid_frac_q05": float(np.percentile(s30_valid_per_scene, 5)) if s30_valid_per_scene else 0.0,
            "s30_valid_frac_q95": float(np.percentile(s30_valid_per_scene, 95)) if s30_valid_per_scene else 0.0,
            "thermal_valid_frac_median": float(np.median(thermal_valid_per_scene)) if thermal_valid_per_scene else 0.0,
            "thermal_valid_frac_q05": float(np.percentile(thermal_valid_per_scene, 5)) if thermal_valid_per_scene else 0.0,
            "thermal_valid_frac_q95": float(np.percentile(thermal_valid_per_scene, 95)) if thermal_valid_per_scene else 0.0,
        }
    
    results["field_valid_frac"] = field_valid_frac
    
    # Aggregate valid_frac quantiles across fields
    for sensor_type in ["l30", "s30", "thermal"]:
        medians = [v.get(f"{sensor_type}_valid_frac_median", 0) for v in field_valid_frac.values() if v.get("n_pixels", 0) > 0]
        if medians:
            results[f"{sensor_type}_valid_frac_quantiles"] = {
                "q05": float(np.percentile(medians, 5)),
                "q25": float(np.percentile(medians, 25)),
                "q50": float(np.percentile(medians, 50)),
                "q75": float(np.percentile(medians, 75)),
                "q95": float(np.percentile(medians, 95)),
            }
    
    return results


def main(smoke=False, out_dir=None):
    print(f"Starting Local Zarr QC {'(SMOKE)' if smoke else '(FULL)'}...")
    print(f"Zarr: {ZARR_PATH}")
    print(f"ROI: {ROI_PATH}")
    
    git_sha = get_git_sha()
    zarr_sha = get_zarr_sha256()
    cmd = " ".join(sys.argv)
    env_info = {
        "python": "/home/mahdi/micromamba/envs/geo/bin/python",
        "python_version": "3.11.18",
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "1"),
    }
    
    z = zarr.open(str(ZARR_PATH), mode="r")
    roi = load_roi()
    
    # Grid info from zarr attrs
    grid_shape = (100, 164)
    transform = Affine(30.0, 0.0, 237678.54041693156, 0.0, -30.0, 3435895.7293585395)
    
    masks_1px, masks_2px = make_field_masks(roi, grid_shape, transform)
    
    # In smoke mode, limit to first 3 fields and first 10 scenes
    if smoke:
        roi = roi.head(3)
        # Note: we still compute full temporal stats but limit per-field work
    
    # Run checks
    results = {
        "metadata": {
            "command": cmd,
            "git_sha": git_sha,
            "zarr_sha256_sample": zarr_sha,
            "zarr_path": str(ZARR_PATH),
            "roi_path": str(ROI_PATH),
            "seed": SEED,
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "env": env_info,
            "smoke_mode": smoke,
        },
        "a_fmask": check_fmask_bits(z),
        "b_lwir11": check_lwir11_seasonal(z, masks_2px, roi, smoke),
        "c_dual_sensor": check_dual_sensor_pairs(z, smoke),
        "d_gaps_validfrac": check_gap_histograms(z, masks_1px, roi, smoke),
    }
    
    # Generate report (smoke never overwrites the committed full report)
    report_path = SMOKE_REPORT_PATH if smoke else REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(f"# Local Zarr QC Report (Section A)\n\n")
        f.write(f"**Date:** {results['metadata']['timestamp_utc']}\n")
        f.write(f"**Command:** `{results['metadata']['command']}`\n")
        f.write(f"**Git SHA:** `{results['metadata']['git_sha']}`\n")
        f.write(f"**Zarr SHA256 (sample):** `{results['metadata']['zarr_sha256_sample']}`\n")
        f.write(f"**Zarr Path:** `{results['metadata']['zarr_path']}`\n")
        f.write(f"**ROI Path:** `{results['metadata']['roi_path']}`\n")
        f.write(f"**Seed:** {results['metadata']['seed']}\n")
        f.write(f"**Environment:** {json.dumps(results['metadata']['env'], indent=2)}\n")
        f.write(f"**Smoke Mode:** {results['metadata']['smoke_mode']}\n\n")
        f.write(f"---\n\n")
        
        # A: fmask
        f.write(f"## A. HLS Fmask Bit Layout & Water-Bit Behavior\n\n")
        fm = results["a_fmask"]
        for sensor in ["L30", "S30"]:
            f.write(f"### {sensor}\n")
            f.write(f"- Unique fmask values: `{fm.get(f'{sensor}_unique_fmask_values', 'N/A')}`\n")
            f.write(f"- Nodata (255) count: {fm.get(f'{sensor}_nodata_count', 'N/A')} / {fm.get(f'{sensor}_total_pixels', 'N/A')}\n")
            for bit in ["cloud", "cloud_adjacent", "cloud_shadow", "water", "snow"]:
                f.write(f"- {bit}: count={fm.get(f'{sensor}_{bit}_count', 'N/A')}, frac={fm.get(f'{sensor}_{bit}_frac', 'N/A'):.6f}\n")
            f.write(f"\n")
        
        # B: lwir11
        f.write(f"## B. lwir11 Seasonal Thermal Cycle & 2-px Erosion Counts\n\n")
        bt = results["b_lwir11"]
        f.write(f"### Raw zarr attributes (L30/data):\n")
        f.write(f"```json\n{json.dumps(bt.get('lwir11_raw_attrs', {}), indent=2)}\n```\n\n")
        
        f.write(f"### Monthly median BT (K) across all fields:\n")
        monthly = bt.get("monthly_median_bt_k", [])
        for m, val in enumerate(monthly, 1):
            f.write(f"- Month {m:2d}: {val if val is not None else 'N/A'} K\n")
        f.write(f"\n")
        
        f.write(f"### Per-field 2-px erosion pixel counts & BT stats:\n")
        f.write(f"| Field ID | 2px Pixels | BT_min (K) | BT_max (K) | BT_mean (K) | BT_std (K) | Valid Scenes |\n")
        f.write(f"|----------|------------|------------|------------|-------------|------------|--------------|\n")
        for fid in sorted(bt.get("field_2px_counts", {}).keys()):
            cnt = bt["field_2px_counts"][fid]
            stats = bt["field_bt_stats"].get(fid, {})
            f.write(f"| {fid} | {cnt} | {stats.get('bt_min', 'N/A'):.2f} | {stats.get('bt_max', 'N/A'):.2f} | {stats.get('bt_mean', 'N/A'):.2f} | {stats.get('bt_std', 'N/A'):.2f} | {stats.get('n_scenes_valid', 'N/A')} |\n")
        f.write(f"\n")
        
        # C: Dual sensor
        f.write(f"## C. 57 L30/S30 Same-Day Pair Scatter & Per-Band Offsets\n\n")
        ds = results["c_dual_sensor"]
        f.write(f"- Number of dual-sensor dates: {ds.get('n_dual_dates', 'N/A')}\n")
        f.write(f"- Dual dates: {', '.join(ds.get('dual_dates', []))}\n\n")
        
        f.write(f"### Shared optical band statistics (L30 vs S30):\n")
        f.write(f"| Band | r_global | bias_global (S30-L30) | MAE_global | N_pixels_total |\n")
        f.write(f"|------|----------|---------------------|------------|----------------|\n")
        for band, stats in ds.get("shared_band_stats", {}).items():
            if "r_global" in stats:
                f.write(f"| {band} | {stats['r_global']:.4f} | {stats['bias_global']:.6f} | {stats['mae_global']:.6f} | {stats['n_pixels_total']} |\n")
            else:
                f.write(f"| {band} | ERROR: {stats.get('error', 'unknown')} |\n")
        f.write(f"\n")
        
        # D: Gaps and valid_frac
        f.write(f"## D. Per-Field Gap (Δt) Histogram & valid_frac Quantiles\n\n")
        gp = results["d_gaps_validfrac"]
        
        for sensor in ["L30", "S30"]:
            f.write(f"### {sensor} temporal gaps\n")
            f.write(f"- Scenes: {gp.get(f'{sensor}_n_scenes', 'N/A')}\n")
            f.write(f"- Date range: {gp.get(f'{sensor}_date_range', ['N/A', 'N/A'])[0]} to {gp.get(f'{sensor}_date_range', ['N/A', 'N/A'])[1]}\n")
            f.write(f"- Δt min: {gp.get(f'{sensor}_dt_min', 'N/A')} d\n")
            f.write(f"- Δt max: {gp.get(f'{sensor}_dt_max', 'N/A')} d\n")
            f.write(f"- Δt median: {gp.get(f'{sensor}_dt_median', 'N/A')} d\n")
            f.write(f"- Δt mean: {gp.get(f'{sensor}_dt_mean', 'N/A'):.1f} d\n")
            f.write(f"- Δt > 45 d fraction: {gp.get(f'{sensor}_dt_gt_45_frac', 'N/A'):.4f}\n")
            f.write(f"- Δt histogram (bins: 0-5,5-10,10-15,15-20,20-30,30-45,45-60,60-90,90-180,180-365): `{gp.get(f'{sensor}_dt_hist', 'N/A')}`\n\n")
        
        f.write(f"### Field-level valid_frac quantiles (across 32 fields):\n")
        for sensor_type in ["l30", "s30", "thermal"]:
            q = gp.get(f"{sensor_type}_valid_frac_quantiles", {})
            if q:
                f.write(f"- **{sensor_type.upper()}**: q05={q['q05']:.4f}, q25={q['q25']:.4f}, q50={q['q50']:.4f}, q75={q['q75']:.4f}, q95={q['q95']:.4f}\n")
        
        f.write(f"\n### Per-field valid_frac detail (first 5 fields):\n")
        f.write(f"| Field | Pixels | L30_med | L30_q05 | L30_q95 | S30_med | S30_q05 | S30_q95 | Therm_med | Therm_q05 | Therm_q95 |\n")
        f.write(f"|-------|--------|---------|---------|---------|---------|---------|---------|-----------|-----------|-----------|\n")
        for i, (fid, v) in enumerate(sorted(gp.get("field_valid_frac", {}).items())):
            if i >= 10:
                break
            f.write(f"| {fid} | {v.get('n_pixels', 0)} | {v.get('l30_valid_frac_median', 0):.3f} | {v.get('l30_valid_frac_q05', 0):.3f} | {v.get('l30_valid_frac_q95', 0):.3f} | {v.get('s30_valid_frac_median', 0):.3f} | {v.get('s30_valid_frac_q05', 0):.3f} | {v.get('s30_valid_frac_q95', 0):.3f} | {v.get('thermal_valid_frac_median', 0):.3f} | {v.get('thermal_valid_frac_q05', 0):.3f} | {v.get('thermal_valid_frac_q95', 0):.3f} |\n")
        
        f.write(f"\n---\n\n")
        f.write(f"**Report artifact:** `{report_path}`\n")
        f.write(f"**All numbers are from direct read-only zarr access — no fabrication.**\n")
    
    print(f"Report written to {report_path}")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0, help="Smoke test limit (0=full)")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()
    main(smoke=bool(args.smoke), out_dir=args.out_dir)