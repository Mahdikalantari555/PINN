#!/usr/bin/env python
"""Stage-2 S1 feature extraction from MPC clear-scene GeoTIFFs (read-only).

Reprojects each RTC gamma-0 VV/VH scene from its native 10 m grid to the HLS
30 m grid, applies the 2-px (60 m) eroded farm mask, and records zonal medians
in dB per field/date, with orbit identity. Provenance: scratch/s1_provenance.json.
Outputs are git-ignored; S1 is a covariate only, never ground truth. [L2 ceiling]
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch/local_tools"))
from common import DEFAULT_ROI, LOCAL_GRID_SHAPE, LOCAL_TRANSFORM_AFFINE, field_mask, load_roi  # noqa: E402

DEFAULT_S1 = Path("/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025/S1")
DEFAULT_OUT = ROOT / "scratch/results/gapfill"
DST_TRANSFORM = Affine(*LOCAL_TRANSFORM_AFFINE)
CLIP_DB = (-30.0, 5.0)


def scene_rows(scene_dir, masks, field_ids, reproject_bands=True):
    meta = json.loads((scene_dir / "MTL.json").read_text())
    date = str(meta["datetime"])[:10]
    vals = {}
    for pol in ("vv", "vh"):
        path = scene_dir / f"{pol}.tif"
        with rasterio.open(path) as src:
            raw = src.read(1).astype("float32")
            raw = np.where(np.isfinite(raw) & (raw > 0), raw, np.nan)
            dst = np.full(LOCAL_GRID_SHAPE, np.nan, dtype="float32")
            reproject(source=raw, destination=dst, src_transform=src.transform, src_crs=src.crs,
                      src_nodata=0.0, dst_transform=DST_TRANSFORM, dst_crs=src.crs,
                      dst_nodata=np.nan, resampling=Resampling.average)
        vals[pol] = dst
    rows = []
    for fid, mask in zip(field_ids, masks):
        a, b = vals["vv"][mask], vals["vh"][mask]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 9:
            continue
        vv = float(np.median(a[ok]))
        vh = float(np.median(b[ok]))
        vv_db = float(np.clip(10.0 * np.log10(max(vv, 1e-6)), *CLIP_DB))
        vh_db = float(np.clip(10.0 * np.log10(max(vh, 1e-6)), *CLIP_DB))
        rows.append({"date": date, "field": int(fid), "s1_vv_db": vv_db, "s1_vh_db": vh_db,
                     "s1_vh_minus_vv_db": vh_db - vv_db, "s1_valid_frac": float(ok.mean()),
                     "s1_platform": str(meta["platform"]).upper().replace("SENTINEL-", "S"),
                     "s1_orbit_state": str(meta["orbit_state"]),
                     "s1_relative_orbit": int(meta["relative_orbit"]),
                     "s1_absolute_orbit": int(meta["absolute_orbit"]),
                     "s1_scene": scene_dir.name})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s1-dir", default=str(DEFAULT_S1))
    ap.add_argument("--roi", default=str(DEFAULT_ROI))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-scenes", type=int, default=None, help="smoke mode: first N scenes")
    ap.add_argument("--fields", default=None, help="comma-separated OGC_FID subset")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    roi = load_roi(args.roi)
    if args.fields:
        wanted = {int(x) for x in args.fields.split(",")}
        roi = roi[roi["OGC_FID"].astype(int).isin(wanted)]
    fields = roi["OGC_FID"].astype(int).to_numpy()
    masks = [field_mask(g) for g in roi.geometry]
    scenes = sorted(p for p in Path(args.s1_dir).iterdir() if p.is_dir())
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    if not scenes:
        raise SystemExit("[FATAL] no S1 scenes found")
    rows, scene_meta = [], []
    for k, sd in enumerate(scenes, 1):
        rows.extend(scene_rows(sd, masks, fields))
        mtl = sd / "MTL.json"
        scene_meta.append({"scene": sd.name, "date": str(json.loads(mtl.read_text())["datetime"])[:10],
                           "mtl_sha256": hashlib.sha256(mtl.read_bytes()).hexdigest(),
                           "vv_bytes": (sd / "vv.tif").stat().st_size,
                           "vh_bytes": (sd / "vh.tif").stat().st_size})
        if k % 50 == 0 or k == len(scenes):
            print(f"[s1] {k}/{len(scenes)} scenes, {len(rows)} field-scene rows")
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("[FATAL] no field-scene rows extracted")
    df.to_csv(out / "s1_features.csv", index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "stage": "Stage 2 (declared in scratch/s1_provenance.json)",
        "source_root": str(args.s1_dir), "roi": str(args.roi),
        "n_scenes": len(scenes), "n_field_scene_rows": len(df),
        "n_fields": int(df.field.nunique()), "date_min": df.date.min(), "date_max": df.date.max(),
        "clip_dB": CLIP_DB, "target_grid": LOCAL_GRID_SHAPE,
        "transform": LOCAL_TRANSFORM_AFFINE, "erode_m": 60.0,
        "claim": "[L2] S1 input covariate only — no stress label, no ground truth",
        "scenes": scene_meta,
    }
    (out / "s1_extraction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[csv] {out / 's1_features.csv'} rows={len(df)} fields={df.field.nunique()} "
          f"dates={df.date.nunique()} vv_db_med={df.s1_vv_db.median():.3f} "
          f"vh_db_med={df.s1_vh_db.median():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
