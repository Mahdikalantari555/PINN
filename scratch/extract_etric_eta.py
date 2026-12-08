#!/usr/bin/env python
"""Extract METRIC ETaDaily zonal medians as a TARGET-ONLY table (read-only).

Provenance: scratch/etric_target_provenance.json. ETaDaily is never an input
feature; it is the supervised emulation target. [L2 ceiling]
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scratch/local_tools"))
from common import load_roi  # noqa: E402

DEFAULT_SRC = Path("/home/mahdi/RS/Thesis/Data/Metric/products/ETaDaily")
DEFAULT_OUT = ROOT / "scratch/results/gapfill"
YEARS = (2020, 2021, 2022, 2023, 2024, 2025)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--roi", default="/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-scenes", type=int, default=None)
    args = ap.parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    roi = load_roi(args.roi)
    scenes = sorted(p for p in Path(args.src).glob("ETaDaily_*_AOI.tif")
                    if re.search(r"(\d{4}-\d{2}-\d{2})", p.name)
                    and int(re.search(r"(\d{4})-", p.name).group(1)) in YEARS)
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    if not scenes:
        raise SystemExit("[FATAL] no ETaDaily scenes found")
    rows = []
    for k, p in enumerate(scenes, 1):
        date = re.search(r"(\d{4}-\d{2}-\d{2})", p.name).group(1)
        with rasterio.open(p) as r:
            a = r.read(1).astype("float32")
            masks = [geometry_mask([g.buffer(-60.0)], transform=r.transform, invert=True,
                                   out_shape=r.shape) for g in roi.geometry]
            for fid, mask in zip(roi["OGC_FID"].astype(int), masks):
                vals = a[mask]
                vals = vals[np.isfinite(vals)]
                if vals.size < 9:
                    continue
                rows.append({"field": int(fid), "date": date,
                             "eta_daily": float(np.median(vals)), "n_pixels": int(vals.size),
                             "scene": p.name})
        if k % 50 == 0 or k == len(scenes):
            print(f"[eta] {k}/{len(scenes)} scenes, {len(rows)} rows")
    df = pd.DataFrame(rows)
    df.to_csv(out / "etric_eta_target.csv", index=False)
    manifest = {"created_utc": pd.Timestamp.utcnow().isoformat(),
                "source_root": str(args.src), "roi": str(args.roi),
                "role": "TARGET ONLY — never a model input", "units": "mm/day",
                "n_scenes": len(scenes), "n_rows": len(df), "n_fields": int(df.field.nunique()),
                "date_min": df.date.min(), "date_max": df.date.max(),
                "eta_median": float(df.eta_daily.median()),
                "eta_p01_p99": [float(np.percentile(df.eta_daily, 1)), float(np.percentile(df.eta_daily, 99))],
                "source_sha256_sample": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in scenes[:3]},
                "claim": "[L2] model-product emulation target, not ground truth"}
    (out / "etric_eta_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[csv] {out / 'etric_eta_target.csv'} rows={len(df)} fields={df.field.nunique()} "
          f"dates={df.date.nunique()} eta_med={df.eta_daily.median():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
