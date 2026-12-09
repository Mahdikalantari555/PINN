"""Per-pixel NDVI/SAVI/EVI2/NDMI time series (observation-derived indices, not labels)."""
import argparse, sys, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from .common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                         evi2, field_mask, git_sha, load_roi, l30_bt_k, ndmi, open_zarr,
                         qa_invalid, rendvi, savi, utc_now, write_json)
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (DEFAULT_OUT, DEFAULT_ROI, DEFAULT_ZARR, L30_BANDS, S30_BANDS,
                        evi2, field_mask, git_sha, load_roi, l30_bt_k, ndmi, open_zarr,
                        qa_invalid, rendvi, savi, utc_now, write_json)

ROOT = Path("/home/mahdi/RS/Thesis/PINN")
DEFAULT_TS = ROOT / "scratch/results/local_run/timeseries/field_timeseries.csv"
OUT = ROOT / "scratch/results/local_run/pixel_timeseries"


def log(msg):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)


def run_field(z, roi_row, bands, sensor_idx, erode_m=60.0, max_dates=None, progress=None):
    mask = field_mask(roi_row.geometry, erode_m=erode_m)
    idxs = np.argwhere(mask)
    n_px = len(idxs)
    # stable pixel id map: (r,c) -> flattened index in mask order
    pid_map = {}
    for k, (r, c) in enumerate(idxs):
        pid_map[(int(r), int(c))] = int(r * mask.shape[1] + c)
    data = z[sensor_idx]["data"]
    fm = z[sensor_idx]["fmask"]
    times = pd.to_datetime(z[sensor_idx]["time"][:])
    need = ["red", "nir08", "swir16"]
    bidx = {b: bands.index(b) for b in need}
    ndates = len(times) if max_dates is None else min(len(times), max_dates)
    chunks = []
    t0 = time.time()
    for i in range(ndates):
        t = times[i]
        inv = qa_invalid(fm[i], include_water=True)
        band_arrays = {}
        band_valid = {}
        for b, bi in bidx.items():
            band = data[i, bi]
            v = mask & ~inv & np.isfinite(band) & (band > 0)
            band_arrays[b] = band
            band_valid[b] = v
        valid_core = band_valid["red"] & band_valid["nir08"] & band_valid["swir16"]
        # vectorized over valid pixels
        rr, cc = np.where(valid_core & mask)
        if len(rr) == 0:
            continue
        redv = band_arrays["red"][rr, cc].astype(float)
        nirv = band_arrays["nir08"][rr, cc].astype(float)
        swirv = band_arrays["swir16"][rr, cc].astype(float)
        den = nirv + redv
        ndvi = np.where(np.abs(den) > 1e-9, (nirv - redv) / np.where(np.abs(den) > 1e-9, den, 1.0), np.nan)
        savi_v = savi(redv, nirv)
        evi2_v = evi2(redv, nirv)
        ndmi_v = ndmi(nirv, swirv)
        pids = np.array([pid_map[(int(r), int(c))] for r, c in zip(rr, cc)])
        chunk = pd.DataFrame({
            "pixel_id": pids, "row": rr.astype(int), "col": cc.astype(int),
            "date": str(t.date()), "sensor": sensor_idx,
            "NDVI": ndvi, "SAVI": savi_v, "EVI2": evi2_v, "NDMI": ndmi_v,
        })
        chunks.append(chunk)
        if progress is not None:
            progress(i + 1, ndates)
    if chunks:
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.DataFrame(columns=["pixel_id", "row", "col", "date", "sensor", "NDVI", "SAVI", "EVI2", "NDMI"])
    return df, n_px


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zarr", default=str(DEFAULT_ZARR))
    ap.add_argument("--roi", default=str(DEFAULT_ROI))
    ap.add_argument("--fields", default=None)
    ap.add_argument("--max-fields", type=int, default=None)
    ap.add_argument("--max-dates", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    z = open_zarr(args.zarr)
    roi = load_roi(args.roi)
    if args.fields:
        fids = [int(x) for x in args.fields.split(",")]
    else:
        fids = list(roi["OGC_FID"].astype(int))
    if args.max_fields:
        fids = fids[:args.max_fields]
    if args.smoke:
        fids = fids[:3]
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    log(f"START fields={len(fids)} max_dates={args.max_dates}")
    t_all = time.time()
    for fi, fid in enumerate(fids, 1):
        row = roi[roi["OGC_FID"].astype(int) == fid].iloc[0]
        for sensor_idx, bands in [("L30", L30_BANDS), ("S30", S30_BANDS)]:
            ts = time.time()
            def progress(done, total):
                if done % 50 == 0 or done == total:
                    elapsed = time.time() - ts
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (total - done) / rate if rate > 0 else 0
                    log(f"field {fid} {sensor_idx}: {done}/{total} dates, elapsed {elapsed:.1f}s, ETA {eta:.1f}s")
            df, n_px = run_field(z, row, bands, sensor_idx, max_dates=args.max_dates, progress=progress)
            path = out / f"field_{fid}_{sensor_idx}.csv"
            df.to_csv(path, index=False)
            log(f"field {fid} {sensor_idx}: done in {time.time()-ts:.1f}s, rows={len(df)}, pixels={n_px} -> {path}")
    prov = {"source_zarr": args.zarr, "roi": args.roi, "fields": fids,
            "n_fields": len(fids), "created": str(pd.Timestamp.utcnow())}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    log(f"FINISH total {time.time()-t_all:.1f}s")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
EOF
