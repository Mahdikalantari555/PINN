#!/usr/bin/env python
"""One-command local Stage-0 + field-series + Stage-1 input pipeline."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def run_pipeline(archive, zarr, roi, weather_dir, out_dir, expected_fields=32, erode_m=60.0):
    from synthetic_piml_lab.stage0_pixel_audit import audit
    from local_tools import field_timeseries, stage1_tensor
    archive, zarr, roi = [Path(p).expanduser().resolve() for p in (archive, zarr, roi)]
    weather_dir, out_dir = Path(weather_dir).expanduser().resolve(), Path(out_dir).expanduser().resolve()
    for label, path in (("archive", archive), ("zarr", zarr), ("ROI", roi), ("weather directory", weather_dir)):
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if not archive.is_dir() or not zarr.is_dir() or not weather_dir.is_dir():
        raise ValueError("archive, zarr, and weather paths must be directories")
    if expected_fields < 1:
        raise ValueError("expected_fields must be >= 1")
    missing = [str(weather_dir / f"{p}_batch_manifest.json") for p in stage1_tensor.PASSES
               if not (weather_dir / f"{p}_batch_manifest.json").is_file()]
    if missing:
        raise FileNotFoundError("Missing weather batch manifests (fetch is a separate step):\n" + "\n".join(missing))
    out_dir.mkdir(parents=True, exist_ok=True)
    stage0_path = out_dir / "stage0_pixel_audit.json"
    stage0 = audit(archive, zarr)
    stage0_path.write_text(json.dumps(stage0, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ts_dir = out_dir / "timeseries"
    field_timeseries.main(["--zarr", str(zarr), "--roi", str(roi), "--erode-m", str(erode_m), "--out-dir", str(ts_dir)])
    csv_path, provenance_path = ts_dir / "field_timeseries.csv", ts_dir / "run_manifest.json"
    if not csv_path.is_file() or not provenance_path.is_file():
        raise RuntimeError("field-timeseries stage did not produce CSV + provenance")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("csv_sha256") != _sha256(csv_path) or int(provenance.get("n_rows", 0)) <= 0:
        raise RuntimeError("field-timeseries output is empty or provenance hash/row count is invalid")
    tensor_dir = out_dir / "stage1_tensor"
    manifest = stage1_tensor.build(csv_path, weather_dir, tensor_dir, fields=None, expected_fields=expected_fields)
    tensor_path = tensor_dir / "tensor.npz"
    if not tensor_path.is_file() or manifest.get("output_sha256") != _sha256(tensor_path):
        raise RuntimeError("Stage-1 tensor missing or output hash mismatch")
    with np.load(tensor_path, allow_pickle=False) as arrays:
        if "fields" not in arrays or len(arrays["fields"]) != expected_fields:
            raise RuntimeError("tensor field dimension does not match expected_fields")
        for fid in arrays["fields"]:
            prefix = f"f{int(fid)}_"
            for key in ("daily_dates", "obs_dates", "fc_dates", "label"):
                if prefix + key not in arrays or arrays[prefix + key].size == 0:
                    raise RuntimeError(f"tensor missing/empty array: {prefix + key}")
    summary = {
        "status": "success",
        "claim_level": "Stage-0/Stage-1 input integrity only; no model or stress validation",
        "archive": str(archive), "zarr": str(zarr), "roi": str(roi), "weather_dir": str(weather_dir),
        "expected_fields": expected_fields, "stage0_report": str(stage0_path),
        "timeseries_csv": str(csv_path), "timeseries_sha256": provenance["csv_sha256"],
        "tensor": str(tensor_path), "tensor_sha256": manifest["output_sha256"],
        "tensor_manifest": str(tensor_dir / "tensor_manifest.json"),
        "tensor_qa": str(tensor_dir / "tensor_qa.md"),
    }
    (out_dir / "local_pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", required=True, help="MPC archive root containing L30/S30/S1")
    ap.add_argument("--zarr", required=True, help="Stage-0 HLS Zarr directory")
    ap.add_argument("--roi", required=True, help="Farms GeoJSON")
    ap.add_argument("--weather-dir", default="scratch/results/weather_stage1")
    ap.add_argument("--out-dir", default="scratch/results/local_run")
    ap.add_argument("--expected-fields", type=int, default=32)
    ap.add_argument("--erode-m", type=float, default=60.0)
    args = ap.parse_args(argv)
    try:
        result = run_pipeline(args.archive, args.zarr, args.roi, args.weather_dir, args.out_dir, args.expected_fields, args.erode_m)
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
