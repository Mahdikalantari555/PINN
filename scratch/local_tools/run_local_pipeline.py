#!/usr/bin/env python
"""One-command local Stage-0 + field-series + Stage-1 input pipeline."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

def atomic_write_text(path, text):
    """Atomically replace a generated text artifact without touching source inputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def validate_stage0_report(report):
    """Fail closed on incomplete source/Zarr coverage or within-scene grid errors."""
    if report.get("read_only") is not True:
        raise RuntimeError("Stage-0 report is not explicitly marked read-only")
    products = report.get("products", {})
    for product in ("L30", "S30", "S1"):
        item = products.get(product)
        if not isinstance(item, dict) or int(item.get("n_scene_dirs", 0)) <= 0:
            raise RuntimeError(f"Stage-0 did not audit any {product} scenes")
        grid = item.get("grid_contract", {})
        if int(grid.get("n_scene_band_grid_mismatches", 0)) or int(grid.get("n_scene_band_crs_mismatches", 0)):
            raise RuntimeError(f"Stage-0 found within-scene band grid/CRS mismatches in {product}")
        if product == "S1":
            radiometry = item.get("radiometry_metadata", {})
            complete = int(radiometry.get("n_scenes_with_complete_measure_and_scale", 0))
            orbit_count = sum(int(v) for v in item.get("orbit_pass", {}).values())
            if complete != int(item["n_scene_dirs"]):
                raise RuntimeError("Stage-0 S1 radiometry measure/scale provenance is incomplete")
            if orbit_count != int(item["n_scene_dirs"]):
                raise RuntimeError("Stage-0 S1 orbit metadata is incomplete")
    zarr_check = report.get("zarr_verbatim_check")
    if not isinstance(zarr_check, dict):
        raise RuntimeError("Stage-0 report lacks the requested Zarr/source comparison")
    for group in ("L30", "S30"):
        item = zarr_check.get(group)
        if not isinstance(item, dict) or "error" in item:
            raise RuntimeError(f"Stage-0 Zarr group {group} could not be audited: {item}")
        if int(item.get("n_missing_or_ambiguous_source", 0)) != 0:
            raise RuntimeError(f"Stage-0 Zarr group {group} has missing/ambiguous source scenes")
        if int(item.get("n_compared", 0)) != int(item.get("n_time_slices", -1)):
            raise RuntimeError(f"Stage-0 Zarr group {group} was not fully compared across time")
        for scene in item.get("checks", []):
            bands = scene.get("bands", [])
            if not bands:
                raise RuntimeError(f"Stage-0 scene has no band comparisons: {group} {scene.get('date')}")
            for band in bands:
                if band.get("status") != "compared" or int(band.get("n_total_px", 0)) <= 0:
                    raise RuntimeError(
                        f"Stage-0 incomplete Zarr comparison: {group} {scene.get('date')} {band.get('band')}"
                    )


def _verify_artifact(path, expected_sha256=None, *, label="artifact", nonempty=True):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"ARTIFACT_MISSING: {label}: {path}")
    if nonempty and path.stat().st_size <= 0:
        raise RuntimeError(f"ARTIFACT_EMPTY: {label}: {path}")
    actual = _sha256(path)
    if expected_sha256 and actual != expected_sha256:
        raise RuntimeError(f"ARTIFACT_HASH_MISMATCH: {label}: {path}")
    return {"path": str(path), "sha256": actual, "size_bytes": int(path.stat().st_size)}


def verify_field_artifacts(out_dir, records, *, file_key="file", hash_key="sha256", label="field"):
    verified = []
    for record in records:
        name = record.get(file_key)
        digest = record.get(hash_key)
        if not name or not digest:
            raise RuntimeError(f"ARTIFACT_MANIFEST_INCOMPLETE: {label} record lacks file/hash")
        verified.append(_verify_artifact(Path(out_dir) / name, digest, label=f"{label}:{name}"))
    return verified


def validate_output_location(out_dir, inputs):
    """Reject output paths that overlap any declared source input."""
    out_dir = Path(out_dir).expanduser().resolve()
    for source in inputs:
        source = Path(source).expanduser().resolve()
        if out_dir == source or out_dir in source.parents or source in out_dir.parents:
            raise ValueError(
                f"Output directory overlaps source input: output={out_dir}, input={source}"
            )
    return out_dir


def run_pipeline(archive, zarr, roi, weather_dir, out_dir, expected_fields=32, erode_m=60.0, a2_test_year=2025, a2_anchor_mode="retrospective_wise"):
    from synthetic_piml_lab.stage0_pixel_audit import audit
    from local_tools import field_timeseries, stage1_tensor, pixel_series, pixel_a2_review
    import pixel_a2_pipeline
    archive, zarr, roi = [Path(p).expanduser().resolve() for p in (archive, zarr, roi)]
    weather_dir = Path(weather_dir).expanduser().resolve()
    out_dir = validate_output_location(out_dir, (archive, zarr, roi, weather_dir))
    for label, path in (("archive", archive), ("zarr", zarr), ("ROI", roi), ("weather directory", weather_dir)):
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if not archive.is_dir() or not zarr.is_dir() or not weather_dir.is_dir():
        raise ValueError("archive, zarr, and weather paths must be directories")
    if expected_fields < 1:
        raise ValueError("expected_fields must be >= 1")
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ValueError(f"Output path exists but is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {out_dir}. Use a fresh --out-dir; "
                "automatic overwrite/resume is intentionally disabled."
            )
    missing = [str(weather_dir / f"{p}_batch_manifest.json") for p in stage1_tensor.PASSES
               if not (weather_dir / f"{p}_batch_manifest.json").is_file()]
    if missing:
        raise FileNotFoundError("Missing weather batch manifests (fetch is a separate step):\n" + "\n".join(missing))
    out_dir.mkdir(parents=True, exist_ok=True)
    stage0_path = out_dir / "stage0_pixel_audit.json"
    stage0 = audit(archive, zarr)
    # Persist diagnostics even when the fail-closed gate rejects the archive.
    atomic_write_text(stage0_path, json.dumps(stage0, indent=2, sort_keys=True) + "\n")
    validate_stage0_report(stage0)
    pixel_dir = out_dir / "pixel_series"
    pixel_manifest = pixel_series.build(zarr, roi, pixel_dir, fields=None,
                                         erode_m=erode_m,
                                         calibration_end_date=f"{a2_test_year}-01-01")
    if not pixel_manifest.get("read_only") or len(pixel_manifest.get("fields", [])) != expected_fields:
        raise RuntimeError("pixel-level extraction manifest is incomplete or not read-only")
    pixel_manifest_path = pixel_dir / "pixel_series_manifest.json"
    pixel_artifacts = verify_field_artifacts(pixel_dir, pixel_manifest["fields"], label="pixel-series")
    pixel_manifest_artifact = _verify_artifact(pixel_manifest_path, label="pixel-series manifest")
    ts_dir = out_dir / "timeseries"
    field_timeseries.main(["--zarr", str(zarr), "--roi", str(roi), "--erode-m", str(erode_m), "--out-dir", str(ts_dir)])
    csv_path, provenance_path = ts_dir / "field_timeseries.csv", ts_dir / "run_manifest.json"
    if not csv_path.is_file() or not provenance_path.is_file():
        raise RuntimeError("field-timeseries stage did not produce CSV + provenance")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("csv_sha256") != _sha256(csv_path) or int(provenance.get("n_rows", 0)) <= 0:
        raise RuntimeError("field-timeseries output is empty or provenance hash/row count is invalid")
    field_csv_artifact = _verify_artifact(csv_path, provenance.get("csv_sha256"), label="field-timeseries CSV")
    field_summary_artifact = _verify_artifact(
        ts_dir / "field_summary.csv", provenance.get("summary_sha256"), label="field-timeseries summary CSV"
    )
    provenance_artifact = _verify_artifact(provenance_path, label="field-timeseries provenance")
    tensor_dir = out_dir / "stage1_tensor"
    manifest = stage1_tensor.build(csv_path, weather_dir, tensor_dir, fields=None, expected_fields=expected_fields)
    tensor_path = tensor_dir / "tensor.npz"
    if not tensor_path.is_file() or manifest.get("output_sha256") != _sha256(tensor_path):
        raise RuntimeError("Stage-1 tensor missing or output hash mismatch")
    tensor_artifact = _verify_artifact(tensor_path, manifest.get("output_sha256"), label="Stage-1 tensor")
    tensor_manifest_path = tensor_dir / "tensor_manifest.json"
    tensor_manifest_artifact = _verify_artifact(tensor_manifest_path, label="Stage-1 manifest")
    tensor_qa_artifact = _verify_artifact(tensor_dir / "tensor_qa.md", label="Stage-1 QA")
    with np.load(tensor_path, allow_pickle=False) as arrays:
        if "fields" not in arrays or len(arrays["fields"]) != expected_fields:
            raise RuntimeError("tensor field dimension does not match expected_fields")
        for fid in arrays["fields"]:
            prefix = f"f{int(fid)}_"
            for key in ("daily_dates", "obs_dates", "fc_dates", "label"):
                if prefix + key not in arrays or arrays[prefix + key].size == 0:
                    raise RuntimeError(f"tensor missing/empty array: {prefix + key}")
    a2_dir = out_dir / "pixel_a2"
    a2_manifest = pixel_a2_pipeline.run(pixel_dir, tensor_path, a2_dir, test_year=a2_test_year, anchor_mode=a2_anchor_mode)
    a2_status = a2_manifest.get("status", "unknown")
    if len(a2_manifest.get("fields", [])) != expected_fields:
        raise RuntimeError("A2 manifest field count does not match expected_fields")
    a2_artifacts = []
    for field in a2_manifest["fields"]:
        a2_artifacts.extend(verify_field_artifacts(
            a2_dir, [field], label=f"A2 scores field {field.get('field')}"
        ))
        diagnostics = field.get("diagnostics_file")
        diagnostics_sha = field.get("diagnostics_sha256")
        if not diagnostics or not diagnostics_sha:
            raise RuntimeError(f"ARTIFACT_MANIFEST_INCOMPLETE: A2 diagnostics field {field.get('field')}")
        a2_artifacts.append(_verify_artifact(
            a2_dir / diagnostics, diagnostics_sha, label=f"A2 diagnostics field {field.get('field')}"
        ))
    a2_manifest_artifact = _verify_artifact(a2_dir / "pixel_a2_manifest.json", label="A2 manifest")
    review_path = out_dir / "pixel_a2_review.md"
    atomic_write_text(review_path, pixel_a2_review.render(pixel_manifest,a2_manifest))
    stage0_artifact = _verify_artifact(stage0_path, label="Stage-0 audit")
    review_artifact = _verify_artifact(review_path, label="A2 review")
    artifacts = ([stage0_artifact, pixel_manifest_artifact, *pixel_artifacts,
                  field_csv_artifact, field_summary_artifact, provenance_artifact,
                  tensor_artifact, tensor_manifest_artifact, tensor_qa_artifact,
                  *a2_artifacts, a2_manifest_artifact, review_artifact])
    inventory_path = out_dir / "artifact_inventory.json"
    atomic_write_text(inventory_path, json.dumps({
        "schema_version": 1, "status": "verified",
        "artifacts": artifacts,
        "verification": "all listed files exist, are non-empty, and manifest-declared hashes match",
    }, indent=2, sort_keys=True) + "\\n")
    inventory_artifact = _verify_artifact(inventory_path, label="artifact inventory")
    summary = {
        "status": "completed_review_required",
        "artifact_inventory": str(inventory_path),
        "artifact_inventory_sha256": inventory_artifact["sha256"],
        "execution_status": "success",
        "claim_level": "Stage-0/Stage-1 integrity plus synthetic-tested pixel A1/A2 diagnostics; no archive validation or stress claim",
        "archive": str(archive), "zarr": str(zarr), "roi": str(roi), "weather_dir": str(weather_dir),
        "expected_fields": expected_fields, "stage0_report": str(stage0_path),
        "pixel_series_manifest": str(pixel_dir / "pixel_series_manifest.json"),
        "pixel_series_artifacts": pixel_artifacts,
        "pixel_series_manifest_sha256": pixel_manifest_artifact["sha256"],
        "field_timeseries_artifacts": [field_csv_artifact, field_summary_artifact, provenance_artifact],
        "stage1_artifacts": [tensor_manifest_artifact, tensor_qa_artifact],
        "a2_artifacts": a2_artifacts,
        "a2_manifest_sha256": a2_manifest_artifact["sha256"],
        "pixel_fields": len(pixel_manifest["fields"]),
        "pixel_a2_manifest": str(a2_dir / "pixel_a2_manifest.json"),
        "pixel_a2_review": str(review_path),
        "pixel_a2_status": a2_status,
        "pixel_a2_anchor_mode": a2_anchor_mode,
        "pixel_a2_coverage": a2_manifest.get("coverage", {}),
        "pixel_a2_archive_acceptance": a2_manifest.get("archive_acceptance", "NOT_REPORTED"),
        "pixel_a2_agdd_fits": sum(x["fit_counts"]["agdd"] for x in a2_manifest["fields"]),
        "pixel_a2_agdd_scored_pixels": sum(x.get("score_coverage", {}).get("agdd", {}).get("pixels", 0) for x in a2_manifest["fields"]),
        "pixel_a2_anchor_counts": {str(x["field"]): x.get("anchor_counts", {}) for x in a2_manifest["fields"]},
        "pixel_a2_event_counts": {str(x["field"]): x.get("event_counts", {}) for x in a2_manifest["fields"]},
        "pixel_a2_multi_event_pixels": {str(x["field"]): x.get("multi_event_pixels", {}) for x in a2_manifest["fields"]},
        "timeseries_csv": str(csv_path), "timeseries_sha256": provenance["csv_sha256"],
        "tensor": str(tensor_path), "tensor_sha256": manifest["output_sha256"],
        "tensor_manifest": str(tensor_dir / "tensor_manifest.json"),
        "tensor_qa": str(tensor_dir / "tensor_qa.md"),
    }
    atomic_write_text(out_dir / "local_pipeline_summary.json", json.dumps(summary, indent=2) + "\n")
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
    ap.add_argument("--a2-test-year", type=int, default=2025)
    ap.add_argument("--a2-anchor-mode", choices=("retrospective_wise", "online_trailing"), default="retrospective_wise")
    args = ap.parse_args(argv)
    try:
        result = run_pipeline(args.archive, args.zarr, args.roi, args.weather_dir, args.out_dir, args.expected_fields, args.erode_m, args.a2_test_year, args.a2_anchor_mode)
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
