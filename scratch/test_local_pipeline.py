import hashlib, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools import run_local_pipeline as runner


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_mocked_local_pipeline_runs_all_stages_and_verifies_outputs(tmp_path, monkeypatch):
    archive, zarr, roi, weather, out = [tmp_path / x for x in ("archive", "data.zarr", "farms.geojson", "weather", "out")]
    archive.mkdir(); zarr.mkdir(); weather.mkdir(); roi.write_text("{}")
    from local_tools import field_timeseries, stage1_tensor, pixel_series
    import pixel_a2_pipeline
    for name in stage1_tensor.PASSES:
        (weather / f"{name}_batch_manifest.json").write_text("{}")

    valid_report = {
        "read_only": True, "mock": True,
        "products": {p: {"n_scene_dirs": 1, "grid_contract": {
            "n_scene_band_grid_mismatches": 0, "n_scene_band_crs_mismatches": 0
        }, **({
            "radiometry_metadata": {"n_scenes_with_complete_measure_and_scale": 1},
            "orbit_pass": {"ascending_rel1": 1}
        } if p == "S1" else {})} for p in ("L30", "S30", "S1")},
        "zarr_verbatim_check": {g: {
            "n_time_slices": 1, "n_compared": 1, "n_missing_or_ambiguous_source": 0,
            "checks": [{"date": "2020-01-01", "bands": [
                {"band": "red", "status": "compared", "n_total_px": 4}
            ]}]
        } for g in ("L30", "S30")}
    }
    monkeypatch.setattr("synthetic_piml_lab.stage0_pixel_audit.audit",
                        lambda a, z: valid_report)

    def fake_timeseries(argv):
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        out_dir.mkdir(parents=True)
        csv = out_dir / "field_timeseries.csv"
        csv.write_text("field,date,sensor,SAVI,EVI2,NDMI,valid_frac,BT_K,RENDVI\n184,2020-01-01,L30,0.4,0.5,0.2,1.0,288.0,\n")
        summary_csv = out_dir / "field_summary.csv"
        summary_csv.write_text("field,sensor,n_scenes\n184,L30,1\n")
        (out_dir / "run_manifest.json").write_text(json.dumps({
            "csv_sha256": _sha(csv), "summary_sha256": _sha(summary_csv),
            "n_rows": 1, "fields": [184]
        }))
        return 0

    def fake_build(csv_path, weather_dir, tensor_dir, fields=None, expected_fields=32):
        tensor_dir = Path(tensor_dir); tensor_dir.mkdir(parents=True)
        tensor = tensor_dir / "tensor.npz"
        np.savez_compressed(tensor, fields=np.array([184]), f184_daily_dates=np.array(["2020-01-01"]),
                            f184_obs_dates=np.array(["2020-01-01"]), f184_fc_dates=np.array(["2025-10-01"]),
                            f184_label=np.array(["causal_nowcast_early"]))
        (tensor_dir / "tensor_manifest.json").write_text("{}")
        (tensor_dir / "tensor_qa.md").write_text("# QA\n")
        return {"output_sha256": _sha(tensor)}

    def fake_pixels(zarr_path, roi_path, out_dir, **kwargs):
        out_dir = Path(out_dir); out_dir.mkdir(parents=True)
        cube = out_dir / "field_184_pixels.npz"
        np.savez_compressed(cube, dates=np.array(["2020-01-01"]))
        manifest = {"read_only": True, "fields": [{"field": 184, "file": cube.name, "sha256": _sha(cube)}]}
        (out_dir / "pixel_series_manifest.json").write_text(json.dumps(manifest))
        return manifest

    a2_kwargs={}
    def fake_a2(pixel_dir, tensor_path, out_dir, **kwargs):
        a2_kwargs.update(kwargs)
        out_dir = Path(out_dir); out_dir.mkdir(parents=True)
        score = out_dir / "field_184_a2_scores.npz"
        np.savez_compressed(score, scores=np.array([np.nan]))
        diagnostic = out_dir / "field_184_a2_diagnostics.json"
        diagnostic.write_text("{}")
        manifest = {"status": "blocked_no_eligible_agdd_pixels",
                    "fields": [{"field": 184, "file": score.name, "sha256": _sha(score),
                                "diagnostics_file": diagnostic.name, "diagnostics_sha256": _sha(diagnostic),
                                "fit_counts": {"agdd": 0}, "score_coverage": {"agdd": {"pixels": 0, "total_pixels": 1}},
                                "anchor_counts": {}, "event_counts": {}, "multi_event_pixels": {}}]}
        (out_dir / "pixel_a2_manifest.json").write_text(json.dumps(manifest))
        return manifest

    monkeypatch.setattr(pixel_a2_pipeline, "run", fake_a2)
    monkeypatch.setattr(pixel_series, "build", fake_pixels)
    monkeypatch.setattr(field_timeseries, "main", fake_timeseries)
    monkeypatch.setattr(stage1_tensor, "build", fake_build)
    result = runner.run_pipeline(archive, zarr, roi, weather, out, expected_fields=1, a2_anchor_mode="online_trailing")

    assert result["status"] == "completed_review_required"
    assert result["execution_status"] == "success"
    assert result["pixel_a2_anchor_mode"] == "online_trailing"
    assert a2_kwargs["anchor_mode"] == "online_trailing"
    assert json.loads((out / "stage0_pixel_audit.json").read_text())["mock"] is True
    assert (out / "pixel_series" / "pixel_series_manifest.json").is_file()
    assert (out / "pixel_a2" / "pixel_a2_manifest.json").is_file()
    assert (out / "pixel_a2_review.md").is_file()
    assert "diagnostic only" in (out / "pixel_a2_review.md").read_text()
    assert (out / "timeseries" / "run_manifest.json").is_file()
    assert (out / "stage1_tensor" / "tensor.npz").is_file()
    assert json.loads((out / "local_pipeline_summary.json").read_text())["claim_level"].startswith("Stage-0/Stage-1")


def test_runner_fails_before_work_when_weather_manifests_missing(tmp_path):
    archive, zarr, roi, weather = [tmp_path / x for x in ("archive", "data.zarr", "farms.geojson", "weather")]
    archive.mkdir(); zarr.mkdir(); weather.mkdir(); roi.write_text("{}")
    import pytest
    with pytest.raises(FileNotFoundError, match="Missing weather batch manifests"):
        runner.run_pipeline(archive, zarr, roi, weather, tmp_path / "out", expected_fields=1)

def test_stage0_gate_rejects_missing_zarr_comparison():
    import pytest
    with pytest.raises(RuntimeError, match="lacks the requested Zarr/source comparison"):
        runner.validate_stage0_report({"read_only": True, "products": {
            p: {"n_scene_dirs": 1, "grid_contract": {},
                **({"radiometry_metadata": {"n_scenes_with_complete_measure_and_scale": 1},
                    "orbit_pass": {"ascending_rel1": 1}} if p == "S1" else {})}
            for p in ("L30", "S30", "S1")
        }})


def test_runner_enforces_stage0_gate_before_extraction(tmp_path, monkeypatch):
    import pytest
    archive, zarr, roi, weather = [tmp_path / x for x in ("archive", "data.zarr", "farms.geojson", "weather")]
    archive.mkdir(); zarr.mkdir(); weather.mkdir(); roi.write_text("{}")
    from local_tools import field_timeseries, stage1_tensor
    for name in stage1_tensor.PASSES:
        (weather / f"{name}_batch_manifest.json").write_text("{}")
    monkeypatch.setattr("synthetic_piml_lab.stage0_pixel_audit.audit",
                        lambda a, z: {"read_only": True, "products": {}, "zarr_verbatim_check": {}})
    monkeypatch.setattr(field_timeseries, "main",
                        lambda argv: pytest.fail("field extraction ran despite invalid Stage-0 report"))
    with pytest.raises(RuntimeError, match="did not audit any L30 scenes"):
        runner.run_pipeline(archive, zarr, roi, weather, tmp_path / "out", expected_fields=1)
    assert (tmp_path / "out" / "stage0_pixel_audit.json").is_file()



def test_runner_rejects_output_directory_inside_source_archive(tmp_path):
    import pytest
    archive = tmp_path / "archive"
    archive.mkdir()
    with pytest.raises(ValueError, match="Output directory overlaps source input"):
        runner.run_pipeline(
            archive, tmp_path / "zarr", tmp_path / "roi.geojson",
            tmp_path / "weather", archive / "generated-output", expected_fields=1,
        )
    assert not (archive / "generated-output").exists()


def test_output_location_rejects_parent_of_source_input(tmp_path):
    import pytest
    source = tmp_path / "archive"
    source.mkdir()
    with pytest.raises(ValueError, match="Output directory overlaps source input"):
        runner.validate_output_location(tmp_path, (source,))



def test_atomic_write_text_replaces_file_without_leaving_temp_artifacts(tmp_path):
    target = tmp_path / "reports" / "summary.json"
    runner.atomic_write_text(target, '{"status":"first"}\n')
    assert target.read_text(encoding="utf-8") == '{"status":"first"}\n'
    runner.atomic_write_text(target, '{"status":"second"}\n')
    assert target.read_text(encoding="utf-8") == '{"status":"second"}\n'
    assert list(target.parent.glob("*.tmp")) == []
    assert list(target.parent.glob(".*.tmp")) == []



def test_runner_refuses_nonempty_output_directory_to_prevent_stale_artifacts(tmp_path):
    archive, zarr, roi, weather, out = [
        tmp_path / name for name in ("archive", "zarr", "roi.geojson", "weather", "out")
    ]
    archive.mkdir()
    zarr.mkdir()
    roi.write_text("{}", encoding="utf-8")
    weather.mkdir()
    out.mkdir()
    sentinel = out / "old-run.txt"
    sentinel.write_text("stale", encoding="utf-8")
    import pytest
    with pytest.raises(FileExistsError, match="Use a fresh --out-dir"):
        runner.run_pipeline(archive, zarr, roi, weather, out, expected_fields=1)
    assert sentinel.read_text(encoding="utf-8") == "stale"
    assert not (out / "stage0_pixel_audit.json").exists()

def test_common_atomic_npz_is_readable_and_leaves_no_temporary_files(tmp_path):
    from local_tools.common import atomic_savez_compressed
    target = tmp_path / "nested" / "cube.npz"
    atomic_savez_compressed(target, values=np.arange(12, dtype=np.float32))
    with np.load(target, allow_pickle=False) as data:
        assert data["values"].tolist() == list(range(12))
    assert list(target.parent.glob("*.tmp")) == []
    assert list(target.parent.glob(".*.tmp")) == []


def test_artifact_verifier_rejects_hash_mismatch(tmp_path):
    import pytest
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"actual")
    with pytest.raises(RuntimeError, match="ARTIFACT_HASH_MISMATCH"):
        runner._verify_artifact(path, "0" * 64, label="test artifact")

