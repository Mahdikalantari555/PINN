from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preflight_local_pipeline as preflight


def test_scene_inventory_reports_products_and_dates(tmp_path):
    for product in preflight.PRODUCTS:
        (tmp_path / product / "2020-01-05__tile__scene").mkdir(parents=True)
        (tmp_path / product / "2021-06-07__tile__scene").mkdir()
    result = preflight._scene_inventory(tmp_path)
    assert set(result) == {"L30", "S30", "S1"}
    assert result["L30"]["scene_count"] == 2
    assert result["L30"]["date_min"] == "2020-01-05"
    assert result["L30"]["date_max"] == "2021-06-07"


def test_scene_inventory_fails_when_product_missing(tmp_path):
    (tmp_path / "L30" / "2020-01-05__scene").mkdir(parents=True)
    with pytest.raises(ValueError, match="ARCHIVE_PRODUCT_MISSING"):
        preflight._scene_inventory(tmp_path)


def test_scene_inventory_fails_on_invalid_scene_date(tmp_path):
    for product in preflight.PRODUCTS:
        (tmp_path / product / "not-a-date__scene").mkdir(parents=True)
    with pytest.raises(ValueError, match="ARCHIVE_SCENE_DATE_INVALID"):
        preflight._scene_inventory(tmp_path)


def test_main_returns_blocked_for_missing_inputs(tmp_path, capsys):
    code = preflight.main([
        "--archive", str(tmp_path / "archive"),
        "--zarr", str(tmp_path / "zarr"),
        "--roi", str(tmp_path / "farms.geojson"),
        "--weather-dir", str(tmp_path / "weather"),
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert "preflight_blocked" in captured.err
    assert "INPUT_MISSING" in captured.err


def test_main_rejects_nonpositive_expected_field_count(tmp_path, capsys):
    code = preflight.main([
        "--archive", str(tmp_path / "archive"),
        "--zarr", str(tmp_path / "zarr"),
        "--roi", str(tmp_path / "farms.geojson"),
        "--weather-dir", str(tmp_path / "weather"),
        "--expected-fields", "0",
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert "EXPECTED_FIELDS_INVALID" in captured.err



def test_report_destination_must_be_outside_input_roots(tmp_path):
    source = tmp_path / "archive"
    source.mkdir()
    with pytest.raises(ValueError, match="REPORT_PATH_OVERLAPS_INPUT"):
        preflight._validate_report_destination(source / "report.json", (source,))


def test_blocked_preflight_writes_machine_readable_report(tmp_path, capsys):
    report = tmp_path / "reports" / "preflight.json"
    code = preflight.main([
        "--archive", str(tmp_path / "archive"),
        "--zarr", str(tmp_path / "zarr"),
        "--roi", str(tmp_path / "farms.geojson"),
        "--weather-dir", str(tmp_path / "weather"),
        "--report", str(report),
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert "preflight_blocked" in captured.err
    payload = __import__("json").loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "preflight_blocked"
    assert payload["error"]["message"].startswith("INPUT_MISSING")



def _valid_stage0_report():
    products = {
        product: {
            "n_scene_dirs": 1,
            "grid_contract": {
                "n_scene_band_grid_mismatches": 0,
                "n_scene_band_crs_mismatches": 0,
            },
            **({
                "radiometry_metadata": {"n_scenes_with_complete_measure_and_scale": 1},
                "orbit_pass": {"ascending_rel1": 1},
            } if product == "S1" else {}),
        }
        for product in ("L30", "S30", "S1")
    }
    zarr_check = {
        group: {
            "n_missing_or_ambiguous_source": 0,
            "n_compared": 1,
            "n_time_slices": 1,
            "checks": [{
                "date": "2020-01-05",
                "bands": [{"band": "red", "status": "compared", "n_total_px": 1}],
            }],
        }
        for group in ("L30", "S30")
    }
    return {"read_only": True, "products": products, "zarr_verbatim_check": zarr_check}


def _mock_preflight_inputs(tmp_path, monkeypatch, weather_field=184):
    import numpy as np
    from local_tools import common, stage1_tensor
    from synthetic_piml_lab import stage0_pixel_audit

    archive = tmp_path / "archive"
    for product in preflight.PRODUCTS:
        (archive / product / "2020-01-05__tile__scene").mkdir(parents=True)
    zarr_path = tmp_path / "hls.zarr"
    zarr_path.mkdir()
    roi_path = tmp_path / "farms.geojson"
    roi_path.write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")
    weather_dir = tmp_path / "weather"
    weather_dir.mkdir()
    for name in preflight.WEATHER_PASSES:
        (weather_dir / f"{name}_batch_manifest.json").write_text("{}", encoding="utf-8")

    class Array:
        def __init__(self, shape=None, values=None):
            self.shape = shape
            self.values = values
        def __len__(self):
            return len(self.values)
        def __getitem__(self, index):
            return self.values[index]

    zarr = {
        sensor: {
            "data": Array(shape=(1, 7, 100, 164)),
            "fmask": Array(shape=(1, 100, 164)),
            "time": Array(values=np.array(["2020-01-05"], dtype="datetime64[D]")),
        }
        for sensor in ("L30", "S30")
    }
    monkeypatch.setattr(common, "open_zarr", lambda path: zarr)
    monkeypatch.setattr(common, "validate_zarr_grid", lambda group: (100, 164))
    monkeypatch.setattr(preflight, "_validate_roi", lambda path, expected: {
        "feature_count": 1, "crs": "EPSG:4326", "field_ids": [184], "geometry_types": ["Polygon"],
    })
    monkeypatch.setattr(stage1_tensor, "verify_fetch_manifests", lambda *a, **k: {weather_field: {}})
    monkeypatch.setattr(stage0_pixel_audit, "audit", lambda *a, **k: _valid_stage0_report())
    return archive, zarr_path, roi_path, weather_dir


def test_run_preflight_passes_all_mocked_contracts(tmp_path, monkeypatch):
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    result = preflight.run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields=1)
    assert result["status"] == "preflight_passed"
    assert result["read_only"] is True
    assert result["stage1_fields_verified"] == 1
    assert result["zarr"]["grid_shape"] == [100, 164]
    assert result["archive"]["S1"]["scene_count"] == 1


def test_run_preflight_blocks_weather_roi_field_mismatch(tmp_path, monkeypatch):
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(
        tmp_path, monkeypatch, weather_field=999,
    )
    with pytest.raises(ValueError, match="WEATHER_ROI_FIELD_MISMATCH"):
        preflight.run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields=1)
