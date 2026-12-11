from pathlib import Path
import sys

import numpy as np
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
            "data": Array(shape=(1, 7 if sensor == "L30" else 10, 100, 164)),
            "fmask": Array(shape=(1, 100, 164)),
            "time": Array(values=np.array(["2020-01-05"], dtype="datetime64[D]")),
        }
        for sensor in ("L30", "S30")
    }
    monkeypatch.setattr(common, "open_zarr", lambda path: zarr)
    monkeypatch.setattr(common, "validate_zarr_grid", lambda group: (100, 164))
    monkeypatch.setattr(preflight, "_validate_roi", lambda path, expected: {
        "feature_count": 1, "crs": "EPSG:4326", "field_ids": [184], "geometry_types": ["Polygon"], "field_area_m2": [250000.0],
    })
    monkeypatch.setattr(stage1_tensor, "verify_fetch_manifests", lambda *a, **k: {weather_field: {}})
    monkeypatch.setattr(stage0_pixel_audit, "audit", lambda *a, **k: _valid_stage0_report())
    return archive, zarr_path, roi_path, weather_dir


def test_run_preflight_passes_all_mocked_contracts(tmp_path, monkeypatch):
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    result = preflight.run_preflight(
        archive, zarr_path, roi_path, weather_dir, expected_fields=1, output_root=tmp_path / "outputs"
    )
    assert result["status"] == "preflight_passed"
    assert result["read_only"] is True
    assert result["stage1_fields_verified"] == 1
    assert result["zarr"]["grid_shape"] == [100, 164]
    assert result["archive"]["S1"]["scene_count"] == 1
    assert result["resources"]["estimated_peak_ram_bytes"] > 0
    assert result["resources"]["estimated_output_bytes"] > 0
    assert result["resources"]["free_disk_bytes"] > 0


def test_run_preflight_blocks_weather_roi_field_mismatch(tmp_path, monkeypatch):
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(
        tmp_path, monkeypatch, weather_field=999,
    )
    with pytest.raises(ValueError, match="WEATHER_ROI_FIELD_MISMATCH"):
        preflight.run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields=1)



class _Mask:
    def __init__(self, values):
        self.values = list(values)
    def any(self):
        return any(self.values)
    def __invert__(self):
        return _Mask([not value for value in self.values])


class _Series:
    def __init__(self, values):
        self.values = list(values)
    def isna(self):
        return _Mask([value is None for value in self.values])
    def duplicated(self):
        seen = set()
        duplicates = []
        for value in self.values:
            duplicates.append(value in seen)
            seen.add(value)
        return _Mask(duplicates)
    def tolist(self):
        return list(self.values)


class _Geometry:
    def __init__(self, *, valid=True):
        self._valid = valid
        self.geom_type = type("GeomTypes", (), {"unique": lambda self: ["Polygon"]})()
    def isna(self):
        return _Mask([False])
    @property
    def is_empty(self):
        return _Mask([False])
    @property
    def is_valid(self):
        return _Mask([self._valid])
    @property
    def area(self):
        return _Series([250000.0])


class _GeoFrame:
    empty = False
    crs = "EPSG:4326"
    columns = ["OGC_FID", "geometry"]
    def __init__(self, *, valid=True, ids=(184,), crs="EPSG:4326"):
        self.geometry = _Geometry(valid=valid)
        self["OGC_FID"] = _Series(ids)
        self.crs = crs
    def __len__(self):
        return len(self.OGC_FID.values)
    def to_crs(self, crs):
        self.crs = crs
        return self
    def __setitem__(self, key, value):
        setattr(self, key, value)
    def __getitem__(self, key):
        return getattr(self, key)


def test_validate_roi_accepts_valid_geojson_contract(tmp_path, monkeypatch):
    import types
    roi_path = tmp_path / "farms.geojson"
    roi_path.write_text("{}", encoding="utf-8")
    frame = _GeoFrame()
    monkeypatch.setitem(sys.modules, "geopandas", types.SimpleNamespace(read_file=lambda path: frame))
    result = preflight._validate_roi(roi_path, expected_fields=1)
    assert result["feature_count"] == 1
    assert result["field_ids"] == [184]
    assert result["crs"] == "EPSG:4326"


def test_validate_roi_rejects_invalid_geometry(tmp_path, monkeypatch):
    import types
    roi_path = tmp_path / "farms.geojson"
    roi_path.write_text("{}", encoding="utf-8")
    frame = _GeoFrame(valid=False)
    monkeypatch.setitem(sys.modules, "geopandas", types.SimpleNamespace(read_file=lambda path: frame))
    with pytest.raises(ValueError, match="ROI_GEOMETRY_INVALID"):
        preflight._validate_roi(roi_path, expected_fields=1)


def test_run_preflight_blocks_missing_weather_manifest(tmp_path, monkeypatch):
    from local_tools import stage1_tensor
    real_verify = stage1_tensor.verify_fetch_manifests
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    (weather_dir / "archive_era5_batch_manifest.json").unlink()
    monkeypatch.setattr(stage1_tensor, "verify_fetch_manifests", real_verify)
    with pytest.raises(ValueError, match="STAGE1_MANIFEST_INVALID"):
        preflight.run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields=1)


def test_run_preflight_blocks_missing_zarr_array(tmp_path, monkeypatch):
    from local_tools import common
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    zarr = common.open_zarr(zarr_path)
    del zarr["L30"]["fmask"]
    with pytest.raises(ValueError, match="ZARR_ARRAY_MISSING"):
        preflight.run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields=1)


def test_run_preflight_blocks_zarr_grid_mismatch(tmp_path, monkeypatch):
    from local_tools import common
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(common, "validate_zarr_grid",
                        lambda group: (_ for _ in ()).throw(ValueError("ZARR_GRID_MISMATCH: shape mismatch")))
    with pytest.raises(ValueError, match="ZARR_GRID_MISMATCH"):
        preflight.run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields=1)


def test_run_preflight_blocks_stage0_integrity_failure(tmp_path, monkeypatch):
    from synthetic_piml_lab import stage0_pixel_audit
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(stage0_pixel_audit, "audit", lambda *a, **k: {"read_only": False})
    with pytest.raises(RuntimeError, match="not explicitly marked read-only"):
        preflight.run_preflight(archive, zarr_path, roi_path, weather_dir, expected_fields=1)

def test_run_preflight_rejects_duplicate_zarr_dates(tmp_path, monkeypatch):
    from local_tools import common
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    zarr = common.open_zarr(zarr_path)
    zarr["L30"]["time"].values = np.array(["2020-01-05", "2020-01-05"], dtype="datetime64[D]")
    zarr["L30"]["data"].shape = (2, 7, 100, 164)
    zarr["L30"]["fmask"].shape = (2, 100, 164)
    with pytest.raises(ValueError, match="ZARR_TIME_ORDER_INVALID"):
        preflight.run_preflight(
            archive, zarr_path, roi_path, weather_dir, expected_fields=1, output_root=tmp_path / "out"
        )


def test_run_preflight_rejects_zarr_data_fmask_grid_mismatch(tmp_path, monkeypatch):
    from local_tools import common
    archive, zarr_path, roi_path, weather_dir = _mock_preflight_inputs(tmp_path, monkeypatch)
    zarr = common.open_zarr(zarr_path)
    zarr["S30"]["fmask"].shape = (1, 99, 164)
    with pytest.raises(ValueError, match="ZARR_FMASK_GRID_MISMATCH"):
        preflight.run_preflight(
            archive, zarr_path, roi_path, weather_dir, expected_fields=1, output_root=tmp_path / "out"
        )

