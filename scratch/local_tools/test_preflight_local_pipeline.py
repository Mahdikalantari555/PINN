from pathlib import Path

import pytest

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
    assert "PREFLIGHT_BLOCKED" in captured.err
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
