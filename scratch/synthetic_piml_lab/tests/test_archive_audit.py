import json

import pytest

from synthetic_piml_lab.archive_audit import audit_archive


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_inventory_recognizes_hls_and_zarr_without_reading_pixels(tmp_path):
    _write(tmp_path / "scene" / "item.json", {
        "type": "Feature", "stac_version": "1.0.0", "id": "item-1",
        "collection": "hls2-l30",
        "properties": {"datetime": "2022-01-01T10:00:00Z", "platform": "landsat-9"},
        "assets": {"B05": {"href": "https://example.test/B05.tif?sig=SECRET", "roles": ["data"]}},
    })
    _write(tmp_path / "cube" / "ndvi" / ".zarray", {
        "zarr_format": 2, "shape": [2, 4, 4], "chunks": [1, 4, 4],
        "dtype": "<f4", "compressor": None, "filters": None,
        "fill_value": "NaN", "order": "C",
    })
    report = audit_archive(tmp_path)
    assert report["status"] == "metadata_inventory_only"
    assert report["collections"] == ["hls2-l30"]
    assert report["zarr_arrays"][0]["shape"] == [2, 4, 4]
    assert "SECRET" not in json.dumps(report)
    assert report["pixel_values_read"] is False


def test_unknown_collection_fails_closed(tmp_path):
    _write(tmp_path / "item.json", {
        "type": "Feature", "stac_version": "1.0.0", "id": "x",
        "collection": "some-custom-product",
        "properties": {"datetime": "2022-01-01T00:00:00Z"},
        "assets": {"data": {"href": "file.tif"}},
    })
    report = audit_archive(tmp_path)
    assert report["status"] == "incomplete_blocked"
    assert "one_or_more_unknown_stac_collections" in report["blockers"]


def test_missing_stac_and_zarr_is_blocked(tmp_path):
    report = audit_archive(tmp_path)
    assert report["status"] == "incomplete_blocked"
    assert "no_stac_item_json_found_product_identity_unverified" in report["blockers"]
    assert "no_zarr_array_metadata_found" in report["blockers"]


def test_non_directory_is_rejected(tmp_path):
    file_path = tmp_path / "not-a-dir"
    file_path.write_text("x")
    with pytest.raises(ValueError):
        audit_archive(file_path)
