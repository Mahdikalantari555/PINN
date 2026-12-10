"""Tests for the read-only Stage-0 pixel audit (synthetic rasters, no real data)."""
from __future__ import annotations

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from affine import Affine  # noqa: E402

from synthetic_piml_lab import stage0_pixel_audit as audit  # noqa: E402


def _write(path, array, nodata=None, pixel=30.0, crs="EPSG:32639"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
                       count=1, dtype=str(array.dtype), crs=crs,
                       transform=Affine.translation(237618.54, 3436015.73) @ Affine.scale(pixel, -pixel),
                       nodata=nodata) as ds:
        ds.write(array, 1)


def test_decode_fmask_codes_are_categorical_not_ordinal():
    values = np.array([[64, 128, 192, 255]], dtype="uint8")  # AOT medium, low, high, nodata
    dec = audit.decode_fmask(values)
    assert dec["n_valid"] == 3
    assert dec["aot_code_pct"] == {"01_medium": pytest.approx(100 / 3),
                                   "10_low": pytest.approx(100 / 3),
                                   "11_high": pytest.approx(100 / 3)}
    assert dec["flags_pct"]["cloud"] == 0.0


def test_decode_fmask_excludes_nodata_and_reads_flags():
    values = np.array([[2, 32, 255]], dtype="uint8")  # cloud, water, nodata
    dec = audit.decode_fmask(values)
    assert dec["n_valid"] == 2
    assert dec["flags_pct"]["cloud"] == 50.0
    assert dec["flags_pct"]["water"] == 50.0


def test_resampled_flag_preserves_boolean_and_numeric_semantics():
    assert audit._boolean_scene_flag(np.array([True, False])).tolist() == [True, False]
    assert audit._boolean_scene_flag(np.array([1.0, 0.0, np.nan])).tolist() == [True, False, False]


def test_thermal_celsius_inverts_the_archive_scale():
    stored = np.array([0.3519, 0.7006])
    c = audit.thermal_celsius(stored)
    assert c[0] == pytest.approx(35.19, abs=1e-6)
    assert c[1] == pytest.approx(70.06, abs=1e-6)


def test_audit_detects_mixed_pixel_size_and_band_ranges(tmp_path):
    root = tmp_path / "archive"
    for day, pixel in (("2020-01-05", 30.0), ("2020-01-14", 29.9055)):
        d = root / "L30" / f"{day}__39RTQ__HLS.L30.T39R"
        _write(d / "red.tif", np.full((4, 4), 0.1, "float32"), nodata=np.nan, pixel=pixel)
        _write(d / "lwir11.tif", np.full((4, 4), 0.35, "float32"), nodata=np.nan, pixel=pixel)
        _write(d / "fmask.tif", np.full((4, 4), 128, "uint8"), nodata=255, pixel=pixel)
    report = audit.audit(root)
    l30 = report["products"]["L30"]
    assert l30["n_scene_dirs"] == 2
    assert l30["n_distinct_transforms"] == 2
    assert [t["n_scenes"] for t in l30["transforms"]] == [1, 1]
    assert l30["band_ranges"]["red"]["mean"] == pytest.approx(0.1, abs=1e-6)
    assert l30["lwir11"]["celsius_mean"] == pytest.approx(35.0, abs=1e-6)
    assert l30["lwir11"]["kelvin_max"] == pytest.approx(35.0 + 273.15, abs=1e-6)
    assert l30["fmask"]["aot_code_pct"]["10_low"] == 100.0
    assert report["read_only"] is True


def test_audit_rejects_missing_root(tmp_path):
    with pytest.raises(ValueError):
        audit.audit(tmp_path / "nope")



def test_grid_contract_checks_every_band_not_only_first(tmp_path):
    root = tmp_path / "archive"
    scene = root / "L30" / "2020-01-05__tile__HLS.L30"
    _write(scene / "red.tif", np.full((4, 4), 0.1, "float32"), nodata=np.nan, pixel=30.0)
    _write(scene / "nir08.tif", np.full((4, 4), 0.3, "float32"), nodata=np.nan, pixel=29.0)
    report = audit.audit(root)
    contract = report["products"]["L30"]["grid_contract"]
    assert contract["n_scene_band_grid_mismatches"] == 1
    assert contract["n_scene_band_crs_mismatches"] == 0


def test_manifest_resolution_is_relative_to_archive_root(tmp_path):
    import csv

    root = tmp_path / "archive"
    scene = root / "L30" / "2020-01-05__tile__HLS.L30"
    scene.mkdir(parents=True)
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["product", "date", "scene_dir", "skipped", "cloud_limit"])
        writer.writeheader()
        writer.writerow({
            "product": "L30", "date": "2020-01-05",
            "scene_dir": "L30/2020-01-05__tile__HLS.L30",
            "skipped": "False", "cloud_limit": "0.1",
        })
    result = audit.audit_manifest(root)
    assert result["n_unresolved_scene_dir"] == 0


def test_s1_radiometry_is_reported_from_metadata_without_inference(tmp_path):
    root = tmp_path / "archive"
    scene = root / "S1" / "2020-01-03__tile__S1"
    scene.mkdir(parents=True)
    (scene / "MTL.json").write_text(
        '{"radiometry":{"measure":"gamma0","scale":"linear power",'
        '"provider_nodata":-32768.0,"output_nodata":0.0},'
        '"orbit_state":"descending","relative_orbit":108}',
        encoding="utf-8",
    )
    _write(scene / "vv.tif", np.full((4, 4), 0.2, "float32"), nodata=0.0, pixel=10.0)
    _write(scene / "vh.tif", np.full((4, 4), 0.03, "float32"), nodata=0.0, pixel=10.0)
    result = audit.audit(root)["products"]["S1"]["radiometry_metadata"]
    assert result["n_scenes_with_complete_measure_and_scale"] == 1
    assert result["n_scenes_missing_measure_or_scale"] == 0
    assert result["declared_contracts"][0]["measure"] == "gamma0"
    assert "not converted" in result["interpretation"]



def test_manifest_resolves_legacy_absolute_prefix_against_input_root(tmp_path):
    import csv

    root = tmp_path / "relocated_archive"
    scene = root / "L30" / "2021-08-12__tile__HLS.L30"
    scene.mkdir(parents=True)
    legacy = "/home/old-user/RS/Thesis/Data/Processed/satellite/L30/2021-08-12__tile__HLS.L30"
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["product", "date", "scene_dir", "skipped", "cloud_limit"])
        writer.writeheader()
        writer.writerow({
            "product": "L30", "date": "2021-08-12",
            "scene_dir": legacy, "skipped": "False", "cloud_limit": "0.1",
        })
    assert audit.audit_manifest(root)["n_unresolved_scene_dir"] == 0



def test_nonfinite_pixel_values_do_not_contaminate_band_ranges(tmp_path):
    root = tmp_path / "archive"
    scene = root / "L30" / "2020-01-05__tile__HLS.L30"
    values = np.array([[0.1, np.nan], [np.inf, -np.inf]], dtype="float32")
    _write(scene / "red.tif", values, nodata=np.nan)
    report = audit.audit(root)["products"]["L30"]
    assert report["nan_px_total"] == 1
    assert report["inf_px_total"] == 2
    assert report["band_ranges"]["red"]["n_px"] == 1
    assert report["band_ranges"]["red"]["min"] == pytest.approx(0.1)
    assert report["band_ranges"]["red"]["max"] == pytest.approx(0.1)


def test_declared_finite_nodata_is_excluded_from_physical_ranges(tmp_path):
    root = tmp_path / "archive"
    scene = root / "L30" / "2020-01-05__tile__HLS.L30"
    values = np.array([[0.0, 0.2], [-9999.0, 0.4]], dtype="float32")
    _write(scene / "red.tif", values, nodata=-9999.0)
    report = audit.audit(root)["products"]["L30"]
    band = report["band_ranges"]["red"]
    assert band["n_px"] == 3
    assert band["min"] == pytest.approx(0.0)
    assert band["max"] == pytest.approx(0.4)
    assert report["zero_px_total"] == 1


def test_empty_manifest_is_reported_without_crashing(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "manifest.csv").write_text(
        "product,date,scene_dir,skipped,cloud_limit\n", encoding="utf-8"
    )
    result = audit.audit_manifest(root)
    assert result["present"] is True
    assert result["n_rows"] == 0
    assert result["date_range"] is None
    assert result["n_unresolved_scene_dir"] == 0
