"""Tests for the committed Stage-0 fixture.

The fixture is a few real pixels used to regression-test the *array contract* of the
local MPC archive. These tests guard three separate promises:

1. the fixture stays inside its size budget and declares that it is not data;
2. the numbers in it match the archive window bit-for-bit (skipped when the archive
   is not mounted, so CI without the data still runs the contract checks);
3. the unit chains the audit report depends on still hold in the stored arrays.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

from synthetic_piml_lab.make_stage0_fixture import ARCHIVE_DEFAULT  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "stage0_sample"
BUDGET_BYTES = 500 * 1024


def _prov() -> dict:
    return json.loads((FIXTURE / "provenance.json").read_text(encoding="utf-8"))


def _scene(name: str) -> dict:
    return next(s for s in _prov()["scenes"] if s["dir"] == name)


def _band(name: str, band: str) -> np.ndarray:
    with rasterio.open(FIXTURE / name / f"{band}.tif") as ds:
        return ds.read(1)


def test_fixture_within_size_budget():
    total = sum(p.stat().st_size for p in FIXTURE.rglob("*") if p.is_file())
    assert total <= BUDGET_BYTES, f"{total} bytes exceeds the {BUDGET_BYTES} byte budget"


def test_fixture_declares_that_it_is_not_data():
    prov = _prov()
    assert prov["fixture"] is True
    assert prov["not_a_data_source"] is True
    assert len(prov["scenes"]) == 4
    assert {s["product"] for s in prov["scenes"]} == {"L30", "S30", "S1"}
    assert "not a dataset" in (FIXTURE / "README.md").read_text(encoding="utf-8").lower()


def test_reject_fixture_path_fails_closed(tmp_path):
    from synthetic_piml_lab.make_stage0_fixture import reject_fixture_path

    with pytest.raises(ValueError, match="not data"):
        reject_fixture_path(FIXTURE / "L30_20250627_native30m" / "red.tif")
    # the real data paths must keep working
    reject_fixture_path("/home/mahdi/RS/Thesis/Data/Processed/satellite/hls_farms_subset_2020_2025.zarr")
    reject_fixture_path(ARCHIVE_DEFAULT)
    alias = tmp_path / "fixture-alias"
    alias.symlink_to(FIXTURE, target_is_directory=True)
    with pytest.raises(ValueError, match="not data"):
        reject_fixture_path(alias / "L30_20250627_native30m" / "red.tif")


def test_shared_zarr_loader_rejects_fixture_before_opening():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[0] / "local_tools"))
    from common import open_zarr
    with pytest.raises(ValueError, match="not data"):
        open_zarr(FIXTURE)


def test_builder_rejects_arbitrary_and_implicit_overwrite(tmp_path):
    from synthetic_piml_lab.make_stage0_fixture import build
    with pytest.raises(ValueError, match="exactly"):
        build(tmp_path, tmp_path / "unrelated")
    with pytest.raises(FileExistsError, match="--replace"):
        build(tmp_path, FIXTURE)


BANDS_BY_PRODUCT = {"L30": ("red", "nir08", "swir22", "lwir11"),
                    "S30": ("red", "nir08", "swir22")}


def test_hls_bands_keep_dtype_nodata_and_shape():
    scenes = [s for s in _prov()["scenes"] if s["product"] != "S1"]
    assert len(scenes) == 3
    for scene in scenes:
        name = scene["dir"]
        for band in BANDS_BY_PRODUCT[scene["product"]]:
            with rasterio.open(FIXTURE / name / f"{band}.tif") as ds:
                assert ds.dtypes[0] == "float32"
                assert ds.shape == (16, 16)
                assert np.isnan(ds.nodata)
                assert ds.crs.to_epsg() == 32639
        with rasterio.open(FIXTURE / name / "fmask.tif") as ds:
            assert ds.dtypes[0] == "uint8"
            assert ds.nodata == 255.0
            assert ds.transform.a == pytest.approx(scene["files"]["red"]["pixel_m"])


def test_both_hls_grids_are_present_and_differ():
    native = _scene("L30_20250627_native30m")["files"]["red"]["pixel_m"]
    off = _scene("L30_20200105_grid29p9055m")["files"]["red"]["pixel_m"]
    assert native == pytest.approx(30.0, abs=1e-9)
    assert off == pytest.approx(29.9055, abs=1e-6)
    # the offset scene keeps the scene origin, so its window is displaced on the ground
    with rasterio.open(FIXTURE / "L30_20250627_native30m" / "red.tif") as a, \
            rasterio.open(FIXTURE / "L30_20200105_grid29p9055m" / "red.tif") as b:
        d_north = b.transform.f - a.transform.f
        d_east = b.transform.c - a.transform.c
    assert abs(d_north) > 1.0 and abs(d_east) > 1.0
    # and the README must state that displacement, with the right directions
    readme = (FIXTURE / "README.md").read_text(encoding="utf-8")
    assert f"{abs(d_north):.2f} m {'north' if d_north > 0 else 'south'}" in readme
    assert f"{abs(d_east):.2f} m {'east' if d_east > 0 else 'west'}" in readme


def test_thermal_unit_chain_recovers_integer_dn():
    stored = _band("L30_20250627_native30m", "lwir11").astype("float64")
    dn = stored / 1e-4
    assert np.abs(dn - np.round(dn)).max() < 1e-2, "stored value is not DN x 1e-4"
    celsius = dn * 0.01
    assert 10.0 < float(celsius.min()) < 60.0
    assert 10.0 < float(celsius.max()) < 80.0
    kelvin = celsius + 273.15
    assert 280.0 < float(kelvin.mean()) < 360.0


def test_all_fixture_file_hashes_match_provenance():
    for scene in _prov()["scenes"]:
        for key, metadata in scene["files"].items():
            filename = key if key.endswith((".csv", ".json")) else key + ".tif"
            path = FIXTURE / scene["dir"] / filename
            assert path.is_file(), f"missing fixture file: {path}"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]


def test_every_raster_matches_recorded_contract():
    for scene in _prov()["scenes"]:
        for band, metadata in scene["files"].items():
            filename = band + ".tif"
            if not (FIXTURE / scene["dir"] / filename).is_file():
                continue
            with rasterio.open(FIXTURE / scene["dir"] / filename) as ds:
                assert ds.count == 1
                assert ds.dtypes[0] == metadata["dtype"]
                if isinstance(metadata["nodata"], float) and np.isnan(metadata["nodata"]):
                    assert np.isnan(ds.nodata)
                else:
                    assert ds.nodata == metadata["nodata"]
                assert ds.crs.to_epsg() == 32639
                assert ds.transform.a == pytest.approx(metadata["pixel_m"], abs=1e-8)
                assert (ds.height, ds.width) == (
                    scene["window"]["rows"], scene["window"]["cols"]
                )
                assert ds.transform.e < 0


def test_csv_round_trips_all_continuous_bands_for_all_products():
    for scene in _prov()["scenes"]:
        folder = FIXTURE / scene["dir"]
        csv_path = folder / "values.csv"
        assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == scene["files"]["values.csv"]["sha256"]
        bands = {
            name for name in scene["files"]
            if name not in {"fmask", "values.csv", "MTL.json"}
        }
        parsed = {band: {} for band in bands}
        with csv_path.open(encoding="utf-8", newline="") as fh:
            for rec in csv.DictReader(fh):
                assert rec["band"] in parsed
                parsed[rec["band"]][(int(rec["row"]), int(rec["col"]))] = float(rec["value"])
        assert set(parsed) == bands
        win = scene["window"]
        for band, cells in parsed.items():
            array = _band(scene["dir"], band)
            assert len(cells) == array.size
            for (row, col), value in cells.items():
                expected = float(array[row-win["row0"], col-win["col0"]])
                assert value == pytest.approx(expected, rel=1e-7, abs=5e-5)


def test_s1_is_linear_power_not_decibels():
    vv = _band("S1_20200103_rtc10m", "vv")
    assert vv.dtype == np.float32
    assert float(vv.min()) > 0.0
    assert float(vv.max()) < 1000.0, "a value this large would be decibels, not linear power"
    db = 10 * np.log10(vv.astype("float64"))
    assert -30.0 < float(np.median(db)) < 5.0


@pytest.mark.skipif(not ARCHIVE_DEFAULT.is_dir(), reason="local MPC archive not mounted")
def test_fixture_is_bit_identical_to_the_archive_window():
    from rasterio.windows import Window

    for scene in _prov()["scenes"]:
        win = scene["window"]
        for source_name, expected_hash in scene["source_file_sha256"].items():
            source_path = ARCHIVE_DEFAULT / scene["source_scene"] / source_name
            assert source_path.is_file(), f"missing source raster: {source_path}"
            assert hashlib.sha256(source_path.read_bytes()).hexdigest() == expected_hash
        for band, meta in scene["files"].items():
            if "pixel_m" not in meta:  # values.csv / MTL.json are not rasters
                continue
            src = ARCHIVE_DEFAULT / scene["source_scene"] / f"{band}.tif"
            assert src.is_file(), f"missing source band: {src}"
            with rasterio.open(src) as ds:
                expected = ds.read(1, window=Window(win["col0"], win["row0"],
                                                    win["cols"], win["rows"]))
            got = _band(scene["dir"], band)
            assert np.array_equal(expected, got), f"{scene['dir']}/{band} differs from the archive"
