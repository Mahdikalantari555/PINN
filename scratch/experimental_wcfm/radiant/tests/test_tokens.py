"""TokenBatch builder tests: fail-closed behaviour on real-shaped inputs.

Synthetic rasters are written to a temp directory so the builder is exercised
through the same file formats the archive uses (GeoTIFF + MTL.json + angle NPZ).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

from radiant.data import validate_token_batch
from radiant.tokens import (
    HLS_BANDS, TokenBuildError, build_token_batch, discover_scenes,
    fmask_is_clear, load_scene,
)

H, W = 4, 5
CLEAR = 0
CLOUD = 1 << 1
WEATHER = np.tile(np.array([20.0, 15.0, 33.0, 24.0, 0.0, 6.0, 3.0], dtype="float32"), (10, 1))
UNITS = {"Rs": "MJ m-2 d-1", "Tmin": "degC", "Tmax": "degC", "Tmean": "degC",
         "P": "mm d-1", "ET0": "mm d-1", "u2": "m s-1"}


def _write_scene(root: Path, name: str, *, item_id: str, date: str,
                 product: str = "L30", reflectance: float = 0.2,
                 fmask: int = CLEAR) -> Path:
    scene = root / product / name
    scene.mkdir(parents=True)
    transform = rasterio.transform.from_origin(600000, 3450000, 30, 30)
    for band in HLS_BANDS:
        with rasterio.open(scene / f"{band}.tif", "w", driver="GTiff", height=H, width=W,
                           count=1, dtype="float32", nodata=np.nan,
                           crs="EPSG:32639", transform=transform) as dst:
            dst.write(np.full((H, W), reflectance, dtype="float32"), 1)
    with rasterio.open(scene / "fmask.tif", "w", driver="GTiff", height=H, width=W,
                       count=1, dtype="uint8", nodata=255,
                       crs="EPSG:32639", transform=transform) as dst:
        dst.write(np.full((H, W), fmask, dtype="uint8"), 1)
    (scene / "MTL.json").write_text(json.dumps({
        "item_id": item_id, "datetime": date, "product": product,
        "platform": "landsat-8", "sr_scale": 0.0001, "fmask_nodata": 255,
    }), encoding="utf-8")
    return scene


def _write_angles(angles: Path, scene: Path, *, sza=40.0, vza=6.0, vaa=100.0, saa=150.0) -> None:
    angles.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        angles / f"{scene.name}.npz",
        sun_zenith_deg=np.full((H, W), sza),
        view_zenith_deg=np.full((H, W), vza),
        relative_azimuth_deg=np.full((H, W), abs(saa - vaa)),
        view_azimuth_deg=np.full((H, W), vaa),
        sun_azimuth_deg=np.full((H, W), saa),
    )


def test_builds_a_valid_batch_with_nbar_geometry(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)

    batch = build_token_batch([obs], weather=WEATHER, weather_units=UNITS,
                              start_date="2020-01-01", group_ids=["field_184"] * (H * W))
    validate_token_batch(batch)

    assert batch.reflectance.shape == (H * W, 1, len(HLS_BANDS))
    assert batch.token_mask.all()
    # NBAR normalization geometry: nadir view, zero relative azimuth ...
    assert np.all(batch.view_zenith_deg == 0.0)
    assert np.all(batch.relative_azimuth_deg == 0.0)
    assert np.allclose(batch.sun_zenith_deg, 40.0)
    # ... while the observed geometry is preserved for audit.
    assert np.allclose(batch.metadata["observed_view_zenith_deg"], 6.0)
    assert np.allclose(batch.metadata["observed_view_azimuth_deg"], 100.0)
    assert batch.metadata["geometry_convention"] == "nbar_nadir_normalized"
    assert set(batch.group_id) == {"field_184"}


def test_cloud_bit_removes_the_token(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0",
                             date="2020-01-05", fmask=CLOUD)
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    assert not obs.valid.any()
    with pytest.raises(ValueError):
        # every pixel invalid -> validate_token_batch demands >=1 valid acquisition
        build_token_batch([obs], weather=WEATHER, weather_units=UNITS, start_date="2020-01-01")


def test_l30_without_geometry_is_refused(tmp_path):
    """The optical operator needs SZA; a scene without angles must not be tokenised."""
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    with pytest.raises(TokenBuildError, match="geometry absent"):
        load_scene(scene_dir, None)


def test_fmask_clear_treats_fill_and_shadow_as_bad():
    clear = np.array([[0, 1, 2, 4, 8]], dtype="uint8")
    assert fmask_is_clear(clear).tolist() == [[True, False, False, False, False]]
    # nodata sentinel must not read as clear
    assert not fmask_is_clear(np.array([[255]], dtype="uint8")).any()


def test_missing_angle_asset_is_an_error(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    with pytest.raises(TokenBuildError, match="angle asset"):
        load_scene(scene_dir, tmp_path / "angles")


def test_out_of_range_reflectance_is_rejected(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0",
                             date="2020-01-05", reflectance=2.5)
    with pytest.raises(TokenBuildError, match="reflectance outside"):
        load_scene(scene_dir, None)


def test_u2_unit_contract_is_enforced(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    bad_units = dict(UNITS, u2="km h-1")
    with pytest.raises(ValueError, match="u2"):
        build_token_batch([obs], weather=WEATHER, weather_units=bad_units,
                          start_date="2020-01-01")


def test_missing_weather_value_is_rejected(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    weather = WEATHER.copy()
    weather[2, 6] = np.nan          # missing u2 on day 2
    with pytest.raises(ValueError, match="non-finite"):
        build_token_batch([obs], weather=weather, weather_units=UNITS, start_date="2020-01-01")


def test_acquisition_outside_weather_window_is_rejected(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-03-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    with pytest.raises(TokenBuildError, match="weather window"):
        build_token_batch([obs], weather=WEATHER, weather_units=UNITS, start_date="2020-01-01")


def test_discover_scenes_orders_and_filters(tmp_path):
    _write_scene(tmp_path, "2020-02-05__39RTQ__HLS.L30.T39R", item_id="L30b", date="2020-02-05")
    _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R", item_id="L30a", date="2020-01-05")
    _write_scene(tmp_path, "2020-01-06__39RTQ__HLS.S30.T39R", item_id="S30a",
                 date="2020-01-06", product="S30")
    found = [p.name for p in discover_scenes(tmp_path)]
    assert found == ["2020-01-05__39RTQ__HLS.L30.T39R",
                     "2020-01-06__39RTQ__HLS.S30.T39R",
                     "2020-02-05__39RTQ__HLS.L30.T39R"]
    assert [p.name for p in discover_scenes(tmp_path, products=("S30",))] == \
        ["2020-01-06__39RTQ__HLS.S30.T39R"]
