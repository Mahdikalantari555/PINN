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
GROUP_IDS = ["field_184"] * (H * W)
WEATHER_PROVENANCE = {"source": "synthetic-test", "manifest_sha256": "0" * 64,
                      "fetched_utc": "2026-12-12T00:00:00Z",
                      "coverage_start": "2020-01-01", "coverage_end": "2020-01-10"}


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
    if product == "S30":
        # B08 broad NIR is present, but canonical HLS NIR is B8A (nir08a).
        with rasterio.open(scene / "nir08a.tif", "w", driver="GTiff", height=H, width=W,
                           count=1, dtype="float32", nodata=np.nan,
                           crs="EPSG:32639", transform=transform) as dst:
            dst.write(np.full((H, W), reflectance + 0.1, dtype="float32"), 1)
    with rasterio.open(scene / "fmask.tif", "w", driver="GTiff", height=H, width=W,
                       count=1, dtype="uint8", nodata=255,
                       crs="EPSG:32639", transform=transform) as dst:
        dst.write(np.full((H, W), fmask, dtype="uint8"), 1)
    (scene / "MTL.json").write_text(json.dumps({
        "item_id": item_id, "datetime": date, "product": product,
        "platform": ("landsat-8" if product == "L30" else "sentinel-2a"), "sr_scale": 0.0001, "fmask_nodata": 255,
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
                              start_date="2020-01-01", group_ids=GROUP_IDS, weather_provenance=WEATHER_PROVENANCE)
    validate_token_batch(batch)

    assert batch.reflectance.shape == (H * W, 1, len(HLS_BANDS))
    assert np.all(batch.platform_id == 0)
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
        build_token_batch([obs], weather=WEATHER, weather_units=UNITS, start_date="2020-01-01", group_ids=GROUP_IDS, weather_provenance=WEATHER_PROVENANCE)


def test_l30_without_geometry_is_refused(tmp_path):
    """The optical operator needs SZA; a scene without angles must not be tokenised."""
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    with pytest.raises(TokenBuildError, match="geometry absent"):
        load_scene(scene_dir, None)


def test_fmask_clear_treats_fill_and_shadow_as_bad():
    clear = np.array([[0, 1, 2, 4, 8, 16]], dtype="uint8")
    # Bit 0 is reserved/cirrus in this HLS contract; bits 1-4 are masked.
    assert fmask_is_clear(clear).tolist() == [[True, True, False, False, False, False]]
    # nodata sentinel must not read as clear
    assert not fmask_is_clear(np.array([[255]], dtype="uint8")).any()


def test_missing_angle_asset_is_an_error(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    with pytest.raises(TokenBuildError, match="angle asset"):
        load_scene(scene_dir, tmp_path / "angles")


def test_out_of_range_reflectance_is_rejected(tmp_path):
    """A wrong scale factor moves the bulk of every band; the scene is refused."""
    for reflectance in (2.5, 0.0):
        scene_dir = _write_scene(tmp_path, f"2020-01-05__39RTQ__HLS.L30.T39R{reflectance}",
                                 item_id="HLS.L30.T39RTQ.2020005T072151.v2.0",
                                 date="2020-01-05", reflectance=reflectance)
        with pytest.raises(TokenBuildError, match="band median reflectance outside"):
            load_scene(scene_dir, None)


def test_sparse_out_of_range_pixel_is_masked_and_the_scene_kept(tmp_path):
    """A clear-flagged SWIR spike (archived scenes reach 1.9) invalidates its own pixel only."""
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    path = scene_dir / "swir22.tif"
    with rasterio.open(path) as src:
        spike = src.read(1)
    spike[1, 2] = 1.9
    with rasterio.open(path, "r+") as dst:
        dst.write(spike, 1)
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    assert obs.valid.sum() == H * W - 1 and not obs.valid[1, 2]
    clean_dir = _write_scene(tmp_path, "2020-01-08__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020008T072151.v2.0", date="2020-01-08")
    _write_angles(angles, clean_dir)
    batch = build_token_batch([obs, load_scene(clean_dir, angles)], weather=WEATHER, weather_units=UNITS,
                              start_date="2020-01-01", group_ids=GROUP_IDS,
                              weather_provenance=WEATHER_PROVENANCE)
    pixel = 1 * W + 2
    assert batch.token_mask[:, 0].sum() == H * W - 1 and batch.token_mask[:, 1].all()
    assert not batch.token_mask[pixel, 0] and np.isnan(batch.reflectance[pixel, 0]).all()


def test_u2_unit_contract_is_enforced(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    bad_units = dict(UNITS, u2="km h-1")
    with pytest.raises(ValueError, match="u2"):
        build_token_batch([obs], weather=WEATHER, weather_units=bad_units,
                          start_date="2020-01-01", group_ids=GROUP_IDS, weather_provenance=WEATHER_PROVENANCE)


def test_missing_weather_value_is_rejected(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    weather = WEATHER.copy()
    weather[2, 6] = np.nan          # missing u2 on day 2
    with pytest.raises(ValueError, match="non-finite"):
        build_token_batch([obs], weather=weather, weather_units=UNITS, start_date="2020-01-01", group_ids=GROUP_IDS, weather_provenance=WEATHER_PROVENANCE)


def test_acquisition_outside_weather_window_is_rejected(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-03-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    with pytest.raises(TokenBuildError, match="weather window"):
        build_token_batch([obs], weather=WEATHER, weather_units=UNITS, start_date="2020-01-01", group_ids=GROUP_IDS, weather_provenance=WEATHER_PROVENANCE)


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


def test_s30_without_sza_is_refused(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.S30.T39R",
                             item_id="HLS.S30.T39RTQ.2020005T072151.v2.0",
                             date="2020-01-05", product="S30")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir, sza=float("nan"))
    with pytest.raises(TokenBuildError, match="no finite SZA"):
        load_scene(scene_dir, angles)


def test_band_grid_mismatch_is_rejected(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    band = scene_dir / "nir08.tif"
    with rasterio.open(band) as src:
        data = src.read(1)
        profile = src.profile.copy()
    profile["transform"] = rasterio.transform.from_origin(600030, 3450000, 30, 30)
    with rasterio.open(band, "w", **profile) as dst:
        dst.write(data, 1)
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    with pytest.raises(TokenBuildError, match="band CRS/transform/dimensions"):
        load_scene(scene_dir, angles)


def test_s30_canonical_nir_uses_b8a_not_b08(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.S30.T39R",
                             item_id="HLS.S30.T39RTQ.2020005T072151.v2.0",
                             date="2020-01-05", product="S30", reflectance=0.2)
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    assert obs.reflectance[0, 0, 3] == pytest.approx(0.3)
    assert obs.source_band_names[3] == "nir08a"
    assert obs.platform_id == 2



def test_group_ids_and_weather_provenance_are_required(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    with pytest.raises(TokenBuildError, match="group_ids"):
        build_token_batch([obs], weather=WEATHER, weather_units=UNITS,
                          start_date="2020-01-01", weather_provenance=WEATHER_PROVENANCE)
    with pytest.raises(TokenBuildError, match="weather_provenance"):
        build_token_batch([obs], weather=WEATHER, weather_units=UNITS,
                          start_date="2020-01-01", group_ids=GROUP_IDS)


def test_same_day_cross_sensor_is_preserved_but_same_platform_duplicate_is_rejected(tmp_path):
    l30 = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                       item_id="L30a", date="2020-01-05", product="L30")
    s30 = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.S30.T39R",
                       item_id="S30a", date="2020-01-05", product="S30")
    angles = tmp_path / "angles"
    _write_angles(angles, l30)
    _write_angles(angles, s30)
    lobs, sobs = load_scene(l30, angles), load_scene(s30, angles)
    batch = build_token_batch([lobs, sobs], weather=WEATHER, weather_units=UNITS,
                              start_date="2020-01-01", group_ids=GROUP_IDS,
                              weather_provenance=WEATHER_PROVENANCE)
    assert np.all(batch.platform_id[:, 0] == 0)
    assert np.all(batch.platform_id[:, 1] == 2)
    duplicate = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R_DUP",
                             item_id="L30b", date="2020-01-05", product="L30")
    _write_angles(angles, duplicate)
    with pytest.raises(TokenBuildError, match="duplicate same-platform"):
        build_token_batch([lobs, load_scene(duplicate, angles)], weather=WEATHER,
                          weather_units=UNITS, start_date="2020-01-01",
                          group_ids=GROUP_IDS, weather_provenance=WEATHER_PROVENANCE)


def test_weather_provenance_must_cover_full_weather_grid(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    bad = dict(WEATHER_PROVENANCE, coverage_end="2020-01-05")
    with pytest.raises(TokenBuildError, match="does not cover"):
        build_token_batch([obs], weather=WEATHER, weather_units=UNITS,
                          start_date="2020-01-01", group_ids=GROUP_IDS,
                          weather_provenance=bad)


def test_product_and_platform_ids_must_agree(tmp_path):
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RTQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    batch = build_token_batch([obs], weather=WEATHER, weather_units=UNITS,
                              start_date="2020-01-01", group_ids=GROUP_IDS,
                              weather_provenance=WEATHER_PROVENANCE)
    batch.platform_id[:] = 2
    with pytest.raises(ValueError, match="L30 token platform_id"):
        validate_token_batch(batch)


def test_explicit_pixels_select_an_irregular_set_in_the_order_given(tmp_path):
    """One farm is not a rectangle: `pixels` takes (row, col) pairs and keeps scene alignment."""
    scene_dir = _write_scene(tmp_path, "2020-01-05__39RTQ__HLS.L30.T39R",
                             item_id="HLS.L30.T39RQ.2020005T072151.v2.0", date="2020-01-05")
    angles = tmp_path / "angles"
    _write_angles(angles, scene_dir)
    obs = load_scene(scene_dir, angles)
    pairs = [(0, 1), (3, 4), (1, 2)]
    batch = build_token_batch([obs], weather=WEATHER, weather_units=UNITS, start_date="2020-01-01",
                              pixels=pairs, group_ids=["field_184"] * len(pairs),
                              weather_provenance=WEATHER_PROVENANCE)
    assert batch.reflectance.shape == (3, 1, len(HLS_BANDS)) and batch.token_mask.all()
    assert list(batch.pixel_id) == ["r0c1", "r3c4", "r1c2"]
    for index, (row, col) in enumerate(pairs):
        assert np.allclose(batch.reflectance[index, 0], obs.reflectance[row, col])

    def build(**overrides):
        return build_token_batch([obs], weather=WEATHER, weather_units=UNITS, start_date="2020-01-01",
                                 group_ids=["field_184"] * len(overrides.get("pixels", pairs)),
                                 weather_provenance=WEATHER_PROVENANCE, **overrides)

    with pytest.raises(TokenBuildError, match="not both"):
        build(pixels=pairs, pixel_rows=[0])
    with pytest.raises(TokenBuildError, match="duplicates"):
        build(pixels=[(0, 1), (0, 1)])
    with pytest.raises(TokenBuildError, match="outside the scene grid"):
        build(pixels=[(H, 0)])
    with pytest.raises(TokenBuildError, match="non-empty"):
        build(pixels=[])
