import numpy as np
import pytest

from local_tools import pixel_series


def _fake_zarr():
    dates=np.array(["2020-01-01","2020-01-11"],dtype="datetime64[D]")
    l30=np.zeros((2,7,5,5),dtype=np.float32)
    s30=np.zeros((2,10,5,5),dtype=np.float32)
    for arr in (l30,s30):
        arr[:,2,:,:]=0.1
        arr[:,3,:,:]=0.5
    lf=np.zeros((2,5,5),dtype=np.uint8)
    sf=np.zeros((2,5,5),dtype=np.uint8)
    sf[1,0,0]=2  # cloud bit
    return {
        "L30":{"data":l30,"fmask":lf,"time":dates},
        "S30":{"data":s30,"fmask":sf,"time":dates},
    }


def test_pixel_cube_extracts_valid_pixels_and_merges_same_day_sensors(monkeypatch):
    z=_fake_zarr()
    monkeypatch.setattr(pixel_series,"field_mask",lambda *a,**k: np.ones((5,5),dtype=bool))
    cube=pixel_series.extract_field_pixel_cube(z,None,erode_m=0,min_valid_observations=2,
                                                grid_shape=(5,5))
    assert cube["ndvi"].shape==(2,25)
    assert cube["evi2"].shape==(2,25)
    assert cube["metadata"]["n_pixels_retained"]==25
    assert cube["metadata"]["cadence"]["median_revisit_days"]==10.0
    assert cube["metadata"]["valid_observations_per_pixel"]["median"]==2.0
    assert np.isfinite(cube["evi2"]).all()
    # L30 and S30 identical valid values; cloud in S30 is masked, not counted.
    assert cube["valid_count"][1,0]==1
    assert cube["pixel_id"][0]==0


def test_pixel_cube_fails_on_invalid_reflectance_scale(monkeypatch):
    z=_fake_zarr()
    monkeypatch.setattr(pixel_series,"field_mask",lambda *a,**k: np.ones((5,5),dtype=bool))
    with pytest.raises(ValueError,match="scale"):
        pixel_series.extract_field_pixel_cube(z,None,grid_shape=(5,5),reflectance_scale=0)
