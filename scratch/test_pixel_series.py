import numpy as np
import pytest

from local_tools import pixel_series


def _fake_zarr():
    dates=np.array(["2020-01-01","2020-01-11"],dtype="datetime64[D]")
    l30=np.zeros((2,7,5,5),dtype=np.float32)
    s30=np.zeros((2,10,5,5),dtype=np.float32)
    red=np.linspace(.05,.20,25,dtype=np.float32).reshape(5,5)
    nir=np.linspace(.30,.70,25,dtype=np.float32).reshape(5,5)
    for ti in range(2):
        l30[ti,2,:,:]=red*(1+.01*ti)
        l30[ti,3,:,:]=nir*(1+.005*ti)
        s30[ti,2,:,:]=1.02*l30[ti,2,:,:]+.001
        s30[ti,3,:,:]=.98*l30[ti,3,:,:]+.01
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
                                                grid_shape=(5,5),calibration_end_date="2020-01-11",
                                                min_calibration_pairs=20,min_calibration_dates=1)
    assert cube["ndvi"].shape==(2,25)
    assert cube["evi2"].shape==(2,25)
    assert cube["metadata"]["n_pixels_retained"]==25
    harmonization=cube["metadata"]["sensor_harmonization"]
    assert harmonization["s30_enabled"] is True
    assert harmonization["fits"]["red"]["status"]=="accepted"
    assert harmonization["fits"]["red"]["n_pairs"]==25
    assert harmonization["fits"]["nir"]["n_pairs"]==25
    assert harmonization["seasonal_residuals_by_year"]["red"]["2020"]["n_pairs"]==25
    assert harmonization["seasonal_residuals_by_year"]["red"]["2020"]["rmse"]<1e-5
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



def test_pixel_cube_excludes_s30_when_training_overlap_is_unavailable(monkeypatch):
    z=_fake_zarr()
    monkeypatch.setattr(pixel_series,"field_mask",lambda *a,**k: np.ones((5,5),dtype=bool))
    cube=pixel_series.extract_field_pixel_cube(z,None,erode_m=0,min_valid_observations=2,
        grid_shape=(5,5),calibration_end_date="2020-01-01",min_calibration_pairs=20)
    audit=cube["metadata"]["sensor_harmonization"]
    assert audit["s30_enabled"] is False
    assert audit["fits"]["red"]["status"]=="insufficient_dates"
    assert audit["fits"]["red"]["n_pairs"]==0
    assert cube["metadata"]["sensor_date_counts"]["L30"]==2
    assert cube["valid_count"].max()==1



def test_l30_fallback_drops_s30_only_dates_from_axis_and_cadence(monkeypatch):
    z=_fake_zarr()
    s30=z["S30"]
    s30["time"]=np.array(["2020-01-01","2020-01-06","2020-01-11"],dtype="datetime64[D]")
    s30["data"]=np.concatenate([s30["data"][:1],s30["data"][:1],s30["data"][1:]],axis=0)
    s30["fmask"]=np.concatenate([s30["fmask"][:1],s30["fmask"][:1],s30["fmask"][1:]],axis=0)
    monkeypatch.setattr(pixel_series,"field_mask",lambda *a,**k: np.ones((5,5),dtype=bool))
    cube=pixel_series.extract_field_pixel_cube(z,None,erode_m=0,min_valid_observations=2,
        grid_shape=(5,5),calibration_end_date="2020-01-01",min_calibration_pairs=20)
    assert cube["metadata"]["sensor_harmonization"]["s30_enabled"] is False
    assert cube["metadata"]["sensor_harmonization"]["fits"]["red"]["status"]=="insufficient_dates"
    assert cube["dates"].tolist()==["2020-01-01","2020-01-11"]
    assert cube["metadata"]["cadence"]["median_revisit_days"]==10.0
    assert cube["metadata"]["cadence"]["n_dates_with_valid_pixels"]==2



def test_robust_sensor_calibration_rejects_high_residual_transfer():
    rng=np.random.default_rng(42)
    source=np.linspace(.05,.8,1000)
    target=source+rng.normal(0,.10,size=len(source))
    assert pixel_series._robust_affine(source,target,min_pairs=500)["status"]=="rejected_rmse"



def test_sensor_calibration_requires_multiple_training_dual_dates(monkeypatch):
    z=_fake_zarr()
    monkeypatch.setattr(pixel_series,"field_mask",lambda *a,**k: np.ones((5,5),dtype=bool))
    cube=pixel_series.extract_field_pixel_cube(z,None,erode_m=0,min_valid_observations=2,
        grid_shape=(5,5),calibration_end_date="2020-01-11",min_calibration_pairs=20)
    fit=cube["metadata"]["sensor_harmonization"]["fits"]["red"]
    assert fit["status"]=="insufficient_dates"
    assert fit["n_dates"]==1
    assert cube["metadata"]["sensor_harmonization"]["s30_enabled"] is False



def test_pixel_series_builder_passes_default_calibration_date_gate(tmp_path,monkeypatch):
    import pandas as pd
    z=_fake_zarr()
    roi_path=tmp_path/"roi.geojson"; roi_path.write_text("{}")
    monkeypatch.setattr(pixel_series,"open_zarr",lambda path:z)
    monkeypatch.setattr(pixel_series,"validate_zarr_grid",lambda zarr:(5,5))
    monkeypatch.setattr(pixel_series,"load_roi",lambda path:pd.DataFrame({
        "OGC_FID":[184],"geometry":[None]}))
    captured={}
    def fake_extract(zarr,geometry,**kwargs):
        captured.update(kwargs)
        return {"dates":np.array(["2020-01-01"]),"pixel_rc":np.array([[1,2]],dtype=np.int16),
            "pixel_id":np.array([7]),"ndvi":np.array([[.4]],dtype=np.float32),
            "evi2":np.array([[.3]],dtype=np.float32),"valid_count":np.array([[1]],dtype=np.uint8),
            "metadata":{"n_pixels_retained":1,"n_dates":1}}
    monkeypatch.setattr(pixel_series,"extract_field_pixel_cube",fake_extract)
    pixel_series.build(tmp_path/"zarr",roi_path,tmp_path/"out",calibration_end_date="2025-01-01")
    assert captured["min_calibration_dates"]==pixel_series.CALIBRATION_MIN_DUAL_DATES
