import numpy as np
import pytest
from cpgnet.s1 import extract_s1_pixel_chunk

def test_s1_linear_gamma0_conversion_and_quality_mask():
    dates=np.array(["2020-01-01","2020-01-13"],dtype="datetime64[D]")
    vv=np.full((2,2,3),.1,dtype=np.float32); vh=np.full((2,2,3),.01,dtype=np.float32)
    qa=np.ones((2,2,3),dtype=bool); qa[0,0,0]=False; vv[1,0,1]=-32768.
    roi=np.array([[1,1,0],[1,1,1]],bool)
    out=extract_s1_pixel_chunk(dates=dates,vv=vv,vh=vh,quality_mask=qa,roi_mask=roi,
        pixel_indices=np.array([0,1,3]),units="gamma0_linear",scale_factor=1.,add_offset=0.)
    assert out["features"].shape==(2,3,6)
    assert not out["feature_mask"][0,0].any()
    assert not out["feature_mask"][1,1].any()
    assert np.isclose(out["features"][0,1,2],-10.,atol=1e-5)
    assert np.isclose(out["features"][0,1,4],10.,atol=1e-5)
    assert np.isclose(out["features"][0,1,5],10.,atol=1e-5)

def test_s1_rejects_db_and_raw_integer_dn():
    d=np.array(["2020-01-01"],dtype="datetime64[D]"); x=np.ones((1,2,2),np.float32); q=np.ones_like(x,bool)
    args=dict(dates=d,vv=x,vh=x,quality_mask=q,roi_mask=np.ones((2,2),bool),scale_factor=1.,add_offset=0.)
    with pytest.raises(ValueError,match="linear Gamma-nought"): extract_s1_pixel_chunk(**args,units="db")
    with pytest.raises(ValueError,match="floating point"):
        extract_s1_pixel_chunk(**{**args,"vv":x.astype(np.int16)},units="gamma0_linear")

def test_s1_requires_unique_dates_and_explicit_metadata():
    d=np.array(["2020-01-01","2020-01-01"],dtype="datetime64[D]"); x=np.ones((2,2,2),np.float32); q=np.ones_like(x,bool)
    with pytest.raises(ValueError,match="strictly increasing"):
        extract_s1_pixel_chunk(dates=d,vv=x,vh=x,quality_mask=q,roi_mask=np.ones((2,2),bool),
          units="gamma0_linear",scale_factor=1.,add_offset=0.)

def test_s1_chunk_can_be_fused_with_hls_sequence_adapter():
    from cpgnet.data import prepare_multisensor_chunk
    d=np.array(["2020-01-01","2020-01-13"],dtype="datetime64[D]")
    vv=np.full((2,2,2),.1,dtype=np.float32); vh=np.full((2,2,2),.01,dtype=np.float32)
    s1=extract_s1_pixel_chunk(dates=d,vv=vv,vh=vh,quality_mask=np.ones_like(vv,bool),
        roi_mask=np.ones((2,2),bool),units="gamma0_linear",scale_factor=1.,add_offset=0.)
    hls=np.ones((2,4,2),dtype=np.float32)*.3
    out=prepare_multisensor_chunk(hls_dates=d,hls_features=hls,s1_dates=s1["dates"],
        s1_features=s1["features"],hls_feature_mask=np.ones_like(hls,bool),
        s1_feature_mask=s1["feature_mask"],forcing_dates=d,apar_interval=np.array([0.,2.]),
        temperature_response=np.array([.8,.9]),hls_feature_names=("ndvi","savi"),
        s1_feature_names=s1["feature_names"])
    assert out["observations"].shape==(4,4,8)
    assert out["event_sensors"].tolist()==["HLS","S1","HLS","S1"]
    assert out["dt_days"][0].tolist()==[0.,0.,12.,0.]
