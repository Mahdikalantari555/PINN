import numpy as np
import pytest
from cpgnet.hls import extract_hls_pixel_chunk,L30_BANDS,S30_BANDS

class Group(dict): pass

def make_group(sensor,dates,shape=(2,3)):
    bands=L30_BANDS if sensor=="L30" else S30_BANDS
    data=np.ones((len(dates),len(bands),*shape),dtype=np.float32)*.2
    for i,name in enumerate(bands): data[:,i,:,:]+=(i*.01)
    qa=np.zeros((len(dates),*shape),dtype=np.float32)
    return Group(data=data,fmask=qa,time=np.asarray(dates,dtype="datetime64[D]"))

def test_hls_extract_collapses_same_day_and_preserves_feature_masks():
    l30=make_group("L30",["2020-01-01","2020-01-17"])
    s30=make_group("S30",["2020-01-01"])
    l30["fmask"][0,0,0]=2
    out=extract_hls_pixel_chunk(Group(L30=l30,S30=s30),roi_mask=np.array([[1,1,0],[1,1,1]],bool),
                                pixel_indices=np.array([0,1,3]))
    assert out["dates"].astype(str).tolist()==["2020-01-01","2020-01-17"]
    assert out["features"].shape==(2,3,11)
    assert out["feature_mask"][0,0,0] and out["feature_mask"][0,0,-1]
    assert not out["feature_mask"][1,0,-1]
    assert out["feature_mask"][1,1,0]

def test_hls_extractor_requires_float_scaled_reflectance():
    l30=make_group("L30",["2020-01-01"]); l30["data"]=l30["data"].astype(np.int16)
    root=Group(L30=l30,S30=make_group("S30",["2020-01-01"]))
    with pytest.raises(ValueError,match="floating sr_scaled"):
        extract_hls_pixel_chunk(root,roi_mask=np.ones((2,3),bool))

def test_hls_extractor_rejects_bad_roi_and_duplicate_dates():
    root=Group(L30=make_group("L30",["2020-01-01","2020-01-01"]),
               S30=make_group("S30",["2020-01-01"]))
    with pytest.raises(ValueError,match="strictly increasing"):
        extract_hls_pixel_chunk(root,roi_mask=np.ones((2,3),bool))
