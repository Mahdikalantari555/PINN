import numpy as np
import pytest

from wise_emergence import detect_greenups, detect_greenups_matrix, _local_poly_daily


def test_wise_returns_a_supported_greenup_for_synthetic_growth():
    dates=np.datetime64("2025-01-01")+np.arange(0,151,5).astype("timedelta64[D]")
    t=np.arange(0,151,5,dtype=float)
    ndvi=.12+.82/(1+np.exp(-(t-42)/3))+0.003*np.sin(t/4)
    result=detect_greenups(dates,ndvi)
    assert result["status"]=="ok"
    assert len(result["events"])>=1
    greenup=np.datetime64(result["events"][0]["greenup_date"])
    assert np.datetime64("2025-01-01")<=greenup<=np.datetime64("2025-03-15")
    assert "not_verified_emergence" in result["events"][0]["anchor_semantics"]


def test_wise_refuses_sparse_or_duplicate_inputs():
    dates=np.datetime64("2025-01-01")+np.array([0,40,90]).astype("timedelta64[D]")
    with pytest.raises(ValueError,match="enough observations"):
        _local_poly_daily(dates,[.1,.2,.3])
    dates=np.array(["2025-01-01","2025-01-01","2025-02-01","2025-03-01"],dtype="datetime64[D]")
    with pytest.raises(ValueError,match="unique"):
        _local_poly_daily(dates,[.1,.2,.3,.4],min_samples=4)


def test_wise_no_false_emergence_on_flat_series():
    dates=np.datetime64("2025-01-01")+np.arange(0,151,5).astype("timedelta64[D]")
    result=detect_greenups(dates,np.full(len(dates),.25))
    assert result["status"]=="no_supported_greenup"
    assert result["events"]==[]



def test_vectorized_wise_matches_scalar_for_identical_pixel_series():
    dates=np.datetime64("2025-01-01")+np.arange(0,151,5).astype("timedelta64[D]")
    t=np.arange(0,151,5,dtype=float)
    ndvi=.12+.82/(1+np.exp(-(t-42)/3))+0.003*np.sin(t/4)
    scalar=detect_greenups(dates,ndvi)
    batch=detect_greenups_matrix(dates,np.column_stack([ndvi,ndvi]))
    assert len(batch["events_by_pixel"])==2
    assert batch["events_by_pixel"][0]==batch["events_by_pixel"][1]
    assert batch["events_by_pixel"][0]
    assert batch["events_by_pixel"][0][0]["greenup_date"]==scalar["events"][0]["greenup_date"]



def test_wise_smoother_treats_cloud_masked_nan_as_missing():
    dates=np.datetime64("2025-01-01")+np.arange(0,151,5).astype("timedelta64[D]")
    t=np.arange(0,151,5,dtype=float)
    ndvi=.08+.82/(1+np.exp(-(t-42)/3))
    ndvi[::7]=np.nan
    result=detect_greenups(dates,ndvi)
    assert result["status"]=="ok"
