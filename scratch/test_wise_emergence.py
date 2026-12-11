import numpy as np
import pytest

from wise_emergence import detect_greenups, detect_greenups_matrix, detect_greenups_online_matrix, _local_poly_daily, _local_poly_trailing_daily_matrix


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



def test_online_greenup_detector_emits_past_only_anchor_and_confirmation():
    dates=np.datetime64("2025-01-01")+np.arange(0,181,5).astype("timedelta64[D]")
    t=np.arange(0,181,5,dtype=float)
    ndvi=.10+.75/(1+np.exp(-(t-42)/8))
    result=detect_greenups_online_matrix(dates,np.column_stack([ndvi,ndvi]))
    events=result["events_by_pixel"][0]
    assert events
    event=events[0]
    assert event["greenup_date"]<=event["confirmation_date"]
    assert event["anchor_mode"]=="online_trailing"
    assert "causal_trailing" in event["anchor_semantics"]


def test_online_greenup_has_no_future_leakage_under_prefix_extension():
    dates=np.datetime64("2025-01-01")+np.arange(0,181,5).astype("timedelta64[D]")
    t=np.arange(0,181,5,dtype=float)
    ndvi=.10+.75/(1+np.exp(-(t-42)/8))
    cutoff=np.datetime64("2025-03-20")
    prefix=dates<=cutoff
    full_day,full_vi=_local_poly_trailing_daily_matrix(dates,ndvi[:,None])
    prefix_day,prefix_vi=_local_poly_trailing_daily_matrix(dates[prefix],ndvi[prefix,None])
    assert np.array_equal(full_day[:len(prefix_day)],prefix_day)
    assert np.allclose(full_vi[:len(prefix_day)],prefix_vi,equal_nan=True)
    full_events=detect_greenups_online_matrix(dates,ndvi[:,None])["events_by_pixel"][0]
    prefix_events=detect_greenups_online_matrix(dates[prefix],ndvi[prefix,None])["events_by_pixel"][0]
    full_confirmed=[e for e in full_events if np.datetime64(e["confirmation_date"])<=cutoff]
    assert full_confirmed==prefix_events


def test_online_greenup_rejects_flat_trajectory():
    dates=np.datetime64("2025-01-01")+np.arange(0,181,5).astype("timedelta64[D]")
    result=detect_greenups_online_matrix(dates,np.full((len(dates),1),.25))
    assert result["events_by_pixel"]==[[]]
