import numpy as np
import torch
from cpgnet.data import prepare_multisensor_chunk
from cpgnet.model import CPGNet
from cpgnet.physics import PhysicsConfig

def fixture():
    hd=np.array(["2020-01-01","2020-01-17"],dtype="datetime64[D]")
    sd=np.array(["2020-01-01","2020-01-10"],dtype="datetime64[D]")
    fd=np.array(["2020-01-01","2020-01-10","2020-01-17"],dtype="datetime64[D]")
    hls=np.arange(2*3*2,dtype=np.float32).reshape(2,3,2)/10
    s1=np.arange(2*3,dtype=np.float32).reshape(2,3,1)/10
    return prepare_multisensor_chunk(hls_dates=hd,hls_features=hls,s1_dates=sd,s1_features=s1,
        forcing_dates=fd,apar_interval=np.array([0.,5.,4.]),temperature_response=np.array([.8,.9,.7]),
        senescence_gate=np.array([0.,0.,1.]),hls_feature_names=("ndvi","savi"),s1_feature_names=("vv_db",),
        pixel_mask=np.array([True,False,True]))

def test_multisensor_alignment_and_no_double_process_for_same_day():
    d=fixture()
    assert d["observations"].shape==(3,4,3)
    assert d["event_sensors"].tolist()==["HLS","S1","S1","HLS"]
    assert d["sensor_ids"][0].tolist()==[0,1,1,0]
    assert d["dt_days"][0].tolist()==[0.,0.,9.,7.]
    assert d["forcing"][0,0,0]==0 and not d["forcing_mask"][0,0,:2].any()
    assert d["forcing"][0,1,0]==0 and d["forcing_mask"][0,1].all()
    assert d["forcing"][0,2,0]==5 and d["forcing"][0,3,0]==4
    assert not d["feature_mask"][1].any() and not d["observation_mask"][1].any()

def test_array_adapter_output_runs_through_cpgnet():
    d=fixture()
    cfg=PhysicsConfig(0.,4.,1.,.1,.1,"normalized APAR","relative efficiency","normalized state increment",1.,"synthetic-only fixture")
    model=CPGNet(3,8,cfg,num_sensors=2)
    out=model(torch.tensor(np.nan_to_num(d["observations"])),torch.tensor(d["forcing"]),
              torch.tensor(d["dt_days"]),torch.tensor(d["observation_mask"]),
              torch.tensor(d["feature_mask"]),sensor_ids=torch.tensor(d["sensor_ids"]),
              forcing_mask=torch.tensor(d["forcing_mask"]))
    assert torch.isfinite(out.anomaly_score).all()

def test_missing_apar_disables_physics_for_interval():
    hd=np.array(["2020-01-01","2020-01-17"],dtype="datetime64[D]")
    fd=hd.copy(); hls=np.ones((2,2,1),np.float32)
    d=prepare_multisensor_chunk(hls_dates=hd,hls_features=hls,s1_dates=[],s1_features=np.empty((0,2,1)),
        forcing_dates=fd,apar_interval=np.array([0.,np.nan]),temperature_response=np.array([.8,.7]),
        hls_feature_names=("ndvi",),s1_feature_names=("vv",))
    assert not d["forcing_mask"][:,1,0].any()

def test_adapter_rejects_duplicate_sensor_dates():
    hd=np.array(["2020-01-01","2020-01-01"],dtype="datetime64[D]")
    hls=np.ones((2,2,1),np.float32)
    try:
        prepare_multisensor_chunk(hls_dates=hd,hls_features=hls,s1_dates=[],s1_features=np.empty((0,2,1)),
          forcing_dates=np.array(["2020-01-01"],dtype="datetime64[D]"),apar_interval=[0.],temperature_response=[.8],
          hls_feature_names=("ndvi",),s1_feature_names=("vv",))
    except ValueError: pass
    else: raise AssertionError("duplicate sensor dates must fail")
