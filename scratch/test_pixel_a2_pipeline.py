import json
import numpy as np

import pixel_a2_pipeline as pipeline


def test_process_field_runs_pixelwise_doy_dae_agdd_arms(tmp_path, monkeypatch):
    dates=[]; ndvi=[]; evi=[]
    for year in range(2020,2026):
        d=np.datetime64(f"{year}-03-01")+np.arange(0,210,10).astype("timedelta64[D]")
        dae=np.arange(0,210,10,dtype=float)
        v=.12+.60/(1+np.exp(-(dae-45)/13))+.004*np.sin(dae/7+year)
        if year==2025:
            v=v-.10*np.clip((dae-100)/25,0,1)
        dates.extend(d.tolist()); evi.extend(v.tolist()); ndvi.extend(v.tolist())
    dates=np.asarray(dates,dtype="datetime64[D]")
    ndvi=np.asarray(ndvi,float)[:,None]; evi=np.asarray(evi,float)[:,None]
    cube=tmp_path/"field_184_pixels.npz"
    np.savez_compressed(cube,dates=dates.astype(str),pixel_rc=np.array([[4,5]],dtype=np.int16),
                        ndvi=ndvi,evi2=evi)
    daily_dates=np.arange(np.datetime64("2020-01-01"),np.datetime64("2026-01-01"),
                          dtype="datetime64[D]")
    agdd=np.arange(len(daily_dates),dtype=float)*5.0
    arrays={"f184_daily_dates":daily_dates.astype(str),"f184_agdd":agdd}

    def fake_wise(dates_arg, matrix, **kwargs):
        year=str(np.asarray(dates_arg,dtype="datetime64[D]")[0])[:4]
        event={"greenup_date":f"{year}-03-01","confirmation_date":f"{year}-03-21",
               "momentum":.025,"anchor_semantics":"remote_sensing_greenup_proxy_not_verified_emergence"}
        return {"events_by_pixel":[[event] for _ in range(matrix.shape[1])]}
    monkeypatch.setattr(pipeline,"detect_greenups_matrix",fake_wise)
    result=pipeline.process_field(cube,arrays,184,test_year=2025)
    assert result["fit_counts"]=={"doy":1,"dae":1,"agdd":1}
    assert result["anchor_counts"]=={str(y):1 for y in range(2020,2026)}
    assert result["event_counts"]=={str(y):1 for y in range(2020,2026)}
    assert result["multi_event_pixels"]=={str(y):0 for y in range(2020,2026)}
    assert result["candidate_events"]["2020"][0][0]["greenup_date"]=="2020-03-01"
    assert result["score_coverage"]["agdd"]["pixels"]==1
    assert np.isfinite(result["score_agdd"]).any()
    assert np.isfinite(result["score_agdd_ou"]).any()
    heldout=np.flatnonzero(np.array([str(d)[:4]=="2025" for d in result["dates"]]))
    assert np.nanmedian(result["residual_agdd"][heldout[-5:]]) < np.nanmedian(result["residual_agdd"][heldout[:5]])


def test_process_field_rejects_nonmonotonic_weather_axis(tmp_path,monkeypatch):
    cube=tmp_path/"field_184_pixels.npz"
    dates=np.datetime64("2020-03-01")+np.arange(0,100,10).astype("timedelta64[D]")
    np.savez_compressed(cube,dates=dates.astype(str),pixel_rc=np.array([[0,0]]),
                        ndvi=np.ones((10,1))*.2,evi2=np.ones((10,1))*.3)
    daily_dates=np.arange(np.datetime64("2020-01-01"),np.datetime64("2026-01-01"),
                          dtype="datetime64[D]")
    agdd=np.arange(len(daily_dates),dtype=float)
    agdd[10]=0
    arrays={"f184_daily_dates":daily_dates.astype(str),"f184_agdd":agdd}
    monkeypatch.setattr(pipeline,"detect_greenups_matrix",
                        lambda d,m,**k:{"events_by_pixel":[[] for _ in range(m.shape[1])]})
    import pytest
    with pytest.raises(ValueError,match="monotonic"):
        pipeline.process_field(cube,arrays,184,test_year=2025)



def test_a2_input_provenance_hashes_and_field_membership(tmp_path):
    import hashlib
    import json
    import pytest
    pixel_dir=tmp_path/"pixels"; pixel_dir.mkdir()
    cube=pixel_dir/"field_184_pixels.npz"; cube.write_bytes(b"pixel-cube")
    tensor=tmp_path/"tensor.npz"; tensor.write_bytes(b"stage1-tensor")
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (pixel_dir/"pixel_series_manifest.json").write_text(json.dumps({
        "read_only":True,"fields":[{"field":184,"file":cube.name,"sha256":sha(cube)}]}))
    (tmp_path/"tensor_manifest.json").write_text(json.dumps({
        "fields":[184],"output_sha256":sha(tensor)}))
    provenance=pipeline.validate_inputs(pixel_dir,tensor)
    assert provenance["pixel_cube_count"]==1
    cube.write_bytes(b"tampered")
    with pytest.raises(ValueError,match="SHA256 mismatch"):
        pipeline.validate_inputs(pixel_dir,tensor)


def test_a2_input_provenance_rejects_field_mismatch(tmp_path):
    import hashlib
    import json
    import pytest
    pixel_dir=tmp_path/"pixels"; pixel_dir.mkdir()
    cube=pixel_dir/"field_184_pixels.npz"; cube.write_bytes(b"pixel-cube")
    tensor=tmp_path/"tensor.npz"; tensor.write_bytes(b"stage1-tensor")
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (pixel_dir/"pixel_series_manifest.json").write_text(json.dumps({
        "read_only":True,"fields":[{"field":184,"file":cube.name,"sha256":sha(cube)}]}))
    (tmp_path/"tensor_manifest.json").write_text(json.dumps({
        "fields":[185],"output_sha256":sha(tensor)}))
    with pytest.raises(ValueError,match="field IDs"):
        pipeline.validate_inputs(pixel_dir,tensor)



def test_full_pixel_a2_runner_writes_hashed_outputs_and_manifest(tmp_path, monkeypatch):
    import hashlib
    import json
    from pathlib import Path
    pixel_dir=tmp_path/"pixels"; pixel_dir.mkdir()
    dates=[]; ndvi=[]; evi=[]
    for year in range(2020,2026):
        d=np.datetime64(f"{year}-03-01")+np.arange(0,210,10).astype("timedelta64[D]")
        dae=np.arange(0,210,10,dtype=float)
        v=.12+.60/(1+np.exp(-(dae-45)/13))+.004*np.sin(dae/7+year)
        if year==2025: v=v-.10*np.clip((dae-100)/25,0,1)
        dates.extend(d.tolist()); ndvi.extend(v.tolist()); evi.extend(v.tolist())
    dates=np.asarray(dates,dtype="datetime64[D]")
    cube=pixel_dir/"field_184_pixels.npz"
    np.savez_compressed(cube,dates=dates.astype(str),pixel_rc=np.array([[4,5]],dtype=np.int16),
                        ndvi=np.asarray(ndvi,float)[:,None],evi2=np.asarray(evi,float)[:,None])
    daily_dates=np.arange(np.datetime64("2020-01-01"),np.datetime64("2026-01-01"),
                          dtype="datetime64[D]")
    tensor=tmp_path/"stage1_tensor.npz"
    np.savez_compressed(tensor,f184_daily_dates=daily_dates.astype(str),
                        f184_agdd=np.arange(len(daily_dates),dtype=float)*5.0)
    sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (pixel_dir/"pixel_series_manifest.json").write_text(json.dumps({
        "read_only":True,"fields":[{"field":184,"file":cube.name,"sha256":sha(cube)}]}))
    (tmp_path/"tensor_manifest.json").write_text(json.dumps({
        "fields":[184],"output_sha256":sha(tensor)}))

    def fake_wise(dates_arg,matrix,**kwargs):
        year=str(np.asarray(dates_arg,dtype="datetime64[D]")[0])[:4]
        event={"greenup_date":f"{year}-03-01","confirmation_date":f"{year}-03-21",
               "momentum":.025,"anchor_semantics":"remote_sensing_greenup_proxy_not_verified_emergence"}
        return {"events_by_pixel":[[event] for _ in range(matrix.shape[1])]}
    monkeypatch.setattr(pipeline,"detect_greenups_matrix",fake_wise)
    out=tmp_path/"a2_output"
    manifest=pipeline.run(pixel_dir,tensor,out,test_year=2025)
    assert manifest["status"]=="finite_scores_present_review_required"
    assert manifest["archive_acceptance"].startswith("NOT_EVALUATED")
    assert manifest["anchor_config"]["detector"]=="retrospective_wise_style"
    assert manifest["coverage"]["pixel_fraction"]==1.0
    item=manifest["fields"][0]
    assert item["fit_counts"]["agdd"]==1
    assert item["score_coverage"]["agdd"]["pixels"]==1
    assert sha(out/item["file"])==item["sha256"]
    assert sha(out/item["diagnostics_file"])==item["diagnostics_sha256"]
    assert (out/"pixel_a2_manifest.json").is_file()



def test_phenology_alignment_suppresses_phase_shift_false_alarm(tmp_path, monkeypatch):
    dates=[]; ndvi=[]; evi=[]; anchors={}
    for year in range(2020,2026):
        anchor=np.datetime64(f"{year}-03-01") + (np.timedelta64(30,"D") if year==2025 else np.timedelta64(0,"D"))
        anchors[str(year)]=str(anchor)
        d=anchor+np.arange(0,210,10).astype("timedelta64[D]")
        dae=np.arange(0,210,10,dtype=float)
        v=.12+.60/(1+np.exp(-(dae-45)/13))+.002*np.sin(dae/8+year)
        dates.extend(d.tolist()); ndvi.extend(v.tolist()); evi.extend(v.tolist())
    dates=np.asarray(dates,dtype="datetime64[D]")
    cube=tmp_path/"field_184_pixels.npz"
    np.savez_compressed(cube,dates=dates.astype(str),pixel_rc=np.array([[4,5]],dtype=np.int16),
                        ndvi=np.asarray(ndvi,float)[:,None],evi2=np.asarray(evi,float)[:,None])
    daily_dates=np.arange(np.datetime64("2020-01-01"),np.datetime64("2026-01-01"),
                          dtype="datetime64[D]")
    agdd=np.arange(len(daily_dates),dtype=float)*5.0
    arrays={"f184_daily_dates":daily_dates.astype(str),"f184_agdd":agdd}

    def fake_wise(dates_arg,matrix,**kwargs):
        year=str(np.asarray(dates_arg,dtype="datetime64[D]")[0])[:4]
        event={"greenup_date":anchors[year],"confirmation_date":str(np.datetime64(anchors[year])+np.timedelta64(20,"D")),
               "momentum":.025,"anchor_semantics":"remote_sensing_greenup_proxy_not_verified_emergence"}
        return {"events_by_pixel":[[event] for _ in range(matrix.shape[1])]}
    monkeypatch.setattr(pipeline,"detect_greenups_matrix",fake_wise)
    result=pipeline.process_field(cube,arrays,184,test_year=2025)
    heldout=np.flatnonzero(np.array([str(d)[:4]=="2025" for d in result["dates"]]))
    doy=np.nanmedian(result["score_doy"][heldout])
    dae=np.nanmedian(result["score_dae"][heldout])
    agdd_score=np.nanmedian(result["score_agdd"][heldout])
    assert doy>dae*1.5
    assert doy>agdd_score*1.5



def test_process_field_rejects_duplicate_pixel_dates(tmp_path):
    import pytest
    dates=np.array(["2020-03-01","2020-03-01","2020-03-11"],dtype="datetime64[D]")
    cube=tmp_path/"field_184_pixels.npz"
    np.savez_compressed(cube,dates=dates.astype(str),pixel_rc=np.array([[0,0]]),
                        ndvi=np.ones((3,1))*.2,evi2=np.ones((3,1))*.3)
    daily_dates=np.arange(np.datetime64("2020-01-01"),np.datetime64("2026-01-01"),
                          dtype="datetime64[D]")
    arrays={"f184_daily_dates":daily_dates.astype(str),"f184_agdd":np.arange(len(daily_dates),dtype=float)}
    with pytest.raises(ValueError,match="unique and sorted"):
        pipeline.process_field(cube,arrays,184,test_year=2025)



def test_online_anchor_mode_scores_only_after_confirmation(tmp_path,monkeypatch):
    dates=[]; ndvi=[]; evi=[]
    for year in range(2020,2026):
        d=np.datetime64(f"{year}-03-01")+np.arange(0,210,10).astype("timedelta64[D]")
        dae=np.arange(0,210,10,dtype=float)
        v=.12+.60/(1+np.exp(-(dae-45)/13))+.004*np.sin(dae/7+year)
        dates.extend(d.tolist()); ndvi.extend(v.tolist()); evi.extend(v.tolist())
    dates=np.asarray(dates,dtype="datetime64[D]")
    cube=tmp_path/"field_184_pixels.npz"
    np.savez_compressed(cube,dates=dates.astype(str),pixel_rc=np.array([[4,5]],dtype=np.int16),
        ndvi=np.asarray(ndvi,float)[:,None],evi2=np.asarray(evi,float)[:,None])
    daily_dates=np.arange(np.datetime64("2020-01-01"),np.datetime64("2026-01-01"),
                          dtype="datetime64[D]")
    arrays={"f184_daily_dates":daily_dates.astype(str),"f184_agdd":np.arange(len(daily_dates),dtype=float)*5.0}

    def fake_online(dates_arg,matrix,**kwargs):
        year=str(np.asarray(dates_arg,dtype="datetime64[D]")[0])[:4]
        first={"greenup_date":f"{year}-03-01","confirmation_date":f"{year}-03-21",
               "momentum":.015,"anchor_semantics":"causal_trailing_polynomial_greenup_proxy_not_verified_emergence",
               "anchor_mode":"online_trailing"}
        later={"greenup_date":f"{year}-06-01","confirmation_date":f"{year}-06-21",
               "momentum":.05,"anchor_semantics":"causal_trailing_polynomial_greenup_proxy_not_verified_emergence",
               "anchor_mode":"online_trailing"}
        return {"events_by_pixel":[[first,later] for _ in range(matrix.shape[1])]}
    monkeypatch.setattr(pipeline,"detect_greenups_online_matrix",fake_online)
    result=pipeline.process_field(cube,arrays,184,test_year=2025,anchor_mode="online_trailing")
    assert result["anchor_mode"]=="online_trailing"
    assert result["fit_counts"]["agdd"]==1
    scored_dates=result["dates"][np.isfinite(result["score_agdd"][:,0])]
    assert len(scored_dates)>0
    assert scored_dates.min()>=np.datetime64("2025-03-21")
    assert result["anchor_metadata"]["2025"][0]["confirmation_date"]=="2025-03-21"
    assert result["anchor_metadata"]["2025"][0]["momentum"]==.015
    assert result["multi_event_pixels"]["2025"]==1



def test_cycle_records_never_absorb_next_calendar_year_observations():
    dates=np.array(["2025-03-01","2025-12-20","2026-01-05","2026-03-01"],dtype="datetime64[D]")
    evi=np.array([.2,.7,.1,.2],dtype=float)
    daily_dates=np.arange(np.datetime64("2025-01-01"),np.datetime64("2027-01-01"),
                          dtype="datetime64[D]")
    agdd=np.arange(len(daily_dates),dtype=float)*5
    anchors={"2025":np.datetime64("2025-03-01"),"2026":np.datetime64("2026-03-01")}
    records=pipeline._records_for_pixel(dates,np.ones(4),evi,anchors,daily_dates,agdd,
                                        min_observations=2)
    assert records["dae"]["2025"]["dates"].max()==np.datetime64("2025-12-20")



def test_anchor_config_is_explicit_and_distinguishes_online_from_retrospective():
    retrospective=pipeline._anchor_config("retrospective_wise")
    online=pipeline._anchor_config("online_trailing")
    assert retrospective["max_window_days"]==45
    assert retrospective["event_selection"]=="maximum_momentum_per_calendar_year"
    assert retrospective["a2_score_start"]=="greenup_candidate_date"
    assert online["event_selection"]=="first_confirmed_event_per_calendar_year"
    assert online["a2_score_start"]=="confirmation_date"
    assert online["smoother"]=="past_only_trailing_local_polynomial"
    assert online["greenup_rise_rule"]=="mean(current_7d)>mean(previous_7d)"
