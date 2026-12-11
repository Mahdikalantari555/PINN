"""Pixel-level phenology-aligned empirical benchmark (A1, A2-DAE, A2-AGDD)."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from wise_emergence import detect_greenups_matrix, detect_greenups_online_matrix
from phenology_aligned_baseline import fit_aligned_baseline, score_aligned_baseline
from local_tools.common import atomic_savez_compressed, write_json


def _anchor_config(mode):
    common={"max_window_days":45,"min_samples":4,"polynomial_degree":2,
            "macd_fast_span":5,"macd_slow_span":10,"macd_divergence_ema_span":5,
            "macd_threshold":0.01,"macd_divergence_threshold":0.0,
            "greenup_rise_test_days":7,"greenup_rise_rule":"mean(current_7d)>mean(previous_7d)",
            "momentum_threshold":0.01,
            "minimum_event_separation_days":45}
    if mode=="retrospective_wise":
        return {**common,"detector":"retrospective_wise_style",
            "smoother":"symmetric_local_polynomial_full_calendar_year",
            "momentum_statistic":"mean_positive_macd_from_candidate_to_end_of_available_year_series",
            "event_selection":"maximum_momentum_per_calendar_year",
            "a2_score_start":"greenup_candidate_date"}
    if mode=="online_trailing":
        return {**common,"detector":"project_online_trailing_polynomial_macd",
            "smoother":"past_only_trailing_local_polynomial",
            "momentum_statistic":"maximum_positive_macd_until_confirmation",
            "event_selection":"first_confirmed_event_per_calendar_year",
            "a2_score_start":"confirmation_date"}
    raise ValueError(f"unsupported anchor mode: {mode}")


def _year_of(dates):
    return (dates.astype("datetime64[Y]").astype(int)+1970).astype(str)


def _records_for_pixel(dates, ndvi, evi2, anchors, daily_dates, daily_agdd,
                       *, min_observations=8, max_cycle_days=365,
                       confirmations=None, require_confirmation=False):
    years=sorted(anchors)
    records={"doy":{},"dae":{},"agdd":{}}
    anchor_dates={y:anchors[y] for y in years if not np.isnat(anchors[y])}
    for y in years:
        year_idx=np.flatnonzero(_year_of(dates)==str(y))
        valid=year_idx[np.isfinite(evi2[year_idx])]
        if len(valid)>=min_observations:
            ds=dates[valid]
            year_start=np.datetime64(f"{y}-01-01","D")
            doy=(ds-year_start).astype(int).astype(float)+1.0
            records["doy"][str(y)]={"dates":ds,"coordinate":doy,"values":evi2[valid]}
        anchor=anchor_dates.get(y)
        if anchor is None: continue
        # A cycle record is confined to its anchor calendar year. This prevents
        # future-year acquisitions/anchors from changing a held-out year's scores.
        year_end=np.datetime64(f"{int(y)+1}-01-01","D")
        cycle_end=min(anchor+np.timedelta64(max_cycle_days,"D"),year_end)
        idx=np.flatnonzero((dates>=anchor)&(dates<cycle_end)&np.isfinite(evi2))
        if require_confirmation:
            confirmation=(confirmations or {}).get(str(y),np.datetime64("NaT","D"))
            if np.isnat(confirmation): continue
            idx=idx[dates[idx]>=confirmation]
        if len(idx)<min_observations: continue
        obs_dates=dates[idx]
        dae=(obs_dates-anchor).astype("timedelta64[D]").astype(float)
        daily_ord=daily_dates.astype("datetime64[D]").astype("int64")
        obs_ord=obs_dates.astype("datetime64[D]").astype("int64")
        anchor_ord=anchor.astype("datetime64[D]").astype("int64")
        if anchor_ord<daily_ord[0] or anchor_ord>daily_ord[-1] or obs_ord.min()<daily_ord[0] or obs_ord.max()>daily_ord[-1]:
            continue
        agdd_anchor=float(np.interp(anchor_ord,daily_ord,daily_agdd))
        agdd_obs=np.interp(obs_ord,daily_ord,daily_agdd)-agdd_anchor
        agdd_obs=np.maximum(agdd_obs,0.0)
        records["dae"][str(y)]={"dates":obs_dates,"coordinate":dae,"values":evi2[idx]}
        records["agdd"][str(y)]={"dates":obs_dates,"coordinate":agdd_obs,"values":evi2[idx]}
    return records


def process_field(cube_path,tensor_arrays,field_id,*,test_year=2025,
                  min_observations=8,min_training_years=3,max_cycle_days=365,
                  anchor_mode="retrospective_wise"):
    with np.load(cube_path,allow_pickle=False) as z:
        dates=z["dates"].astype("datetime64[D]")
        pixel_rc=z["pixel_rc"]
        ndvi=z["ndvi"].astype(float)
        ev=z["evi2"].astype(float)
    if dates.ndim!=1 or len(dates)==0 or np.isnat(dates).any() or np.any(np.diff(dates).astype("timedelta64[D]").astype(int)<=0):
        raise ValueError(f"field {field_id}: pixel dates must be non-empty, valid, unique and sorted")
    if ndvi.ndim!=2 or ev.ndim!=2 or ndvi.shape!=ev.shape or ndvi.shape!=(len(dates),len(pixel_rc)):
        raise ValueError(f"field {field_id}: pixel index arrays must have matching [date,pixel] shapes")
    if pixel_rc.ndim!=2 or pixel_rc.shape[1]!=2 or len(pixel_rc)==0 or np.any(pixel_rc<0):
        raise ValueError(f"field {field_id}: pixel row/column coordinates are invalid")
    if len(np.unique(pixel_rc,axis=0))!=len(pixel_rc):
        raise ValueError(f"field {field_id}: duplicate pixel row/column coordinates")
    if np.isinf(ndvi).any() or np.isinf(ev).any():
        raise ValueError(f"field {field_id}: pixel index arrays contain infinite values")
    p=f"f{int(field_id)}_"
    daily_dates=tensor_arrays[p+"daily_dates"].astype("datetime64[D]")
    daily_agdd=tensor_arrays[p+"agdd"].astype(float)
    if len(daily_dates)!=len(daily_agdd) or np.isnat(daily_dates).any() or not np.isfinite(daily_agdd).all():
        raise ValueError(f"field {field_id}: invalid Stage-1 daily AGDD axis")
    if np.any(np.diff(daily_dates).astype("timedelta64[D]").astype(int)!=1):
        raise ValueError(f"field {field_id}: daily weather axis is not contiguous")
    if np.any(np.diff(daily_agdd)<-1e-8) or np.any(daily_agdd< -1e-8):
        raise ValueError(f"field {field_id}: cumulative AGDD must be non-negative and monotonic")
    if dates[0]<daily_dates[0] or dates[-1]>daily_dates[-1]:
        raise ValueError(f"field {field_id}: pixel observation dates extend outside the Stage-1 weather axis")
    if anchor_mode not in {"retrospective_wise","online_trailing"}:
        raise ValueError("anchor_mode must be retrospective_wise or online_trailing")
    years=sorted(set(_year_of(dates).tolist()))
    test=str(test_year)
    train=[y for y in years if int(y)<int(test_year)]
    if len(train)<min_training_years:
        raise ValueError(f"field {field_id}: fewer than {min_training_years} pre-test years")

    anchors={y:np.full(ndvi.shape[1],np.datetime64("NaT","D"),dtype="datetime64[D]") for y in years}
    anchor_meta={y:[None]*ndvi.shape[1] for y in years}
    event_counts={y:0 for y in years}; multi_event_pixels={y:0 for y in years}
    candidate_events={y:[[] for _ in range(ndvi.shape[1])] for y in years}
    for year in years:
        idx=np.flatnonzero(_year_of(dates)==year)
        if len(idx)<4: continue
        detector=(detect_greenups_matrix if anchor_mode=="retrospective_wise"
                  else detect_greenups_online_matrix)
        result=detector(dates[idx],ndvi[idx,:])
        candidate_events[year]=result["events_by_pixel"]
        event_counts[year]=int(sum(len(events) for events in result["events_by_pixel"]))
        multi_event_pixels[year]=int(sum(len(events)>1 for events in result["events_by_pixel"]))
        for px,events in enumerate(result["events_by_pixel"]):
            if events:
                if anchor_mode=="online_trailing":
                    # The first confirmed event is irrevocable; selecting the
                    # strongest event from the full year would leak future events.
                    chosen=min(events,key=lambda e:e["confirmation_date"])
                else:
                    chosen=max(events,key=lambda e:e["momentum"])
                anchors[year][px]=np.datetime64(chosen["greenup_date"],"D")
                anchor_meta[year][px]={"greenup_date":chosen["greenup_date"],
                                       "confirmation_date":chosen["confirmation_date"],
                                       "momentum":float(chosen["momentum"]),
                                       "semantics":chosen.get("anchor_semantics",
                                           "remote_sensing_greenup_proxy_not_verified_emergence"),
                                       "anchor_mode":anchor_mode}

    n_dates,n_pixels=ev.shape
    out={name:np.full((n_dates,n_pixels),np.nan,dtype=np.float32)
         for name in ("score_doy","score_dae","score_agdd","score_dae_ou","score_agdd_ou","residual_doy","residual_dae","residual_agdd")}
    fit_counts={"doy":0,"dae":0,"agdd":0}
    skipped={"no_test_year_anchor":0,"insufficient_training_cycles":0,"baseline_or_ou_fit":0}
    for px in range(n_pixels):
        px_anchors={y:anchors[y][px] for y in years}
        px_confirmations={y:(np.datetime64(anchor_meta[y][px]["confirmation_date"],"D")
                             if anchor_meta[y][px] is not None else np.datetime64("NaT","D"))
                          for y in years}
        recs=_records_for_pixel(dates,ndvi[:,px],ev[:,px],px_anchors,daily_dates,daily_agdd,
                                min_observations=min_observations,max_cycle_days=max_cycle_days,
                                confirmations=px_confirmations,
                                require_confirmation=(anchor_mode=="online_trailing"))
        for alignment in ("doy","dae","agdd"):
            records=recs[alignment]
            train_available=[y for y in train if y in records]
            if test not in records:
                if alignment=="agdd": skipped["no_test_year_anchor"]+=1
                continue
            if len(train_available)<min_training_years:
                if alignment=="agdd": skipped["insufficient_training_cycles"]+=1
                continue
            try:
                model,_=fit_aligned_baseline(records,train_years=train_available,
                                             alignment=alignment,fit_ou=(alignment!="doy"))
                scored=score_aligned_baseline(model,records[test],year=test)
            except ValueError:
                if alignment=="agdd": skipped["baseline_or_ou_fit"]+=1
                continue
            pos={d:i for i,d in enumerate(dates)}
            for d,raw_score,ou_score,resid in zip(scored["dates"],scored["raw_residual_score"],
                                                    scored["ou_innovation_score"],scored["residual"]):
                j=pos.get(d)
                if j is not None:
                    out[f"score_{alignment}"][j,px]=raw_score
                    if alignment in ("dae","agdd"):
                        out[f"score_{alignment}_ou"][j,px]=ou_score
                    out[f"residual_{alignment}"][j,px]=resid
            fit_counts[alignment]+=1
    anchor_counts={y:int(np.isfinite(anchors[y]).sum()) for y in years}
    score_coverage={}
    for arm in ("doy","dae","agdd"):
        finite=np.isfinite(out[f"score_{arm}"])
        score_pixels=int(np.any(finite,axis=0).sum())
        score_coverage[arm]={"pixels":score_pixels,"total_pixels":int(n_pixels),
                             "pixel_fraction":float(score_pixels/max(1,n_pixels)),
                             "pixel_dates":int(finite.sum()),
                             "heldout_dates":int(np.any(finite,axis=1).sum())}
    return {"pixel_rc":pixel_rc,"dates":dates,**out,
            "fit_counts":fit_counts,"anchor_counts":anchor_counts,"event_counts":event_counts,
            "multi_event_pixels":multi_event_pixels,
            "score_coverage":score_coverage,"skipped":skipped,
            "candidate_events":candidate_events,"anchors":{y:[None if np.isnat(a) else str(a) for a in anchors[y]] for y in years},
            "anchor_metadata":anchor_meta,"training_years":train,"test_year":test,
            "anchor_mode":anchor_mode}


def _sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()


def validate_inputs(pixel_dir,tensor_path):
    pixel_dir=Path(pixel_dir); tensor_path=Path(tensor_path)
    pm=pixel_dir/"pixel_series_manifest.json"
    tm=tensor_path.parent/"tensor_manifest.json"
    if not pm.is_file() or not tm.is_file():
        raise ValueError("pixel-series or Stage-1 tensor manifest is missing")
    pixel_manifest=json.loads(pm.read_text())
    tensor_manifest=json.loads(tm.read_text())
    if pixel_manifest.get("read_only") is not True:
        raise ValueError("pixel-series manifest is not marked read-only")
    if tensor_manifest.get("output_sha256")!=_sha256(tensor_path):
        raise ValueError("Stage-1 tensor SHA256 does not match its manifest")
    pixel_field_list=[int(x["field"]) for x in pixel_manifest.get("fields",[])]
    tensor_field_list=[int(x) for x in tensor_manifest.get("fields",[])]
    pixel_fields=set(pixel_field_list); tensor_fields=set(tensor_field_list)
    if (not pixel_fields or len(pixel_fields)!=len(pixel_field_list) or
            len(tensor_fields)!=len(tensor_field_list) or pixel_fields!=tensor_fields):
        raise ValueError("pixel cube field IDs must be unique and exactly match Stage-1 tensor fields")
    for item in pixel_manifest.get("fields",[]):
        path=pixel_dir/item["file"]
        if not path.is_file() or _sha256(path)!=item["sha256"]:
            raise ValueError(f"pixel cube missing or SHA256 mismatch: {path}")
    return {"pixel_manifest_sha256":_sha256(pm),"tensor_manifest_sha256":_sha256(tm),
            "tensor_sha256":_sha256(tensor_path),"pixel_cube_count":len(pixel_manifest.get("fields",[]))}


def run(pixel_dir,tensor_path,out_dir,*,test_year=2025,fields=None,min_observations=8,
        min_training_years=3,max_cycle_days=365,anchor_mode="retrospective_wise"):
    pixel_dir=Path(pixel_dir); tensor_path=Path(tensor_path)
    provenance=validate_inputs(pixel_dir,tensor_path)
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    with np.load(tensor_path,allow_pickle=False) as arrays:
        available=sorted(int(k[1:k.index("_")]) for k in arrays.files
                         if k.startswith("f") and k.endswith("_daily_dates"))
        selected=available if fields is None else [int(x) for x in fields]
        summaries=[]
        for fid in selected:
            cube=pixel_dir/f"field_{fid}_pixels.npz"
            if not cube.is_file(): raise FileNotFoundError(f"missing pixel cube: {cube}")
            result=process_field(cube,arrays,fid,test_year=test_year,
                                 min_observations=min_observations,
                                 min_training_years=min_training_years,
                                 max_cycle_days=max_cycle_days,anchor_mode=anchor_mode)
            path=out/f"field_{fid}_a2_scores.npz"
            atomic_savez_compressed(path,dates=result["dates"].astype(str),pixel_rc=result["pixel_rc"],
                score_doy=result["score_doy"],score_dae=result["score_dae"],score_agdd=result["score_agdd"],
                score_dae_ou=result["score_dae_ou"],score_agdd_ou=result["score_agdd_ou"],
                residual_doy=result["residual_doy"],residual_dae=result["residual_dae"],
                residual_agdd=result["residual_agdd"])
            diagnostic_path=out/f"field_{fid}_a2_diagnostics.json"
            write_json(diagnostic_path, {
                "anchors":result["anchors"],"anchor_metadata":result["anchor_metadata"],
                "candidate_events":result["candidate_events"],
                "fit_counts":result["fit_counts"],"anchor_counts":result["anchor_counts"],
                "event_counts":result["event_counts"],"multi_event_pixels":result["multi_event_pixels"],
                "score_coverage":result["score_coverage"],
                "skipped":result["skipped"]},indent=2)+"\n")
            summaries.append({"field":fid,"file":path.name,"sha256":_sha256(path),
                              "diagnostics_file":diagnostic_path.name,
                              "diagnostics_sha256":_sha256(diagnostic_path),
                              "fit_counts":result["fit_counts"],"anchor_counts":result["anchor_counts"],
                              "event_counts":result["event_counts"],"multi_event_pixels":result["multi_event_pixels"],
                              "score_coverage":result["score_coverage"],
                              "skipped":result["skipped"],"n_pixels":int(len(result["pixel_rc"])),
                              "training_years":result["training_years"],"test_year":result["test_year"],"anchor_mode":result["anchor_mode"],
                              "anchor_semantics":"remote-sensing green-up proxy; not verified emergence"})
    n_agdd_scored=sum(x["score_coverage"]["agdd"]["pixels"] for x in summaries)
    n_agdd_total=sum(x["score_coverage"]["agdd"]["total_pixels"] for x in summaries)
    n_fields_scored=sum(x["score_coverage"]["agdd"]["pixels"]>0 for x in summaries)
    manifest={"status":"finite_scores_present_review_required" if n_agdd_scored>0 else "blocked_no_finite_agdd_scores",
              "coverage":{"fields_with_agdd_scores":int(n_fields_scored),"total_fields":len(summaries),
                          "field_fraction":float(n_fields_scored/max(1,len(summaries))),
                          "agdd_scored_pixels":int(n_agdd_scored),"total_pixels":int(n_agdd_total),
                          "pixel_fraction":float(n_agdd_scored/max(1,n_agdd_total))},
              "archive_acceptance":"NOT_EVALUATED: coverage and anchor quality thresholds require real-archive review",
              "test_year":int(test_year),"fields":summaries,"provenance":provenance,
              "alignments":{"doy":"multi-year DOY raw residual z-score (primary)",
                            "dae":"multi-year DAE raw residual z-score (primary); OU innovation (extension)",
                            "agdd":"multi-year AGDD raw residual z-score (primary); OU innovation (extension)"},
              "temporal_mode":("retrospective_full_calendar_year_wise_anchor; not online"
                               if anchor_mode=="retrospective_wise"
                               else "past_only_trailing_polynomial_anchor; scores begin at confirmation"),
              "anchor_config":_anchor_config(anchor_mode),
              "claim_level":"synthetic-tested method pipeline; phenology-anchor transfer and archive outputs not validated"}
    (out/"pixel_a2_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pixel-dir",required=True); ap.add_argument("--tensor",required=True)
    ap.add_argument("--out-dir",required=True); ap.add_argument("--test-year",type=int,default=2025)
    ap.add_argument("--fields",default=None); ap.add_argument("--min-observations",type=int,default=8)
    ap.add_argument("--anchor-mode",choices=("retrospective_wise","online_trailing"),default="retrospective_wise")
    ap.add_argument("--min-training-years",type=int,default=3); ap.add_argument("--max-cycle-days",type=int,default=365)
    a=ap.parse_args(argv)
    fields=None if not a.fields else [int(x) for x in a.fields.split(",")]
    try: result=run(a.pixel_dir,a.tensor,a.out_dir,test_year=a.test_year,fields=fields,
                    min_observations=a.min_observations,min_training_years=a.min_training_years,
                    max_cycle_days=a.max_cycle_days,anchor_mode=a.anchor_mode)
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}",file=sys.stderr); return 2
    print(json.dumps({"fields":len(result["fields"]),"manifest":str(Path(a.out_dir)/"pixel_a2_manifest.json")},indent=2))
    return 0

if __name__=="__main__": raise SystemExit(main())
