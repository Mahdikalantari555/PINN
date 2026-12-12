"""Small explicit CLI: twin smoke, real-data preflight, fail-closed train gate check.

The ``train`` subcommand performs gate verification only. It writes a BLOCKED
status report and returns exit code 2 while any gate is unmet; it never trains,
writes a checkpoint, or emits a metric. Real training stays blocked until the
conditions in ``Research/41_RADIANT_Training_Authorization_2026-12-10.md``
(SRF/R0 emulator gate, ``u2`` contract, SAR incidence, locked split, baselines,
independent physics-auditor verdict) are verified in a follow-up change.
"""
from __future__ import annotations
import argparse,json,platform,subprocess
from dataclasses import fields as dc_fields
from pathlib import Path
from .evaluation import RadiantSplit,real_data_preflight,write_blocked_report
from .simulator import generate_twin
from .data import validate_token_batch

_REQUIRED_WEATHER_UNITS=("MJ m-2 d-1","degC","degC","degC","mm d-1","mm d-1","m s-1")
_WEATHER_KEYS=("Rs","Tmin","Tmax","Tmean","P","ET0","u2")


def _git_sha():
    try:return subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:return "unknown"


def _tree_dirty():
    try:return bool(subprocess.check_output(["git","status","--porcelain"],text=True,stderr=subprocess.DEVNULL).strip())
    except Exception:return None


def _split_blockers(manifest):
    path=manifest.get("split_manifest")
    if not path:return ["locked split manifest absent (manifest.split_manifest)"]
    p=Path(path)
    if not p.exists():return [f"locked split manifest missing: {path}"]
    try:payload=json.loads(p.read_text())
    except Exception as exc:return [f"locked split manifest unreadable: {exc}"]
    allowed={f.name for f in dc_fields(RadiantSplit)}
    kwargs={}
    for k,v in payload.items():
        if k not in allowed:continue
        kwargs[k]=tuple(v) if k.endswith(("_indices","_groups","_years")) else v
    try:RadiantSplit(**kwargs).validate()
    except Exception as exc:return [f"locked split invalid: {exc}"]
    return []


def _train_gate_report(manifest,*,epochs,seed,physics_weight):
    gates=[];blockers=[]
    def gate(name,problems,detail=""):
        gates.append({"gate":name,"status":"blocked" if problems else "passed","detail":detail})
        blockers.extend(problems)
    preflight=real_data_preflight(manifest.get("required_paths",[]),manifest.get("expected_hashes",{}))
    gate("input_preflight",[f"input preflight BLOCKED (missing={preflight['missing_inputs']}, "
         f"hash_mismatch={preflight['hash_mismatch']})"] if preflight["status"]=="BLOCKED" else [],
         preflight["status"])
    auth=manifest.get("authorization_record")
    gate("owner_authorization_record",
         [] if auth and Path(auth).exists() else
         [f"owner authorization record absent/unreadable: {auth!r} (see Research/41_)"],
         str(auth or ""))
    gate("locked_split_group_year_disjoint",_split_blockers(manifest))
    srf_paths=[str(p) for p in (manifest.get("srf_paths") or [])]
    srf_missing=[p for p in srf_paths if not Path(p).exists()]
    gate("official_srf_present",
         [f"official SRF files absent on disk (declared={srf_paths}); optical physics loss remains locked (R0)"]
         if not srf_paths else [f"official SRF file missing: {p}" for p in srf_missing])
    wu=manifest.get("weather_units") or {}
    gate("weather_units_u2_contract",
         [] if tuple(wu.get(k) for k in _WEATHER_KEYS)==_REQUIRED_WEATHER_UNITS else
         ["weather_units contract mismatch: u2 must be 'm s-1' with the exact adapter tuple; "
          "check the Stage-1 tensor manifest and the declared weather provenance"])
    gate("sar_incidence",
         ["SAR requested but per-scene/per-pixel incidence angle is absent (s1_features.csv has no "
          "incidence column); extract from MTL with per-orbit provenance before enabling sar_enabled"]
         if manifest.get("sar_enabled") or manifest.get("s1_enabled") else [],
         "sar_enabled=false")
    gate("physics_weight_lambda",
         ["nonzero physics weight maps to dynamics_weight, which is reserved at 0 until an "
          "independent process-closure loss exists (RadiantConfig.validate)"]
         if physics_weight not in (None,0,0.0) else [],
         f"lambda={physics_weight!r}")
    gate("epochs",[f"epochs must be >=1 for a training run, got {epochs}"] if int(epochs)<1 else [],
         f"epochs={epochs}")
    # This manifest check trains nothing. Real training goes through
    # scratch/radiant_aux/run_real_training.py, which builds per-farm TokenBatches
    # and refuses unless the split is locked, the weather and ET0 checks pass,
    # the five R0 decoders are frozen, an auditor verdict says READY TO TRAIN
    # and the git tree is clean.
    gate("real_training_wiring",
         ["real training is not run from this manifest: use "
          "scratch/radiant_aux/run_real_training.py with a locked split proposal "
          "(train_radiant refuses to train without per-farm TokenBatches and gate-passed decoders)"])
    return {"status":"BLOCKED" if blockers else "READY","metrics_written":False,"metrics":None,
            "blockers":blockers,"gates":gates,"preflight":preflight,
            "baselines":{"calendar_climatology":{"status":"implemented, not run in this harness",
                                                   "reason":"run with scratch/radiant_aux/run_matched_baselines.py "
                                                            "on the locked split (radiant.matched_eval)"},
                         "persistence":{"status":"implemented, not run in this harness",
                                        "reason":"run with scratch/radiant_aux/run_matched_baselines.py "
                                                 "on the locked split (radiant.matched_eval)"}},
            "seed":int(seed),"epochs_requested":int(epochs),"physics_weight":physics_weight,
            "git_sha":_git_sha(),"working_tree_dirty":_tree_dirty(),"python":platform.python_version(),
            "claim_boundary":"no training performed; no metric; L1 synthetic ceiling unchanged"}


def _write_train_status(out_dir,payload):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"radiant_train_status.json").write_text(json.dumps(payload,indent=2))
    lines=["# RADIANT train gate check","","**Status: BLOCKED**","","No training was performed, no checkpoint "
           "was written, and no metric was computed. Blockers:",""]
    lines+=[f"- {b}" for b in payload["blockers"]]
    (out/"radiant_train_status.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return out/"radiant_train_status.json"


def main(argv=None):
    p=argparse.ArgumentParser(prog="radiant")
    sub=p.add_subparsers(dest="command",required=True)
    twin=sub.add_parser("twin-smoke",help="generate an independent synthetic twin; no training")
    twin.add_argument("--pixels",type=int,default=4); twin.add_argument("--days",type=int,default=90)
    twin.add_argument("--seed",type=int,default=42)
    pre=sub.add_parser("real-preflight",help="check approved input file presence/hashes without reading labels")
    pre.add_argument("--manifest",required=True); pre.add_argument("--out",required=True)
    train=sub.add_parser("train",help="fail-closed gate check for real-data training; trains nothing while any gate is unmet")
    train.add_argument("--manifest",required=True); train.add_argument("--out-dir",required=True)
    train.add_argument("--epochs",type=int,default=1); train.add_argument("--seed",type=int,default=42)
    train.add_argument("--physics-weight",type=float,default=None,
                       help="physics lambda; nonzero is rejected (dynamics_weight is reserved at 0)")
    args=p.parse_args(argv)
    if args.command=="twin-smoke":
        data=generate_twin(args.pixels,args.days,args.seed); validate_token_batch(data.batch)
        print(json.dumps({"status":"OK","kind":"synthetic twin only","seed":data.seed,
                          "shape":list(data.batch.reflectance.shape),"claim":data.claim}))
        return 0
    if args.command=="train":
        try:manifest=json.loads(Path(args.manifest).read_text())
        except Exception as exc:
            payload={"status":"BLOCKED","metrics_written":False,"metrics":None,
                     "blockers":[f"manifest unreadable: {exc}"],"gates":[],"baselines":{},
                     "seed":int(args.seed),"epochs_requested":int(args.epochs),
                     "physics_weight":args.physics_weight,"git_sha":_git_sha(),
                     "python":platform.python_version(),
                     "claim_boundary":"no training performed; no metric; L1 synthetic ceiling unchanged"}
            _write_train_status(args.out_dir,payload);print(json.dumps(payload,indent=2));return 2
        payload=_train_gate_report(manifest,epochs=args.epochs,seed=args.seed,
                                   physics_weight=args.physics_weight)
        _write_train_status(args.out_dir,payload);print(json.dumps(payload,indent=2))
        return 2 if payload["blockers"] else 0
    manifest=json.loads(Path(args.manifest).read_text())
    result=real_data_preflight(manifest.get("required_paths",[]),manifest.get("expected_hashes",{}))
    write_blocked_report(args.out,result); print(json.dumps(result,indent=2))
    return 0 if result["status"]!="BLOCKED" else 2

if __name__=="__main__": raise SystemExit(main())
