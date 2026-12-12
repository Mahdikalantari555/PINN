"""Fail-closed `radiant train` CLI tests: gate checks only, never training/metrics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import hashlib,json
import pytest
from radiant.cli import main
from radiant.evaluation import real_data_preflight,write_blocked_report

_WEATHER_UNITS={"Rs":"MJ m-2 d-1","Tmin":"degC","Tmax":"degC","Tmean":"degC",
                "P":"mm d-1","ET0":"mm d-1","u2":"m s-1"}


def _split_payload(**overrides):
    payload={"train_indices":[0,1],"validation_indices":[2],"calibration_indices":[3],
             "test_indices":[4],"train_groups":["f1"],"validation_groups":["f2"],
             "calibration_groups":["f3"],"test_groups":["f4"],
             "train_years":[2020,2021],"validation_years":[2024],"test_years":[2025],
             "owner_authorized":True}
    payload.update(overrides)
    return payload


def _manifest(tmp_path,*,srf=True,split_payload=None,weather_units=None):
    data=tmp_path/"data.bin";data.write_bytes(b"declared-input")
    auth=tmp_path/"authorization.md";auth.write_text("owner authorization record (test fixture)\n")
    split=tmp_path/"split.json";split.write_text(json.dumps(split_payload or _split_payload()))
    manifest={"required_paths":[str(data)],
              "expected_hashes":{str(data):hashlib.sha256(data.read_bytes()).hexdigest()},
              "authorization_record":str(auth),"split_manifest":str(split),
              "weather_units":weather_units if weather_units is not None else dict(_WEATHER_UNITS),
              "sar_enabled":False}
    if srf:
        srf_file=tmp_path/"srf.csv";srf_file.write_text("wavelength,response\n500,1\n")
        manifest["srf_paths"]=[str(srf_file)]
    path=tmp_path/"manifest.json";path.write_text(json.dumps(manifest))
    return path


def _status(out_dir):
    return json.loads((Path(out_dir)/"radiant_train_status.json").read_text())


def test_train_blocks_without_srf_and_writes_no_metrics(tmp_path):
    out=tmp_path/"out"
    rc=main(["train","--manifest",str(_manifest(tmp_path,srf=False)),"--out-dir",str(out)])
    payload=_status(out)
    assert rc==2 and payload["status"]=="BLOCKED"
    assert payload["metrics_written"] is False and payload["metrics"] is None
    assert payload["baselines"]["calendar_climatology"]["status"].startswith("implemented")
    assert payload["baselines"]["persistence"]["status"].startswith("implemented")
    assert "not run" in payload["baselines"]["calendar_climatology"]["status"]
    assert any("SRF" in b for b in payload["blockers"])
    assert not (out/"checkpoints").exists()
    assert not list(out.rglob("best.pt"))


def test_train_blocks_on_split_group_leakage(tmp_path):
    out=tmp_path/"out"
    bad=_split_payload(test_groups=["f1"])  # f1 also in train_groups
    rc=main(["train","--manifest",str(_manifest(tmp_path,split_payload=bad)),"--out-dir",str(out)])
    payload=_status(out)
    assert rc==2 and payload["status"]=="BLOCKED"
    assert any("split invalid" in b for b in payload["blockers"])


def test_train_rejects_nonzero_physics_weight(tmp_path):
    out=tmp_path/"out"
    rc=main(["train","--manifest",str(_manifest(tmp_path)),"--out-dir",str(out),
             "--physics-weight","0.5"])
    payload=_status(out)
    assert rc==2
    assert any("dynamics_weight" in b for b in payload["blockers"])


def test_train_rejects_stage1_wind_units(tmp_path):
    out=tmp_path/"out"
    units=dict(_WEATHER_UNITS);units["u2"]="km/h"  # Stage-1 wind_speed_10m_max units
    rc=main(["train","--manifest",str(_manifest(tmp_path,weather_units=units)),
             "--out-dir",str(out)])
    payload=_status(out)
    assert rc==2
    assert any("u2" in b for b in payload["blockers"])


def test_train_still_blocked_when_documented_gates_supplied(tmp_path):
    out=tmp_path/"out"
    rc=main(["train","--manifest",str(_manifest(tmp_path)),"--out-dir",str(out),
             "--epochs","3","--seed","7"])
    payload=_status(out)
    assert rc==2 and payload["status"]=="BLOCKED"
    assert payload["seed"]==7 and payload["epochs_requested"]==3
    # The manifest check still trains nothing; real training has its own fail-closed runner.
    assert any("run_real_training.py" in b for b in payload["blockers"])
    assert payload["metrics"] is None and not list(out.rglob("best.pt"))


def test_preflight_report_md_reflects_actual_status(tmp_path):
    data=tmp_path/"data.bin";data.write_bytes(b"x")
    result=real_data_preflight([str(data)])
    assert result["status"]=="READY_FOR_OWNER_AUTHORIZATION"
    write_blocked_report(tmp_path/"out",result)
    md=(tmp_path/"out"/"real_evaluation_status.md").read_text()
    assert "**Status: READY_FOR_OWNER_AUTHORIZATION**" in md
    assert "**Status: BLOCKED**" not in md


def test_twin_smoke_still_ok(capsys):
    assert main(["twin-smoke","--pixels","2","--days","90","--seed","42"])==0
    assert "synthetic twin only" in capsys.readouterr().out
