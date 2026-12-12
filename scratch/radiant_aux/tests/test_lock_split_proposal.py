"""A split becomes usable for real training only through an explicit, recorded owner statement."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

AUX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUX))
from lock_split_proposal import lock_proposal, main  # noqa: E402

STATEMENT = "Owner: I approve the four-block split with the 1.0 m non-touching embargo for training."


def proposal(**changes):
    return {"schema_version": "radiant-split-proposal-v2", "owner_authorized": False, "locked": False,
            "geometry_sha256": "a" * 64, "embargo_m": 1.0,
            "embargo_check": {"compliant": True, "violating_pair_count": 0}, "embargo_violations": {},
            "partitions": {"calibration": {"farm_ids": [1], "years": [2020]},
                           "train": {"farm_ids": [3], "years": [2020]},
                           "validation": {"farm_ids": [6], "years": [2024]},
                           "test": {"farm_ids": [8], "years": [2025]}},
            "buffer_farms": [], **changes}


def test_lock_records_the_statement_and_the_approved_proposal_hash():
    locked = lock_proposal(proposal(), "b" * 64, STATEMENT, "owner", "2026-12-12T00:00:00+00:00")
    assert locked["locked"] and locked["owner_authorized"] and locked["status"] == "LOCKED"
    assert locked["authorization_statement"] == STATEMENT and locked["authorized_by"] == "owner"
    assert locked["source_proposal_sha256"] == "b" * 64 and locked["locked_utc"]
    assert locked["embargo_m"] == 1.0 and "not a result" in locked["claim_boundary"]


@pytest.mark.parametrize("statement,by", [("   ", "owner"), ("approved", " "), ("", "")])
def test_lock_requires_a_statement_and_an_authorizing_party(statement, by):
    with pytest.raises(ValueError, match="required"):
        lock_proposal(proposal(), "b" * 64, statement, by, "2026-12-12T00:00:00+00:00")


def test_lock_refuses_an_embargo_violation_and_a_buffer_variant():
    with pytest.raises(ValueError, match="embargo"):
        lock_proposal(proposal(embargo_check={"compliant": False}), "b" * 64, STATEMENT, "owner", "t")
    with pytest.raises(ValueError, match="buffers"):
        lock_proposal(proposal(buffer_farms=[186]), "b" * 64, STATEMENT, "owner", "t")


def test_main_writes_a_new_file_once_and_never_overwrites(tmp_path, capsys):
    source = tmp_path / "proposal.json"
    source.write_text(json.dumps(proposal()), encoding="utf-8")
    out = tmp_path / "locked.json"
    argv = ["--proposal", str(source), "--out", str(out), "--authorization-statement", STATEMENT,
            "--authorized-by", "owner"]
    assert main(argv) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["source_proposal_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads(source.read_text(encoding="utf-8"))["locked"] is False      # the proposal is untouched
    assert main(argv) == 2 and "never overwritten" in capsys.readouterr().out
    assert main(argv[:-2] + ["--authorization-statement", " ", "--authorized-by", "owner"]) == 2


@pytest.mark.parametrize("text,expected", [
    ("**Verdict: READY TO TRAIN**", True),
    ("- Verdict: READY TO TRAIN (RADIANT scope)", True),
    ("verdict: ready to train", True),
    ("Verdict: NOT READY TO TRAIN", False),
    ("READY TO TRAIN is what I cannot give: verdict: NOT READY", False),
    ("The words READY TO TRAIN appear here, but there is no verdict line", False),
    ("Verdict: READY TO TRAIN\nVerdict: NOT READY TO TRAIN", False),
])
def test_auditor_gate_reads_the_verdict_line_not_a_substring(text, expected):
    from run_real_training import verdict_is_ready
    assert verdict_is_ready(text) is expected

