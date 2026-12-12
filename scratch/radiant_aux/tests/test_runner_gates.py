"""Gates of the real-data runners that a file on disk alone must not be able to satisfy."""
import hashlib
import json
import sys
from pathlib import Path

AUX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUX))
from real_inputs import HUMIDITY_PASS, weather_verification_problems  # noqa: E402
from local_tools.stage1_tensor import PASSES  # noqa: E402
from run_matched_baselines import checkpoint_binding_problems  # noqa: E402

MANIFESTS = sorted(set(PASSES) | {HUMIDITY_PASS})
RUN_MANIFEST = {"run_kind": "real", "split_manifest": {"path": "locked.json", "sha256": "a" * 64, "split_sha256": "c" * 64}}


def scored_checkpoint(directory, manifest):
    (directory / "checkpoints").mkdir(parents=True)
    if manifest is not None:
        (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory / "checkpoints" / "best.pt"


def test_checkpoint_of_a_real_run_on_the_locked_proposal_is_accepted(tmp_path):
    assert checkpoint_binding_problems(scored_checkpoint(tmp_path / "run", RUN_MANIFEST), "a" * 64) == []


def test_checkpoint_fitted_under_another_proposal_or_run_kind_is_refused(tmp_path):
    other = checkpoint_binding_problems(scored_checkpoint(tmp_path / "other", RUN_MANIFEST), "b" * 64)
    assert len(other) == 1 and "another split proposal" in other[0]
    twin = checkpoint_binding_problems(scored_checkpoint(tmp_path / "twin", {**RUN_MANIFEST, "run_kind": "synthetic"}), "a" * 64)
    assert len(twin) == 1 and "not a real-data run" in twin[0]
    unrecorded = checkpoint_binding_problems(scored_checkpoint(tmp_path / "unrecorded", {"run_kind": "real"}), "a" * 64)
    assert len(unrecorded) == 1 and "another split proposal" in unrecorded[0]


def test_checkpoint_without_a_readable_run_manifest_is_refused(tmp_path):
    missing = checkpoint_binding_problems(tmp_path / "nowhere" / "checkpoints" / "best.pt", "a" * 64)
    assert len(missing) == 1 and "no run manifest" in missing[0]
    broken = tmp_path / "broken"
    (broken / "checkpoints").mkdir(parents=True)
    (broken / "run_manifest.json").write_text("{not json", encoding="utf-8")
    unreadable = checkpoint_binding_problems(broken / "checkpoints" / "best.pt", "a" * 64)
    assert len(unreadable) == 1 and "unreadable" in unreadable[0]
    listed = checkpoint_binding_problems(scored_checkpoint(tmp_path / "list", [RUN_MANIFEST]), "a" * 64)
    assert len(listed) == 1 and "not an object" in listed[0]


def _weather_archive(directory):
    directory.mkdir(parents=True)
    digests = {}
    for name in MANIFESTS:
        path = directory / f"{name}_batch_manifest.json"
        path.write_text(json.dumps({"pass": name}), encoding="utf-8")
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def test_passing_reports_for_the_archive_on_disk_satisfy_the_weather_gate(tmp_path):
    digests = _weather_archive(tmp_path / "weather")
    report = {"status": "PASS", "batch_manifest_sha256": digests}
    assert weather_verification_problems(report, report, tmp_path / "weather") == []


def test_weather_gate_refuses_a_failed_report_or_a_manifest_replaced_after_the_check(tmp_path):
    digests = _weather_archive(tmp_path / "weather")
    report = {"status": "PASS", "batch_manifest_sha256": digests}
    failed = weather_verification_problems({**report, "status": "FAIL"}, report, tmp_path / "weather")
    assert len(failed) == 1 and "did not pass (status='FAIL')" in failed[0]
    (tmp_path / "weather" / f"{MANIFESTS[0]}_batch_manifest.json").write_text("{\"pass\": \"replaced\"}", encoding="utf-8")
    replaced = weather_verification_problems(report, report, tmp_path / "weather")
    assert replaced == [f"no passing check on disk for the current {MANIFESTS[0]} manifest"]
    # An unchecked pass, a missing file and a malformed report are problems, not exceptions.
    partial = {"status": "PASS", "batch_manifest_sha256": {k: v for k, v in digests.items() if k != MANIFESTS[1]}}
    (tmp_path / "weather" / f"{MANIFESTS[2]}_batch_manifest.json").unlink()
    malformed = weather_verification_problems(partial, ["not", "an", "object"], tmp_path / "weather")
    assert len(malformed) == 4
    assert any("report is not an object" in problem for problem in malformed)
    assert {problem.split("current ")[1].split(" manifest")[0] for problem in malformed[1:]} == set(MANIFESTS[:3])
