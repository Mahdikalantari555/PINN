"""Progress log, exact resume and the frozen-decoder requirement of train_radiant."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radiant import training  # noqa: E402
from radiant.config import RadiantConfig  # noqa: E402
from radiant.model import PLATFORM_DECODER_KEYS, RADIANTModel  # noqa: E402
from radiant.simulator import generate_twin  # noqa: E402

CLEAN_TREE = {"git_sha": "abc123", "working_tree_dirty": False, "git_status_sha256": "1" * 64,
              "git_diff_sha256": "2" * 64, "git_untracked_files": []}


class _Decoder(nn.Module):
    def __init__(self, platform_id):
        super().__init__(); self.linear = nn.Linear(15, 8); self.radiant_gate_passed = True
        self.platform_id = platform_id

    def forward(self, features):
        return torch.sigmoid(self.linear(features))


def _model(*, frozen):
    torch.manual_seed(0)
    bank = nn.ModuleDict({key: _Decoder(pid) for pid, key in PLATFORM_DECODER_KEYS.items()})
    if frozen:
        bank.requires_grad_(False)
    return RADIANTModel(8, 4, config=RadiantConfig(), optical_decoder=bank)


def _chunks(seed):
    return [generate_twin(2, 90, seed).batch, generate_twin(2, 90, seed + 1).batch]


def _real_kwargs(**changes):
    return {"data_hashes": {"archive": "3" * 64}, "split_manifest": {"status": "locked"},
            "owner_authorized": True, **changes}


def _rows(directory):
    return [json.loads(line) for line in (directory / "progress.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(autouse=True)
def clean_tree(monkeypatch):
    monkeypatch.setattr(training, "_git_provenance", lambda: dict(CLEAN_TREE))


def test_progress_log_tracks_every_epoch_and_names_the_resume_checkpoint(tmp_path):
    result = training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), tmp_path, config=RadiantConfig(),
                                    epochs=3, patience=5, seed=18, run_kind="real", **_real_kwargs())
    rows = _rows(tmp_path)
    assert [row["epoch"] for row in rows] == [1, 2, 3] and all(row["epochs"] == 3 for row in rows)
    assert rows[-1]["best_validation_total"] == result["best_validation_total"]
    assert all(row["elapsed_seconds"] > 0 for row in rows) and rows[-1]["eta_seconds"] == 0
    assert (tmp_path / "checkpoints" / "last.pt").exists() and (tmp_path / "checkpoints" / "best.pt").exists()
    manifest = result["manifest"]
    assert manifest["run_kind"] == "real" and manifest["optical_decoder_unchanged"] is True
    assert sorted(manifest["optical_decoder_state_sha256"]) == sorted(PLATFORM_DECODER_KEYS.values())
    assert manifest["resumed_from_epoch"] == 0 and manifest["epochs_completed"] == 3


def test_resume_reproduces_the_uninterrupted_run(tmp_path):
    whole, split = tmp_path / "whole", tmp_path / "split"
    training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), whole, config=RadiantConfig(),
                           epochs=3, patience=5, seed=18, run_kind="real", **_real_kwargs())
    training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), split, config=RadiantConfig(),
                           epochs=1, patience=5, seed=18, run_kind="real", **_real_kwargs())
    resumed = training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), split, config=RadiantConfig(),
                                     epochs=3, patience=5, seed=18, run_kind="real", resume=True, **_real_kwargs())
    resumed_log = json.loads((split / "training_log.json").read_text(encoding="utf-8"))
    whole_log = json.loads((whole / "training_log.json").read_text(encoding="utf-8"))
    assert len(resumed_log) == 3 and resumed["manifest"]["resumed_from_epoch"] == 1
    for a, b in zip(whole_log, resumed_log):
        assert a["epoch"] == b["epoch"]
        assert a["validation_total"] == pytest.approx(b["validation_total"], rel=1e-6, abs=1e-9)
    assert resumed["best_validation_total"] == pytest.approx(
        json.loads((whole / "run_manifest.json").read_text(encoding="utf-8"))["best_validation_total"], rel=1e-6)
    assert [row["epoch"] for row in _rows(split)] == [1, 2, 3]
    # Starting from scratch ignores last.pt and reproduces the same first epoch again.
    again = training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), split, config=RadiantConfig(),
                                   epochs=1, patience=5, seed=18, run_kind="real", **_real_kwargs())
    assert again["log"][0]["validation_total"] == pytest.approx(whole_log[0]["validation_total"], rel=1e-6)


@pytest.mark.parametrize("change", [{"seed": 19}, {"data_hashes": {"archive": "4" * 64}},
                                    {"split_manifest": {"status": "other"}}])
def test_resume_refuses_another_seed_data_hash_or_split(tmp_path, change):
    kwargs = _real_kwargs()
    training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), tmp_path, config=RadiantConfig(),
                           epochs=1, patience=5, seed=18, run_kind="real", **kwargs)
    with pytest.raises(RuntimeError, match="resume checkpoint belongs to another"):
        training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), tmp_path, config=RadiantConfig(),
                               epochs=3, patience=5, resume=True, run_kind="real",
                               **{**kwargs, "seed": 18, **change})


def test_crash_at_the_best_checkpoint_write_cannot_pair_a_new_best_with_old_weights(tmp_path, monkeypatch):
    """The process may stop between the two checkpoint writes of an epoch.

    Resuming from what is then on disk must end on the same weights as the
    uninterrupted run, not on older weights under the newer best value.
    """
    whole, split = tmp_path / "whole", tmp_path / "split"
    kwargs = dict(config=RadiantConfig(), epochs=4, patience=5, seed=18, run_kind="real", **_real_kwargs())
    whole_model = _model(frozen=True)
    whole_result = training.train_radiant(whole_model, _chunks(3), _chunks(9), whole, **kwargs)
    validation = [row["validation_total"] for row in whole_result["log"]]
    improvements = [i for i, value in enumerate(validation) if value == min(validation[:i + 1])]
    assert improvements[-1] > 0                        # the last improvement is not in the opening epoch
    real_save, writes = torch.save, []

    def crash_before_the_last_improvement(obj, path, *args, **options):
        if Path(path).name == "best.pt":
            writes.append(path)
            if len(writes) == len(improvements):
                raise RuntimeError("simulated crash before best.pt")
        real_save(obj, path, *args, **options)

    monkeypatch.setattr(training.torch, "save", crash_before_the_last_improvement)
    with pytest.raises(RuntimeError, match="simulated crash"):
        training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), split, **kwargs)
    monkeypatch.setattr(training.torch, "save", real_save)   # not undo(): the clean-tree patch must stay
    split_model = _model(frozen=True)
    resumed = training.train_radiant(split_model, _chunks(3), _chunks(9), split, resume=True, **kwargs)
    assert resumed["best_validation_total"] == pytest.approx(whole_result["best_validation_total"], rel=1e-6)
    for name, tensor in whole_model.state_dict().items():
        assert torch.allclose(split_model.state_dict()[name], tensor, rtol=1e-5, atol=1e-7), name


def test_resume_refuses_a_checkpoint_of_another_config(tmp_path):
    kwargs = _real_kwargs()
    training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), tmp_path, config=RadiantConfig(),
                           epochs=1, patience=5, seed=18, run_kind="real", **kwargs)
    with pytest.raises(RuntimeError, match="another config"):
        training.train_radiant(_model(frozen=True), _chunks(3), _chunks(9), tmp_path,
                               config=RadiantConfig(kl_weight=2e-3), epochs=3, patience=5, seed=18,
                               run_kind="real", resume=True, **kwargs)


def test_real_run_refuses_trainable_decoders(tmp_path):
    with pytest.raises(RuntimeError, match="frozen R0 decoders"):
        training.train_radiant(_model(frozen=False), _chunks(3), _chunks(9), tmp_path, config=RadiantConfig(),
                               epochs=1, seed=18, run_kind="real", **_real_kwargs())


def test_real_run_requires_the_five_platform_bank(tmp_path):
    torch.manual_seed(0)
    single = nn.ModuleDict({"L8_OLI": _Decoder(0)})
    single.requires_grad_(False)
    with pytest.raises(RuntimeError, match="all five platform-specific"):
        training.train_radiant(RADIANTModel(8, 4, optical_decoder=single), _chunks(3), _chunks(9), tmp_path,
                               config=RadiantConfig(), epochs=1, seed=18, run_kind="real", **_real_kwargs())


def test_synthetic_run_records_whether_test_decoders_changed(tmp_path):
    result = training.train_radiant(_model(frozen=False), _chunks(3), _chunks(9), tmp_path, config=RadiantConfig(),
                                    epochs=1, seed=18, run_kind="synthetic")
    assert result["manifest"]["run_kind"] == "synthetic"
    assert result["manifest"]["optical_decoder_unchanged"] is False
