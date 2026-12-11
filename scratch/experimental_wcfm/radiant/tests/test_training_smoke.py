"""One-epoch mechanical smoke using a test-only decoder; not R0 or scientific evidence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import pytest
from torch import nn
from radiant.config import RadiantConfig
from radiant.model import RADIANTModel
from radiant.simulator import generate_twin
from radiant.training import train_radiant

class _TestDecoder(nn.Module):
    def __init__(self, platform_id):
        super().__init__(); self.linear=nn.Linear(15,8); self.radiant_gate_passed=True
        self.platform_id=platform_id
    def forward(self,x): return torch.sigmoid(self.linear(x))


def test_one_epoch_writes_reproducibility_artifacts(tmp_path):
    batch=generate_twin(2,90,18).batch
    bank=nn.ModuleDict({"L8_OLI": _TestDecoder(0), "S2A_MSI": _TestDecoder(2)})
    model=RADIANTModel(8,4,optical_decoder=bank)
    result=train_radiant(model,[batch],[batch],tmp_path,config=RadiantConfig(),epochs=1,patience=1,
                         seed=18,run_kind="synthetic")
    assert result["manifest"]["claim_boundary"]=="synthetic-only"
    assert (tmp_path/"run_manifest.json").exists()
    assert (tmp_path/"training_log.json").exists()
    assert (tmp_path/"checkpoints"/"best.pt").exists()


def test_real_training_refuses_dirty_git_tree(monkeypatch, tmp_path):
    from radiant import training
    from radiant.model import RADIANTModel
    monkeypatch.setattr(training, "_git_provenance", lambda: {
        "git_sha": "abc123", "working_tree_dirty": True,
        "git_status_sha256": "1" * 64, "git_diff_sha256": "2" * 64,
        "git_untracked_files": ["untracked.py"],
    })
    model = RADIANTModel(8, 4)
    with pytest.raises(RuntimeError, match="clean, identifiable git tree"):
        training.train_radiant(
            model, [], [], tmp_path, run_kind="real", owner_authorized=True,
            data_hashes={"archive": "3" * 64}, split_manifest={"status": "locked"},
        )
