"""Regression tests for independent-auditor findings RA-H1, RA-H2 and RA-M1."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from radiant.config import RadiantConfig
from radiant.data import TokenBatch
from radiant.losses import _masked_mean, masked_training_view, radiant_objective
from radiant.model import RadiantOutput
from radiant.training import _batch_loss, train_radiant


def make_batch(*, include_invalid=True):
    b, n, k, d = 2, 4, 6, 5
    reflectance = np.full((b, n, k), 0.2, dtype=np.float32)
    token_mask = np.ones((b, n), dtype=bool)
    reflectance_mask = np.ones((b, n, k), dtype=bool)
    if include_invalid:
        token_mask[0, -1] = False
        reflectance_mask[0, -1] = False
        reflectance[0, -1] = np.nan
    return TokenBatch(
        reflectance=reflectance,
        sensor_id=np.zeros((b, n), dtype=np.int64),
        day_index=np.tile(np.arange(n, dtype=np.int64), (b, 1)),
        qa=np.zeros((b, n, 2), dtype=np.float32),
        reflectance_mask=reflectance_mask,
        token_mask=token_mask,
        weather=np.ones((b, d, 7), dtype=np.float32),
        weather_mask=np.ones((b, d, 7), dtype=bool),
        weather_units={"Rs": "MJ m-2 d-1", "Tmin": "degC", "Tmax": "degC",
                       "Tmean": "degC", "P": "mm d-1", "ET0": "mm d-1",
                       "u2": "m s-1"},
        platform_id=np.zeros((b, n), dtype=np.int64),
        metadata={"qa_schema": ["cloud", "shadow"], "reflectance_unit": "1"},
        group_id=np.array(["farm-a", "farm-b"]),
    )


class GatePassedDecoder(nn.Module):
    radiant_gate_passed = True


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.2))
        self.optical_decoder = GatePassedDecoder()

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, batch):
        b, n, k = np.asarray(batch.reflectance).shape
        d = np.asarray(batch.weather).shape[1]
        states = self.scale.expand(b, d, 7)
        optical = torch.sigmoid(self.scale).expand(b, n, k)
        contamination = (0.25 + 0.25 * torch.sigmoid(self.scale)).expand(b, n, 3)
        events = torch.sigmoid(self.scale).expand(b, d, 5)
        residual = (0.01 * states)
        return RadiantOutput(
            states=states,
            traits={},
            event_logits=events,
            event_prob=events,
            contamination_logits=torch.zeros_like(contamination),
            contamination_prob=contamination,
            optical_prediction=optical,
            sar_prediction_linear=None,
            diagnostics={"residual": residual},
            encoder_features=states[:, :n, :],
        )


def test_masked_mean_ignores_nan_values_at_zero_weight():
    values = torch.tensor([float("nan"), 2.0, float("nan")])
    mask = torch.tensor([False, True, False])
    result = _masked_mean(values, mask)
    assert torch.isfinite(result)
    assert result.item() == 2.0


def test_radiant_objective_and_batch_loss_are_finite_with_invalid_token_nan():
    batch = make_batch(include_invalid=True)
    model = TinyModel()
    output = model(batch)
    direct = radiant_objective(output, batch)
    assert torch.isfinite(direct["total"])
    for seed in range(40):
        losses = _batch_loss(model, batch, RadiantConfig(seed=seed), seed)
        assert torch.isfinite(losses["total"]), f"non-finite objective for masking seed {seed}"


def test_band_masking_never_removes_every_valid_band_from_a_token():
    batch = make_batch(include_invalid=False)
    original = np.asarray(batch.reflectance_mask, dtype=bool)
    for seed in range(100):
        context, targets = masked_training_view(batch, seed, mode="bands", fraction=0.15)
        remaining = np.asarray(context.reflectance_mask, dtype=bool)
        valid_tokens = np.asarray(batch.token_mask, dtype=bool)
        assert np.all(remaining[valid_tokens].sum(axis=-1) >= 1), f"seed {seed} removed a token's final band"
        assert np.all((targets & remaining) == 0)
        assert np.all((targets | remaining)[original] == original[original])


def test_training_manifest_records_required_reproduction_fields(tmp_path):
    batch = make_batch(include_invalid=True)
    model = TinyModel()
    train_radiant(
        model, [batch], [batch], tmp_path,
        config=RadiantConfig(seed=7), epochs=1, patience=1, lr=3e-4, seed=7,
        input_paths={"archive": "/private/archive", "proposal": "/private/split.json"},
    )
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["learning_rate"] == 3e-4
    assert manifest["patience"] == 1
    assert manifest["epoch_limit"] == 1
    assert isinstance(manifest["command_line"], list)
    assert manifest["input_paths"]["archive"] == "/private/archive"
    assert manifest["input_paths"]["proposal"] == "/private/split.json"
    assert manifest["thread_count"] >= 1
    assert manifest["peak_memory_bytes"] is None or manifest["peak_memory_bytes"] > 0
