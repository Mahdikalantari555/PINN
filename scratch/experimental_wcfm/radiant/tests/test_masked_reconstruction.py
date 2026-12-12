"""Masked reconstruction must decode the hidden token and must not see it.

Regression tests for the routing change of c401061: it decoded visible tokens
only, so `masked_observation` compared zeros with the observation, and a hidden
token's reflectance still reached the contamination head.
"""
import sys
from pathlib import Path

from dataclasses import replace
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radiant.losses import masked_training_view, radiant_objective  # noqa: E402
from radiant.model import PLATFORM_DECODER_KEYS, RADIANTModel  # noqa: E402
from radiant.simulator import generate_twin  # noqa: E402

LOSS_NAMES = ("observation", "sar", "dynamics", "prior", "events", "residual", "contamination",
              "masked_observation")


class _Decoder(nn.Module):
    def __init__(self, platform_id):
        super().__init__(); self.linear = nn.Linear(15, 8); self.radiant_gate_passed = True
        self.platform_id = platform_id

    def forward(self, features):
        return torch.sigmoid(self.linear(features))


def _model(*, frozen=True):
    """Twin-batch model with a frozen five-platform bank, as in a real run."""
    torch.manual_seed(0)
    bank = nn.ModuleDict({key: _Decoder(pid) for pid, key in PLATFORM_DECODER_KEYS.items()})
    if frozen:
        bank.requires_grad_(False)
    return RADIANTModel(8, 4, optical_decoder=bank)


def _hidden(batch, seed=11):
    context, hidden = masked_training_view(batch, seed, mode="random", fraction=0.15)
    return context, torch.as_tensor(hidden, dtype=torch.bool)


def test_hidden_tokens_get_the_decoder_output_not_zeros():
    context, hidden = _hidden(generate_twin(3, 120, 5).batch)
    assert hidden.any()
    model = _model()
    output = model(context)
    prediction = output.optical_prediction
    assert bool((prediction[hidden] != 0).any())
    # The value is the token's own platform decoder applied to its features.
    features = model._optical_features(output.states, output.traits, context)
    platform = torch.as_tensor(context.platform_id, dtype=torch.long)
    for pid, key in PLATFORM_DECODER_KEYS.items():
        selected = hidden & (platform == pid)
        if selected.any():
            assert torch.allclose(prediction[selected], model.optical_decoder[key](features[selected]))


def test_tokens_without_any_target_stay_undecoded():
    batch = generate_twin(3, 120, 5).batch
    output = _model()(batch)
    target = torch.as_tensor(batch.token_mask, dtype=torch.bool) | torch.as_tensor(
        batch.reflectance_mask, dtype=torch.bool).any(dim=-1)
    assert (~target).any()
    assert bool((output.optical_prediction[~target] == 0).all())
    assert torch.isfinite(output.optical_prediction[target]).all()


def test_masked_loss_reaches_the_traits_through_the_decoder():
    batch = generate_twin(3, 120, 5).batch
    context, hidden = _hidden(batch)
    model = _model()
    losses = radiant_objective(model(context), batch,
                               weights={**dict.fromkeys(LOSS_NAMES, 0.0), "masked_observation": 1.0},
                               target_mask=hidden)
    assert torch.isfinite(losses["masked_observation"])
    losses["masked_observation"].backward()
    gradient = model.trait_head[0].weight.grad
    assert gradient is not None and float(gradient.abs().sum()) > 0
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    # Frozen decoders receive no update of their own.
    assert all(p.grad is None for p in model.optical_decoder.parameters())


def test_hidden_reflectance_cannot_reach_any_prediction():
    context, hidden = _hidden(generate_twin(3, 120, 5).batch)
    model = _model(); model.eval()
    tampered = replace(context, reflectance=np.where(hidden[..., None], 0.97,
                                                      np.asarray(context.reflectance, np.float32)).astype("float32"))
    with torch.no_grad():
        first, second = model(context), model(tampered)
    for name in ("states", "optical_prediction", "contamination_prob", "event_prob"):
        assert torch.equal(getattr(first, name), getattr(second, name)), name
