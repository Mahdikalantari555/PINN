"""Platform routing and SRF reconciliation tests."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from radiant.model import RADIANTModel
from radiant.observations import (
    OpticalEmulator, PLATFORM_SRF_BANDS, SpectralResponse, load_optical_decoder_bank,
)


class _ConstantDecoder(nn.Module):
    def __init__(self, platform_id, value, n_bands=6, gate=True):
        super().__init__()
        self.platform_id = platform_id
        self.value = value
        self.n_bands = n_bands
        self.radiant_gate_passed = gate

    def forward(self, features):
        return torch.full((features.shape[0], self.n_bands), self.value,
                          dtype=features.dtype, device=features.device)


def _batch(platform_ids, sensor_ids=None):
    if sensor_ids is None:
        sensor_ids = [[0] * len(platform_ids[0])]
    return SimpleNamespace(
        platform_id=np.asarray(platform_ids, dtype=np.int64),
        sensor_id=np.asarray(sensor_ids, dtype=np.int64),
        token_mask=np.ones_like(platform_ids, dtype=bool),
    )


def test_srf_select_bands_preserves_exact_requested_order():
    names = ("blue", "green", "red", "nir08", "nir08a", "swir16", "swir22")
    srf = SpectralResponse(np.array([400., 500., 600.]), names,
                           np.ones((len(names), 3)), "synthetic-test")
    selected = srf.select_bands(PLATFORM_SRF_BANDS["S2A_MSI"])
    assert selected.band_names == ("blue", "green", "red", "nir08a", "swir16", "swir22")
    assert selected.response.shape == (6, 3)
    with pytest.raises(ValueError, match="missing required"):
        srf.select_bands(("blue", "B8A_DOES_NOT_EXIST"))


def test_platform_decoder_bank_routes_each_token_to_its_sensor():
    bank = nn.ModuleDict({
        "L8_OLI": _ConstantDecoder(0, 0.1),
        "S2A_MSI": _ConstantDecoder(2, 0.2),
    })
    model = RADIANTModel(6, 1, optical_decoder=bank)
    features = torch.zeros((1, 2, 15))
    batch = _batch([[0, 2]], [[0, 1]])
    pred = model._decode_optical(features, batch)
    torch.testing.assert_close(pred[0, 0], torch.full((6,), 0.1))
    torch.testing.assert_close(pred[0, 1], torch.full((6,), 0.2))


def test_mixed_platforms_cannot_use_a_single_decoder():
    model = RADIANTModel(6, 1, optical_decoder=_ConstantDecoder(0, 0.1))
    with pytest.raises(RuntimeError, match="mixed-platform"):
        model._decode_optical(torch.zeros((1, 2, 15)), _batch([[0, 2]]))


def test_decoder_bank_fails_closed_for_missing_or_ungated_platform():
    bank = nn.ModuleDict({"L8_OLI": _ConstantDecoder(0, 0.1, gate=False)})
    model = RADIANTModel(6, 1, optical_decoder=bank)
    with pytest.raises(RuntimeError, match="gates have not passed"):
        model._decode_optical(torch.zeros((1, 1, 15)), _batch([[0]]))
    bank = nn.ModuleDict({"L8_OLI": _ConstantDecoder(0, 0.1)})
    model = RADIANTModel(6, 1, optical_decoder=bank)
    with pytest.raises(RuntimeError, match="no R0 decoder"):
        model._decode_optical(torch.zeros((1, 1, 15)), _batch([[1]]))


def test_single_decoder_requires_explicit_platform_identity():
    decoder = _ConstantDecoder(0, 0.3)
    model = RADIANTModel(6, 1, optical_decoder=decoder)
    pred = model._decode_optical(torch.zeros((1, 1, 15)), _batch([[0]]))
    assert torch.allclose(pred, torch.full((1, 1, 6), 0.3))
    with pytest.raises(RuntimeError, match="platform does not match"):
        model._decode_optical(torch.zeros((1, 1, 15)), _batch([[2]]))


def test_decoder_bank_loader_requires_passing_platform_matched_checkpoint(tmp_path):
    path = tmp_path / "l8.pt"
    emulator = OpticalEmulator(n_bands=6)
    torch.save({
        "state_dict": emulator.state_dict(), "sensor_key": "L8_OLI",
        "platform_id": 0, "band_names": list(PLATFORM_SRF_BANDS["L8_OLI"]),
        "n_bands": 6, "n_features": 15, "hidden": 256, "depth": 3,
        "gate_passed": True, "srf_sha256": "a" * 64,
    }, path)
    bank = load_optical_decoder_bank({"L8_OLI": path})
    assert list(bank.keys()) == ["L8_OLI"]
    assert bank["L8_OLI"].radiant_gate_passed
    assert bank["L8_OLI"].platform_id == 0


def test_five_platform_decoder_bank_fits_cpu_parameter_budget():
    bank = nn.ModuleDict({
        key: OpticalEmulator(n_bands=6)
        for key in ("L8_OLI", "L9_OLI", "S2A_MSI", "S2B_MSI", "S2C_MSI")
    })
    model = RADIANTModel(6, 1, optical_decoder=bank)
    from radiant.config import RadiantConfig
    assert model.parameter_count() <= RadiantConfig().max_parameters
