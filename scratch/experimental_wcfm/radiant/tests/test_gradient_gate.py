"""Regression tests for the owner-approved R0 gradient-sign amendment."""
import numpy as np
import torch
from torch import nn

from radiant.observations import finite_difference_gradient_correlation


class _LinearOracleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[1.0, 1e-5] + [0.0] * 13]))

    def forward(self, x):
        return x @ self.weight.T


def _oracle(x):
    return (x[:, :1] + 1e-5 * x[:, 1:2]).astype(np.float32)


def test_sign_agreement_excludes_subthreshold_reference_gradients():
    x = np.random.default_rng(4).normal(size=(8, 15)).astype(np.float32)
    report = finite_difference_gradient_correlation(
        _LinearOracleModel(), x, _oracle, n_samples=4, step=1e-3, seed=2,
        min_reference_magnitude=1e-3,
    )
    assert report["sign_agreement"] == 1.0
    assert report["sign_eligible_entries"] == 4
    assert report["sign_excluded_entries"] == 4
    assert report["sign_excluded_fraction"] == 0.5
    assert report["sign_reference_magnitude_threshold"] == 1e-3
    assert report["passed"]


def test_sign_threshold_must_be_positive_and_finite():
    x = np.ones((3, 15), dtype=np.float32)
    for threshold in (0.0, -1.0, float("nan"), float("inf")):
        try:
            finite_difference_gradient_correlation(
                _LinearOracleModel(), x, _oracle,
                min_reference_magnitude=threshold,
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid threshold accepted: {threshold}")
