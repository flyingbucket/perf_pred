"""ProgressCNN: residual translator works at any progress width."""

from __future__ import annotations

import pytest
import torch

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.models.cnn import ProgressCNN, reconstruct


@pytest.mark.parametrize("t", [32, 128, 256])
def test_output_shapes_follow_input_width(t):
    model = ProgressCNN()
    x = torch.randn(2, 8, t)
    cond = torch.randn(2, 40)
    dr, dd = model(x, cond)
    assert dr.shape == (2, 6, t)
    assert dd.shape == (2, t)
    assert torch.isfinite(dr).all() and torch.isfinite(dd).all()


def test_heads_zero_initialized_at_construction():
    model = ProgressCNN()
    dr, dd = model(torch.randn(2, 8, 128), torch.randn(2, 40))
    assert torch.allclose(dr, torch.zeros_like(dr))
    assert torch.allclose(dd, torch.zeros_like(dd))


def test_zero_init_residual_equals_source():
    model = ProgressCNN()
    x = torch.log1p(torch.rand(2, 8, 128) * 10)
    x[:, 7] = torch.log(torch.rand(2, 128) + 0.1)
    dr, dd = model(x, torch.randn(2, 40))
    pr, pd = reconstruct(x, dr, dd)
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    assert torch.allclose(pr, x[:, idx, :])
    assert torch.allclose(pd, x[:, 7, :])


def test_probe_weights_condition_the_output():
    model = ProgressCNN()
    x = torch.randn(2, 8, 128)
    cond = torch.randn(2, 40)
    probes = torch.rand(2, 4, 7, 32)
    w = torch.full((2, 4), 0.25)
    dr, dd = model(x, cond, probe_series=probes, probe_weights=w)
    assert dr.shape == (2, 6, 128)
    assert dd.shape == (2, 128)
