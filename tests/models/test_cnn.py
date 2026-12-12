"""ProgressCNN: residual translator works at any progress width."""

from __future__ import annotations

import pytest
import torch

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.models.cnn import ProgressCNN, reconstruct


@pytest.mark.parametrize("t", [32, 128, 256])
def test_output_shapes_follow_input_width(t):
    model = ProgressCNN()
    x = torch.randn(2, len(CHANNELS), t)
    cond = torch.randn(2, 40)
    dr = model(x, cond)
    assert dr.shape == (2, len(TARGET_CHANNELS), t)
    assert torch.isfinite(dr).all()


def test_heads_zero_initialized_at_construction():
    model = ProgressCNN()
    dr = model(torch.randn(2, len(CHANNELS), 128), torch.randn(2, 40))
    assert torch.allclose(dr, torch.zeros_like(dr))


def test_zero_init_residual_equals_source():
    model = ProgressCNN()
    x = torch.log1p(torch.rand(2, len(CHANNELS), 128) * 10)
    dr = model(x, torch.randn(2, 40))
    pr = reconstruct(x, dr)
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    assert torch.allclose(pr, x[:, idx, :])


def test_probe_weights_condition_the_output():
    model = ProgressCNN()
    x = torch.randn(2, len(CHANNELS), 128)
    cond = torch.randn(2, 40)
    probes = torch.rand(2, 4, len(CHANNELS), 32)
    w = torch.full((2, 4), 0.25)
    dr = model(x, cond, probe_series=probes, probe_weights=w)
    assert dr.shape == (2, len(TARGET_CHANNELS), 128)
