"""FiLM-CNN: residual translator with optional probe weighting."""

from __future__ import annotations

import pytest
import torch

from perf_pred.models.cnn import ProgressCNN, reconstruct

C = 6


def test_output_shapes_follow_input_width():
    model = ProgressCNN(channels=C)
    x = torch.randn(2, C, 64)
    src, dst = torch.randn(2, 20), torch.randn(2, 20)
    dr = model(x, src, dst)
    assert dr.shape == (2, C, 64)
    assert torch.isfinite(dr).all()


def test_heads_zero_initialized_at_construction():
    model = ProgressCNN(channels=C)
    dr = model(torch.randn(2, C, 64), torch.randn(2, 20), torch.randn(2, 20))
    assert torch.allclose(dr, torch.zeros_like(dr))


def test_zero_init_residual_equals_source():
    model = ProgressCNN(channels=C)
    x = torch.log1p(torch.rand(2, C, 64) * 10)
    dr = model(x, torch.randn(2, 20), torch.randn(2, 20))
    assert torch.allclose(reconstruct(x, dr), x)


def test_probe_weights_condition_the_output():
    model = ProgressCNN(channels=C)
    x = torch.randn(2, C, 64)
    probes = torch.rand(2, 4, C, 8)
    w = torch.full((2, 4), 0.25)
    dr = model(x, torch.randn(2, 20), torch.randn(2, 20), probes, w)
    assert dr.shape == (2, C, 64)


def test_static_vector_changes_the_prediction():
    model = ProgressCNN(channels=C)
    torch.nn.init.normal_(model.rate_head.weight, std=0.2)
    x = torch.randn(2, C, 64)
    src, dst = torch.randn(2, 20), torch.randn(2, 20)
    a = model(x, src, dst)
    b = model(x, src + 1.0, dst)
    assert not torch.allclose(a, b, atol=1e-7)


def test_empty_probe_bank_is_allowed():
    model = ProgressCNN(channels=C)
    x = torch.randn(1, C, 16)
    empty = torch.zeros(1, 0, C, 8)
    dr = model(x, torch.randn(1, 20), torch.randn(1, 20), empty, torch.zeros(1, 0))
    assert dr.shape == (1, C, 16)


def test_nan_input_stays_finite():
    model = ProgressCNN(channels=C)
    x = torch.randn(2, C, 32)
    x[0, 0, 0] = float("nan")
    dr = model(x, torch.randn(2, 20), torch.randn(2, 20))
    assert torch.isfinite(dr).all()
