"""Ranker: full source series -> probe weights through probe-query attention."""

from __future__ import annotations

import torch

from perf_pred.data.channels import CHANNELS
from perf_pred.models.ranker import ProbeTokenEncoder, Ranker, RankerEncoder


def _inputs(b: int = 4, l: int = 16, t: int = 128, tm: int = 32):
    torch.manual_seed(0)
    return torch.randn(b, len(CHANNELS), t), torch.rand(l, len(CHANNELS), tm)


def test_encoder_shapes():
    x, probes = _inputs()
    assert RankerEncoder()(x).shape == (4, 128, 32)
    assert ProbeTokenEncoder()(probes).shape == (16, 32)


def test_weights_are_distributions_and_attention_sums_to_one():
    x, probes = _inputs()
    w, attn = Ranker(n_probes=16)(x, probes)
    assert w.shape == (4, 16)
    assert torch.allclose(w.sum(-1), torch.ones(4), atol=1e-6)
    assert attn.shape == (4, 16, 128)
    assert torch.allclose(attn.sum(-1), torch.ones(4, 16), atol=1e-5)


def test_zero_init_is_exactly_uniform():
    x, probes = _inputs()
    w, _ = Ranker(n_probes=16)(x, probes)
    assert torch.allclose(w, torch.full((4, 16), 1 / 16), atol=0)


def test_weights_react_to_input_after_one_step():
    x, probes = _inputs()
    ranker = Ranker(n_probes=16)
    opt = torch.optim.Adam(ranker.parameters(), lr=1e-2)
    target = torch.softmax(torch.arange(16, dtype=torch.float32)[None], -1).repeat(4, 1)
    for _ in range(5):
        w, _ = ranker(x, probes)
        loss = -(target * torch.log(w + 1e-8)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    w_a, _ = ranker(x, probes)
    w_b, _ = ranker(x + 1.0, probes)
    assert not torch.allclose(w_a, w_b, atol=1e-6)


def test_gradients_reach_both_encoders_after_one_step():
    x, probes = _inputs()
    ranker = Ranker(n_probes=16)
    opt = torch.optim.Adam(ranker.parameters(), lr=1e-2)
    target = torch.softmax(torch.arange(16, dtype=torch.float32)[None], -1).repeat(4, 1)
    for _ in range(5):
        w, _ = ranker(x, probes)
        loss = -(target * torch.log(w + 1e-8)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    opt.zero_grad()
    w2, _ = ranker(x + 1.0, probes)
    w2.log().mean().backward()
    assert ranker.src_enc.c1.weight.grad.abs().sum() > 0
    assert ranker.probe_enc.c1.weight.grad.abs().sum() > 0


def test_batch_size_one_works():
    x, probes = _inputs(b=1)
    w, attn = Ranker(n_probes=16)(x, probes)
    assert w.shape == (1, 16) and attn.shape == (1, 16, 128)


def test_nan_and_zero_inputs_stay_finite():
    x, probes = _inputs()
    x[0, 0, 0] = float("nan")
    x[1] = 0.0
    w, attn = Ranker(n_probes=16)(x, probes)
    assert torch.isfinite(w).all() and torch.isfinite(attn).all()
    assert torch.allclose(w.sum(-1), torch.ones(4), atol=1e-6)
