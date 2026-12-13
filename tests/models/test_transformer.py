"""Transformer translator: patch tokens, per-bin decoder, probe attention."""

from __future__ import annotations

import pytest
import torch

from perf_pred.models.transformer import ProgressTransformer, bin_layout, reconstruct

C = 6


def _batch(b: int = 2, t: int = 64, l: int = 4, tp: int = 8):
    torch.manual_seed(0)
    x = torch.randn(b, C, t)
    src = torch.randn(b, 20)
    dst = torch.randn(b, 20)
    probes = torch.rand(b, l, C, tp)
    return x, src, dst, probes


def _n_tok(t: int, tokens: int, patch: int) -> int:
    return min(tokens, max(1, t // patch))


def _live(m: ProgressTransformer) -> None:
    torch.manual_seed(1)
    torch.nn.init.normal_(m.out.weight, std=0.2)
    torch.nn.init.zeros_(m.out.bias)
    m.eval()


def test_output_shapes_and_finite():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    dr, attn = m(x, src, dst, probes, mode="attn")
    assert dr.shape == (2, C, 64)
    assert attn.shape == (2, _n_tok(64, 32, 4), 4)
    assert torch.isfinite(dr).all()


def test_one_model_accepts_different_bin_counts():
    m = ProgressTransformer(channels=C, tokens=32, patch=4).eval()
    for t in (32, 128, 256):
        x, src, dst, probes = _batch(t=t)
        with torch.no_grad():
            dr, attn = m(x, src, dst, probes, mode="attn")
        assert dr.shape == (2, C, t)
        assert attn.shape == (2, _n_tok(t, 32, 4), 4)


def test_width_below_patch_does_not_crash():
    m = ProgressTransformer(channels=C, tokens=8, patch=4).eval()
    for t in (1, 2, 3):
        x, src, dst, _ = _batch(t=t)
        with torch.no_grad():
            dr, _ = m(x, src, dst, mode="off")
        assert dr.shape == (2, C, t)


def test_heads_zero_initialized_at_construction():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    dr, _ = m(x, src, dst, probes, mode="attn")
    assert torch.allclose(dr, torch.zeros_like(dr))


def test_zero_init_residual_equals_source():
    x, src, dst, probes = _batch()
    x = torch.log1p(torch.rand(2, C, 64) * 10)
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    dr, _ = m(x, src, dst, probes, mode="attn")
    assert torch.allclose(reconstruct(x, dr), x)


def test_off_mode_ignores_probes():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    _live(m)
    dr_a, attn_a = m(x, src, dst, probes, mode="off")
    dr_b, attn_b = m(x, src, dst, probes + 5.0, mode="off")
    assert attn_a is None and attn_b is None
    assert torch.allclose(dr_a, dr_b, atol=1e-6)


def test_attention_is_a_distribution_over_probes():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    _live(m)
    _, attn = m(x, src, dst, probes, mode="attn")
    n = _n_tok(64, 32, 4)
    assert torch.allclose(attn.sum(-1), torch.ones(2, n), atol=1e-5)
    assert (attn >= 0).all()


def test_uniform_mode_returns_no_attention_and_sees_probe_content():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    _live(m)
    dr_a, attn = m(x, src, dst, probes, mode="uniform")
    dr_b, _ = m(x, src, dst, probes + 1.0, mode="uniform")
    assert attn is None
    assert not torch.allclose(dr_a, dr_b, atol=1e-7)


def test_probe_mask_sets_attention_mass_to_zero():
    x, src, dst, probes = _batch(l=4)
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    _live(m)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[:, 1] = True
    _, attn = m(x, src, dst, probes, mode="attn", probe_mask=mask)
    assert torch.allclose(attn[..., 1], torch.zeros(2, _n_tok(64, 32, 4)), atol=1e-6)


def test_masking_every_probe_is_rejected():
    x, src, dst, probes = _batch(l=4)
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    mask = torch.ones(2, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="every probe"):
        m(x, src, dst, probes, mode="attn", probe_mask=mask)


def test_static_vector_changes_the_prediction():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    _live(m)
    dr_a, _ = m(x, src, dst, probes, mode="off")
    dr_b, _ = m(x, src + 1.0, dst, probes, mode="off")
    assert not torch.allclose(dr_a, dr_b, atol=1e-7)


def test_gradients_reach_the_probe_encoder_through_attention():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    _live(m)
    dr, _ = m(x, src, dst, probes, mode="attn")
    dr.square().mean().backward()
    assert m.probe_enc.c1.weight.grad is not None
    assert m.probe_enc.c1.weight.grad.abs().sum() > 0


def test_nan_inputs_stay_finite():
    x, src, dst, probes = _batch()
    x[0, 0, 0] = float("nan")
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    _live(m)
    dr, attn = m(x, src, dst, probes, mode="attn")
    assert torch.isfinite(dr).all()
    assert torch.isfinite(attn).all()


def test_unknown_mode_is_rejected():
    x, src, dst, probes = _batch()
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    with pytest.raises(ValueError, match="unknown mode"):
        m(x, src, dst, probes, mode="bogus")


def test_relative_position_distinguishes_bins_inside_one_patch():
    m = ProgressTransformer(channels=C, tokens=32, patch=4)
    u = torch.tensor([[0.1], [0.9], [0.1]])
    rel = m.rel(u)
    assert torch.allclose(rel[0], rel[2])
    assert not torch.allclose(rel[0], rel[1])


def test_bin_layout_covers_every_bin():
    idx, u = bin_layout(128, 32)
    assert idx.shape == (128,) and u.shape == (128,)
    assert idx.min() >= 0 and idx.max() < 32
    assert ((u >= 0) & (u < 1)).all()
