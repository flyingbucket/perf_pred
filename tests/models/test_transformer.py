"""Transformer translator: fixed-token patches, per-bin decoder, probe attention."""

from __future__ import annotations

import pytest
import torch

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.models.transformer import ProgressTransformer, bin_layout, reconstruct


def _batch(b: int = 2, t: int = 32, l: int = 4):
    torch.manual_seed(0)
    x = torch.randn(b, 8, t)
    cond = torch.randn(b, 40)
    probes = torch.rand(b, l, 7, 16)
    return x, cond, probes


def _n_tok(t: int, tokens: int, patch: int) -> int:
    return min(tokens, max(1, t // patch))


def _live(m: ProgressTransformer) -> None:
    torch.manual_seed(1)
    torch.nn.init.normal_(m.out.weight, std=0.2)
    torch.nn.init.zeros_(m.out.bias)
    m.eval()


def test_output_shapes_and_finite():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    dr, dd, attn = m(x, cond, probes, mode="attn")
    assert dr.shape == (2, 6, 64) and dd.shape == (2, 64)
    assert attn.shape == (2, _n_tok(64, 32, 4), 4)
    assert torch.isfinite(dr).all() and torch.isfinite(dd).all()


def test_one_model_accepts_different_bin_counts():
    m = ProgressTransformer(tokens=32, patch=4)
    m.eval()
    for t in (64, 1024, 2048):
        x, cond, probes = _batch(t=t)
        with torch.no_grad():
            dr, dd, attn = m(x, cond, probes, mode="attn")
        assert dr.shape == (2, 6, t) and dd.shape == (2, t)
        assert attn.shape == (2, _n_tok(t, 32, 4), 4)


def test_width_below_patch_does_not_crash():
    m = ProgressTransformer(tokens=8, patch=4)
    m.eval()
    for t in (1, 2, 3):
        x, cond, _ = _batch(t=t)
        with torch.no_grad():
            dr, dd, _ = m(x, cond, mode="off")
        assert dr.shape == (2, 6, t) and dd.shape == (2, t)


def test_relative_position_distinguishes_bins_inside_one_patch():
    m = ProgressTransformer(tokens=32, patch=4)
    u = torch.tensor([[0.1], [0.9], [0.1]])
    rel = m.rel(u)
    assert torch.allclose(rel[0], rel[2])
    assert not torch.allclose(rel[0], rel[1])


def test_relative_position_is_not_constant_at_default_bins():
    for t in (128, 256, 1024):
        _, u = bin_layout(t, min(256, t // 4))
        assert u.unique().numel() > 1, t


def test_heads_zero_initialized_at_construction():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    dr, dd, _ = m(x, cond, probes, mode="attn")
    assert torch.allclose(dr, torch.zeros_like(dr))
    assert torch.allclose(dd, torch.zeros_like(dd))


def test_zero_init_residual_equals_source():
    x, cond, probes = _batch(t=64)
    x = torch.log1p(torch.rand(2, 8, 64) * 10)
    x[:, 7] = torch.log(torch.rand(2, 64) + 0.1)
    m = ProgressTransformer(tokens=32, patch=4)
    dr, dd, _ = m(x, cond, probes, mode="attn")
    pr, pd = reconstruct(x, dr, dd)
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    assert torch.allclose(pr, x[:, idx, :])
    assert torch.allclose(pd, x[:, 7, :])


def test_off_mode_ignores_probes():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    dr_a, dd_a, attn_a = m(x, cond, probes, mode="off")
    dr_b, dd_b, attn_b = m(x, cond, probes + 5.0, mode="off")
    assert attn_a is None and attn_b is None
    assert torch.allclose(dr_a, dr_b, atol=1e-6)
    assert torch.allclose(dd_a, dd_b, atol=1e-6)


def test_attention_is_a_distribution_over_probes():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    _, _, attn = m(x, cond, probes, mode="attn")
    n = _n_tok(64, 32, 4)
    assert torch.allclose(attn.sum(-1), torch.ones(2, n), atol=1e-5)
    assert (attn >= 0).all()


def test_uniform_mode_uses_the_same_probe_context_without_selection():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    _, _, attn = m(x, cond, probes, mode="uniform")
    assert attn is None
    dr_a, dd_a, _ = m(x, cond, probes, mode="uniform")
    dr_b, dd_b, _ = m(x, cond, probes + 1.0, mode="uniform")
    assert not torch.allclose(dr_a, dr_b, atol=1e-7)
    assert not torch.allclose(dd_a, dd_b, atol=1e-7)


def test_probe_mask_sets_attention_mass_to_zero():
    x, cond, probes = _batch(t=64, l=4)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[:, 1] = True
    _, _, attn = m(x, cond, probes, mode="attn", probe_mask=mask)
    n = _n_tok(64, 32, 4)
    assert torch.allclose(attn[..., 1], torch.zeros(2, n), atol=1e-6)
    assert torch.allclose(attn.sum(-1), torch.ones(2, n), atol=1e-5)


def test_masking_every_probe_is_rejected():
    x, cond, probes = _batch(t=64, l=4)
    m = ProgressTransformer(tokens=32, patch=4)
    mask = torch.ones(2, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="every probe"):
        m(x, cond, probes, mode="attn", probe_mask=mask)


def test_positional_embedding_makes_bin_order_matter():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    dr_a, dd_a, _ = m(x, cond, probes, mode="off")
    dr_b, dd_b, _ = m(x.flip(-1), cond, probes, mode="off")
    assert not torch.allclose(dr_a, dr_b, atol=1e-7)
    assert not torch.allclose(dd_a, dd_b, atol=1e-7)


def test_gradients_reach_the_probe_encoder_through_attention():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    dr, dd, _ = m(x, cond, probes, mode="attn")
    loss = dr.square().mean() + dd.square().mean()
    loss.backward()
    assert m.probe_enc.c1.weight.grad is not None
    assert m.probe_enc.c1.weight.grad.abs().sum() > 0


def test_nan_inputs_stay_finite():
    x, cond, probes = _batch(t=64)
    x[0, 0, 0] = float("nan")
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    dr, dd, attn = m(x, cond, probes, mode="attn")
    assert torch.isfinite(dr).all() and torch.isfinite(dd).all()
    assert torch.isfinite(attn).all()


def test_unknown_mode_is_rejected():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    with pytest.raises(ValueError, match="unknown mode"):
        m(x, cond, probes, mode="bogus")


def test_param_budget():
    assert sum(p.numel() for p in ProgressTransformer().parameters()) <= 200_000


def test_uniform_mode_is_invariant_to_probe_order():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    dr_a, dd_a, _ = m(x, cond, probes, mode="uniform")
    dr_b, dd_b, _ = m(x, cond, probes.flip(1), mode="uniform")
    assert torch.allclose(dr_a, dr_b, atol=1e-6)
    assert torch.allclose(dd_a, dd_b, atol=1e-6)


def test_attn_mode_reacts_to_probe_content():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    _live(m)
    dr_a, dd_a, _ = m(x, cond, probes, mode="attn")
    dr_b, dd_b, _ = m(x, cond, probes + 1.0, mode="attn")
    assert not torch.allclose(dr_a, dr_b, atol=1e-7)
    assert not torch.allclose(dd_a, dd_b, atol=1e-7)


def test_output_head_can_move_the_prediction_alone():
    x, cond, _ = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    torch.nn.init.normal_(m.out.weight, std=0.2)
    dr, dd, _ = m(x, cond, mode="off")
    assert dr.abs().max() > 0
    assert dd.abs().max() > 0


def test_local_window_ignores_bins_outside_the_window():
    x, cond, _ = _batch(t=32)
    m = ProgressTransformer(tokens=8, patch=4, n_layers=1, window=1)
    _live(m)
    center = 16
    x_far = x.clone()
    # Bin 8 reaches the stem features around bin 16 only through attention:
    # it lands in token 2, while bin 16 decodes from token 4.
    x_far[:, :, 8] += 5.0
    dr_a, _, _ = m(x, cond, mode="off")
    dr_b, _, _ = m(x_far, cond, mode="off")
    assert torch.allclose(dr_a[:, :, center], dr_b[:, :, center], atol=1e-6)


def test_global_attention_sees_the_far_bin():
    x, cond, _ = _batch(t=32)
    m = ProgressTransformer(tokens=8, patch=4, n_layers=1, window=0)
    _live(m)
    center = 16
    x_far = x.clone()
    x_far[:, :, 8] += 5.0
    dr_a, _, _ = m(x, cond, mode="off")
    dr_b, _, _ = m(x_far, cond, mode="off")
    assert not torch.allclose(dr_a[:, :, center], dr_b[:, :, center], atol=1e-6)
