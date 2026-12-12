"""Translator shapes/budget and magnitude+shape loss pinning."""

import numpy as np
import torch

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.models.transformer import ProgressTransformer, reconstruct
from perf_pred.training.losses import demo_loss


def gt_fixture():
    rng = np.random.default_rng(0)
    return torch.tensor(rng.uniform(1, 10, (6, 128)), dtype=torch.float32)


def gt_fixture_with_zeros():
    r = gt_fixture()
    r[0, :10] = 0.0
    r[3, 50:60] = 0.0
    return r


def test_output_shapes_and_finite():
    m = ProgressTransformer()
    dr, _ = m(torch.randn(2, len(CHANNELS), 128), torch.randn(2, 40))
    assert dr.shape == (2, len(TARGET_CHANNELS), 128)
    assert torch.isfinite(dr).all()


def test_heads_zero_initialized_at_construction():
    m = ProgressTransformer()
    dr, _ = m(torch.randn(2, len(CHANNELS), 128), torch.randn(2, 40))
    assert torch.allclose(dr, torch.zeros_like(dr))


def test_zero_init_residual_equals_source():
    m = ProgressTransformer()
    x = torch.log1p(torch.rand(2, len(CHANNELS), 128) * 10)
    dr, _ = m(x, torch.randn(2, 40))
    pr = reconstruct(x, dr)
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    assert torch.allclose(pr, x[:, idx, :])


def test_param_budget():
    assert sum(p.numel() for p in ProgressTransformer().parameters()) <= 200_000


def test_forward_with_probes_shapes():
    m = ProgressTransformer()
    probes = torch.rand(2, 3, len(CHANNELS), 32)
    r, attn = m(torch.randn(2, len(CHANNELS), 128), torch.randn(2, 40), probes)
    assert r.shape == (2, len(TARGET_CHANNELS), 128)
    assert attn.shape == (2, 32, 3)


def test_loss_penalizes_magnitude_with_identical_shape():
    gt_r = gt_fixture()
    _, mag, shape = demo_loss(torch.log1p(2 * gt_r), gt_r, lam=0.1)
    assert shape < 1e-3 and mag > 0.1


def test_loss_penalizes_shape_with_identical_magnitude():
    gt_r = gt_fixture()
    shuffled = gt_r[:, torch.randperm(128)]
    _, _, shape = demo_loss(torch.log1p(shuffled), gt_r, lam=0.1)
    assert shape > 0.05


def test_zero_bins_finite():
    gt_r = gt_fixture_with_zeros()
    total, _, _ = demo_loss(torch.log1p(gt_r), gt_r, lam=0.1)
    assert torch.isfinite(total)


def test_weight_mask_ignores_masked_bins():
    gt_r = gt_fixture()
    w = torch.ones(6, 128)
    w[2, 7] = 0.0
    bad = gt_r.clone()
    bad[2, 7] = 1e6
    good = gt_r.clone()
    l_bad, _, _ = demo_loss(torch.log1p(bad), gt_r, lam=0.1, weight=w)
    l_good, _, _ = demo_loss(torch.log1p(good), gt_r, lam=0.1, weight=w)
    assert torch.allclose(l_bad, l_good)
