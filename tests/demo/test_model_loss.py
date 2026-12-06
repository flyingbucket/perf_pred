"""Task 6 tests: FiLM CNN shapes/budget and magnitude+shape loss pinning."""
import numpy as np
import torch

from perf_pred.demo.losses import demo_loss
from perf_pred.demo.model import ProgressCNN


def gt_fixture():
    rng = np.random.default_rng(0)
    r = torch.tensor(rng.uniform(1, 10, (6, 128)), dtype=torch.float32)
    d = torch.full((128,), 1.5)
    return r, d


def gt_fixture_with_zeros():
    r, d = gt_fixture()
    r[0, :10] = 0.0
    r[3, 50:60] = 0.0
    return r, d


def test_output_shapes_and_nonneg():
    m = ProgressCNN()
    r, d = m(torch.randn(2, 8, 128), torch.randn(2, 40))
    assert r.shape == (2, 6, 128) and d.shape == (2, 128)
    assert (r >= 0).all() and (d > 0).all()


def test_param_budget():
    assert sum(p.numel() for p in ProgressCNN().parameters()) <= 50_000


def test_loss_penalizes_magnitude_with_identical_shape():
    gt_r, gt_d = gt_fixture()
    total, mag, shape = demo_loss(torch.log1p(2 * gt_r), torch.log(gt_d), gt_r, gt_d, lam=0.1)
    assert shape < 1e-3 and mag > 0.1


def test_loss_penalizes_shape_with_identical_magnitude():
    gt_r, gt_d = gt_fixture()
    shuffled = gt_r[:, torch.randperm(128)]
    total, mag, shape = demo_loss(torch.log1p(shuffled), torch.log(gt_d), gt_r, gt_d, lam=0.1)
    assert shape > 0.05


def test_zero_bins_finite():
    gt_r, gt_d = gt_fixture_with_zeros()
    total, _, _ = demo_loss(torch.log1p(gt_r), torch.log(gt_d), gt_r, gt_d, lam=0.1)
    assert torch.isfinite(total)


def test_weight_mask_ignores_masked_bins():
    gt_r, gt_d = gt_fixture()
    w = torch.ones(6, 128)
    w[2, 7] = 0.0
    bad = gt_r.clone()
    bad[2, 7] = 1e6
    good = gt_r.clone()
    l_bad, _, _ = demo_loss(torch.log1p(bad), torch.log(gt_d), gt_r, gt_d, lam=0.1, weight=w)
    l_good, _, _ = demo_loss(torch.log1p(good), torch.log(gt_d), gt_r, gt_d, lam=0.1, weight=w)
    assert torch.allclose(l_bad, l_good)
