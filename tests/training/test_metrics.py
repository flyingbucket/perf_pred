"""Held-out metrics over per-instruction rates."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from perf_pred.evaluation.metrics import metrics, scores_from_log1p
from perf_pred.models.baselines import Pred
from perf_pred.training.runner import demo_loss


def _pred(rates) -> Pred:
    return Pred(rates=np.asarray(rates, dtype=np.float32))


def test_perfect_prediction_scores_zero():
    gt = _pred([[1.0, 2.0, 3.0], [0.5, 0.25, 0.125]])
    got = metrics(gt, gt)
    assert got["log1p_rmse"] == 0.0
    assert got["log1p_rmse_per_ch"] == 0.0
    assert got["total_rate_logratio"] == 0.0
    assert abs(got["shape_kl"]) < 1e-6


def test_log1p_rmse_is_the_mean_over_every_element():
    pred = _pred([[1.0, 4.0], [2.0, 8.0]])
    gt = _pred([[2.0, 2.0], [2.0, 4.0]])
    p = torch.log1p(torch.tensor(pred.rates))
    g = torch.log1p(torch.tensor(gt.rates))
    expected = float(torch.sqrt(((p - g) ** 2).mean()))
    assert metrics(pred, gt)["log1p_rmse"] == pytest.approx(expected)


def test_per_channel_rmse_averages_channel_rmse():
    pred = _pred([[1.0, 4.0], [2.0, 8.0]])
    gt = _pred([[2.0, 2.0], [2.0, 4.0]])
    err = torch.log1p(torch.tensor(pred.rates)) - torch.log1p(torch.tensor(gt.rates))
    expected = float(err.pow(2).mean(dim=-1).sqrt().mean())
    assert metrics(pred, gt)["log1p_rmse_per_ch"] == pytest.approx(expected)


def test_total_rate_logratio_is_the_mean_over_channels():
    pred = _pred([[2.0, 4.0], [3.0, 4.0]])
    gt = _pred([[1.0, 2.0], [3.0, 4.0]])
    expected = float(
        (
            torch.log1p(torch.tensor(pred.rates).sum(-1))
            - torch.log1p(torch.tensor(gt.rates).sum(-1))
        )
        .abs()
        .mean()
    )
    assert metrics(pred, gt)["total_rate_logratio"] == pytest.approx(expected)


def test_shape_kl_matches_demo_loss_without_weights():
    pred = _pred([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    gt = _pred([[2.0, 1.0, 4.0], [1.0, 3.0, 2.0]])
    _, _, shape = demo_loss(
        torch.log1p(torch.tensor(pred.rates)), torch.tensor(gt.rates), lam=0.0
    )
    assert metrics(pred, gt)["shape_kl"] == pytest.approx(float(shape))


def test_loss_penalizes_magnitude_with_identical_shape():
    rng = np.random.default_rng(0)
    gt = torch.tensor(rng.uniform(1, 10, (6, 32)), dtype=torch.float32)
    _, mag, shape = demo_loss(torch.log1p(2 * gt), gt, lam=0.1)
    assert shape < 1e-3 and mag > 0.1


def test_loss_penalizes_shape_with_identical_magnitude():
    rng = np.random.default_rng(0)
    gt = torch.tensor(rng.uniform(1, 10, (6, 32)), dtype=torch.float32)
    shuffled = gt[:, torch.randperm(32)]
    _, _, shape = demo_loss(torch.log1p(shuffled), gt, lam=0.1)
    assert shape > 0.05


def test_zero_bins_stay_finite():
    gt = torch.rand(6, 32)
    gt[0, :4] = 0.0
    total, _, _ = demo_loss(torch.log1p(gt), gt, lam=0.1)
    assert torch.isfinite(total)


def test_large_logged_predictions_keep_loss_gradients_and_metrics_finite():
    pred = torch.tensor([[0.0, 90.0, 1_100.0]], requires_grad=True)
    target = torch.tensor([[0.0, 10.0, 10.0]])
    loss, _, _ = demo_loss(pred, target, lam=0.1)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    scored = scores_from_log1p(pred.detach(), target)
    assert all(np.isfinite(value) for value in scored.values())
    assert scored["total_rate_logratio"] == pytest.approx(1100 - np.log1p(20))
