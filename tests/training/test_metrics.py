"""Held-out metrics without coverage weights: every channel and element counts."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from perf_pred.models.baselines import Pred
from perf_pred.training.losses import demo_loss
from perf_pred.training.metrics import metrics


def _pred(rates) -> Pred:
    return Pred(rates=np.asarray(rates, dtype=np.float64))


def test_metrics_has_no_weight():
    assert "weight" not in inspect.signature(metrics).parameters


def test_perfect_prediction_scores_zero():
    gt = _pred([[1.0, 2.0, 3.0], [0.5, 0.25, 0.125]])
    got = metrics(gt, gt)
    assert got["log1p_rmse"] == 0.0
    assert got["total_rate_logratio"] == 0.0
    assert abs(got["shape_kl"]) < 1e-6


def test_log1p_rmse_is_the_mean_over_every_element():
    pred = _pred([[1.0, 4.0], [2.0, 8.0]])
    gt = _pred([[2.0, 2.0], [2.0, 4.0]])
    p = torch.log1p(torch.tensor(pred.rates))
    g = torch.log1p(torch.tensor(gt.rates))
    expected = float(torch.sqrt(((p - g) ** 2).mean()))
    assert metrics(pred, gt)["log1p_rmse"] == pytest.approx(expected)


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


def test_metrics_scores_every_channel():
    pred = _pred([[1.0], [100.0]])
    gt = _pred([[1.0], [1.0]])
    p = torch.log1p(torch.tensor(pred.rates))
    g = torch.log1p(torch.tensor(gt.rates))
    expected = float(torch.sqrt(((p - g) ** 2).mean()))
    assert metrics(pred, gt)["log1p_rmse"] == pytest.approx(expected)
    assert expected > 0
