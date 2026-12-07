"""Held-out metrics shared by the trainers (Task 7 / plan 6)."""

from __future__ import annotations

import numpy as np
import torch

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.models.baselines import Pred
from perf_pred.training.losses import demo_loss

_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]


def _pred_from_series(ps) -> Pred:
    return Pred(rates=ps.rates[_IDX].copy(), durations=ps.durations.copy())


def metrics(pred: Pred, gt: Pred, weight: np.ndarray) -> dict:
    w = torch.as_tensor(weight, dtype=torch.float32)
    r_hat = torch.tensor(pred.rates, dtype=torch.float32)
    r = torch.tensor(gt.rates, dtype=torch.float32)
    d_hat = torch.tensor(pred.durations, dtype=torch.float32)
    d = torch.tensor(gt.durations, dtype=torch.float32)
    rmse = torch.sqrt(
        (((torch.log1p(r_hat) - torch.log1p(r)) ** 2) * w).sum() / w.sum().clamp_min(1)
    )
    c_hat, c = r_hat * d_hat * w, r * d * w
    tot = (torch.log(c_hat.sum(-1) + 1e-6) - torch.log(c.sum(-1) + 1e-6)).abs().mean()
    dw = (w.max(dim=0).values > 0).float()
    dlog = torch.sqrt(
        (((torch.log(d_hat) - torch.log(d)) ** 2) * dw).sum() / dw.sum().clamp_min(1)
    )
    runtime = (
        torch.log((d_hat * dw).sum() + 1e-9) - torch.log((d * dw).sum() + 1e-9)
    ).abs()
    _, _, shape = demo_loss(
        torch.log1p(r_hat), torch.log(d_hat), r, d, lam=0.0, weight=w
    )
    return {
        "log1p_rmse": float(rmse),
        "total_count_logratio": float(tot),
        "duration_log_rmse": float(dlog),
        "runtime_logratio": float(runtime),
        "shape_kl": float(shape),
    }
