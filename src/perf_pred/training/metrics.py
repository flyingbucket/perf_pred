"""Held-out metrics shared by the trainers (Task 7 / plan 6).

All metrics are per instruction.  There is no wall time anywhere in the data,
so duration and runtime ratios are gone; what remains scores the shape and the
absolute per-instruction rate level.
"""

from __future__ import annotations

import numpy as np
import torch

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.models.baselines import Pred
from perf_pred.training.losses import demo_loss

_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]


def _pred_from_series(ps) -> Pred:
    return Pred(rates=ps.rates[_IDX].copy())


def metrics(pred: Pred, gt: Pred, weight: np.ndarray) -> dict:
    w = torch.as_tensor(weight, dtype=torch.float32)
    r_hat = torch.tensor(pred.rates, dtype=torch.float32)
    r = torch.tensor(gt.rates, dtype=torch.float32)
    rmse = torch.sqrt(
        (((torch.log1p(r_hat) - torch.log1p(r)) ** 2) * w).sum() / w.sum().clamp_min(1)
    )
    # log1p of the totals: the same scale as log1p_rmse, and bounded for the
    # tiny-rate channels (dtlb misses are ~1e-4 per instruction).
    tot = (
        torch.log1p((r_hat * w).sum(-1)) - torch.log1p((r * w).sum(-1))
    ).abs().mean()
    _, _, shape = demo_loss(torch.log1p(r_hat), r, lam=0.0, weight=w)
    return {
        "log1p_rmse": float(rmse),
        "total_rate_logratio": float(tot),
        "shape_kl": float(shape),
    }
