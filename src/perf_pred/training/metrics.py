"""Held-out metrics shared by the trainers.

All metrics are per instruction.  There is no wall time anywhere in the data,
so duration and runtime ratios are gone; what remains scores the shape and the
absolute per-instruction rate level over every channel.  Series that missed a
channel are dropped while the machine is assembled, so no coverage weight is
needed.
"""

from __future__ import annotations

import torch

from perf_pred.models.baselines import Pred
from perf_pred.training.losses import demo_loss


def _pred_from_series(ps) -> Pred:
    return Pred(rates=ps.rates.copy())


def metrics(pred: Pred, gt: Pred) -> dict:
    r_hat = torch.tensor(pred.rates, dtype=torch.float32)
    r = torch.tensor(gt.rates, dtype=torch.float32)
    rmse = (torch.log1p(r_hat) - torch.log1p(r)).pow(2).mean().sqrt()
    # log1p of the totals: the same scale as log1p_rmse, and bounded for the
    # tiny-rate channels (dtlb misses are ~1e-4 per instruction).
    tot = (torch.log1p(r_hat.sum(-1)) - torch.log1p(r.sum(-1))).abs().mean()
    _, _, shape = demo_loss(torch.log1p(r_hat), r, lam=0.0, weight=None)
    return {
        "log1p_rmse": float(rmse),
        "total_rate_logratio": float(tot),
        "shape_kl": float(shape),
    }
