"""Single-pair rate metrics and sufficient statistics for pooled reports."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from perf_pred.models.baselines import Pred

EPS = 1e-6


def rate_errors(pred_log1p: Tensor, gt_rates: Tensor) -> tuple[Tensor, Tensor]:
    """Per-channel total errors and shape KL without materializing exp(pred)."""
    clipped = pred_log1p.clamp_min(0)
    # expm1(x) = exp(x) * (1 - exp(-x)); shift the sum by its maximum.
    shift = clipped.amax(dim=-1, keepdim=True).detach()
    fraction = -torch.expm1(-clipped)
    mass = torch.exp(-shift) + (torch.exp(clipped - shift) * fraction).sum(
        dim=-1, keepdim=True
    )
    log_total = (shift + mass.log()).squeeze(-1)
    err = (log_total - torch.log1p(gt_rates.sum(-1))).abs()
    log_smoothed = clipped + (fraction + EPS * torch.exp(-clipped)).log()
    log_q = log_smoothed.log_softmax(dim=-1)
    p = gt_rates + EPS
    p = p / p.sum(dim=-1, keepdim=True)
    shape = (p * (p.log() - log_q)).sum(dim=-1)
    return err, shape


def scores_from_log1p(pred_log1p: Tensor, gt_rates: Tensor) -> dict[str, float]:
    pred_log1p = pred_log1p.clamp_min(0)
    err = pred_log1p - torch.log1p(gt_rates)
    total, shape = rate_errors(pred_log1p, gt_rates)
    return {
        "log1p_rmse": float(err.pow(2).mean().sqrt()),
        "log1p_rmse_per_ch": float(err.pow(2).mean(dim=-1).sqrt().mean()),
        "total_rate_logratio": float(total.mean()),
        "shape_kl": float(shape.mean()),
    }


def _scores_from_rates(pred: Tensor, target: Tensor) -> dict[str, float]:
    r_hat, r = pred.float(), target.float()
    scores = scores_from_log1p(torch.log1p(r_hat), r)
    scores["total_rate_logratio"] = float(
        (torch.log1p(r_hat.sum(-1)) - torch.log1p(r.sum(-1))).abs().mean()
    )
    return scores


def metrics(pred: Pred, gt: Pred) -> dict[str, float]:
    """Single-pair scores. Dataset reports pool channel numerators and references."""
    rates, target = torch.as_tensor(pred.rates), torch.as_tensor(gt.rates)
    scores = _scores_from_rates(rates, target)
    parts = {}
    for row in channel_rows(rates, target, range(len(gt.rates))):
        values = parts.setdefault(row["metric"], [])
        if row["denominator"]:
            values.append(row["value"])
    scores.update(
        {
            name: sum(values) / len(values) if values else float("nan")
            for name, values in parts.items()
        }
    )
    return scores


def channel_rows(pred, target, channels):
    """Emit numerator/denominator so pooling never divides by a silent pair."""
    pred, target = pred.double(), target.double()
    a, b = pred.mean(-1), target.mean(-1)
    p, q = (
        x / x.sum(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
        for x in (pred, target)
    )
    distance = (p - q).cumsum(-1).abs()[..., :-1].sum(-1) / max(1, pred.size(-1) - 1)
    valid = (a > 0) & (b > 0)
    silent_target = b == 0
    ones = torch.ones_like(a)
    terms = {
        "macro_nrmse": (
            (pred - target).square().mean(-1).sqrt(),
            target.square().mean(-1).sqrt(),
        ),
        "amplitude_wape": ((a - b).abs(), b),
        "shape_w1": (distance * valid, valid),
        "one_silent_fraction": ((a == 0) ^ silent_target, ones),
        "silent_target_pred_mean": (a * silent_target, silent_target),
    }
    for metric, (num, den) in terms.items():
        for channel, n, d in zip(channels, num.tolist(), den.tolist(), strict=True):
            yield {
                "metric": metric,
                "channel": channel,
                "numerator": float(n),
                "denominator": float(d),
                "value": n / d if d else math.nan,
            }


def _rows(scores, rates, target, channels):
    for name, value in scores.items():
        yield {"metric": name, "value": value}
    yield from channel_rows(rates, target, channels)


def rows_from_log1p(
    pred_log1p: Tensor, target: Tensor, channels: Sequence[str]
) -> Iterator[dict]:
    """Score a single model prediction in log1p space against target rates."""
    scores = scores_from_log1p(pred_log1p, target)
    rates = pred_log1p.double().clamp_min(0).expm1()
    yield from _rows(scores, rates, target, channels)


def rows_from_rates(
    pred: Tensor, target: Tensor, channels: Sequence[str]
) -> Iterator[dict]:
    """Score a single prediction and target supplied in linear rate space."""
    scores = _scores_from_rates(pred, target)
    yield from _rows(scores, pred, target, channels)
