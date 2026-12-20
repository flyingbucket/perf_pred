"""Single-pair rate metrics and sufficient statistics for pooled reports."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from perf_pred.models.baselines import Pred

# Fraction of probability mass assigned to a uniform distribution for finite KL.
KL_UNIFORM_MASS = 1e-6


def _time_distribution(weights: Tensor) -> Tensor:
    total = weights.sum(dim=-1, keepdim=True)
    active = total > 0
    probability = weights / torch.where(active, total, 1.0)
    return torch.where(active, probability, 1.0 / weights.size(-1))


def _kl_distribution(weights: Tensor) -> Tensor:
    return (1.0 - KL_UNIFORM_MASS) * _time_distribution(weights) + (
        KL_UNIFORM_MASS / weights.size(-1)
    )


def rate_errors(pred_log1p: Tensor, gt_rates: Tensor) -> tuple[Tensor, Tensor]:
    """Per-channel total errors and shape KL without materializing exp(pred)."""
    clipped = pred_log1p.clamp_min(0)
    # expm1(x) = exp(x) * (1 - exp(-x)); shift the sum by its maximum.
    shift = clipped.amax(dim=-1, keepdim=True).detach()
    fraction = -torch.expm1(-clipped)
    shifted_rates = torch.exp(clipped - shift) * fraction
    mass = torch.exp(-shift) + shifted_rates.sum(dim=-1, keepdim=True)
    log_total = (shift + mass.log()).squeeze(-1)
    err = (log_total - torch.log1p(gt_rates.sum(-1))).abs()
    # A common factor exp(-shift) cancels when normalizing each prediction.
    q = _kl_distribution(shifted_rates)
    p = _kl_distribution(gt_rates)
    shape = (p * (p.log() - q.log())).sum(dim=-1)
    return err, shape


def _pair_scores(pred_log1p: Tensor, gt_rates: Tensor) -> dict[str, Tensor]:
    pred_log1p = pred_log1p.clamp_min(0)
    err = pred_log1p - torch.log1p(gt_rates)
    total, shape = rate_errors(pred_log1p, gt_rates)
    return {
        "log1p_rmse": err.pow(2).mean(dim=(-2, -1)).sqrt(),
        "log1p_rmse_per_ch": err.pow(2).mean(dim=-1).sqrt().mean(dim=-1),
        "total_rate_logratio": total.mean(dim=-1),
        "shape_kl": shape.mean(dim=-1),
    }


def scores_from_log1p(pred_log1p: Tensor, gt_rates: Tensor) -> dict[str, float]:
    return {
        name: float(value) for name, value in _pair_scores(pred_log1p, gt_rates).items()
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


def nrmse_terms(pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Time-axis RMSE and target RMS per pair and channel, in linear rate units."""
    return (pred - target).square().mean(-1).sqrt(), target.square().mean(-1).sqrt()


def _channel_terms(pred, target):
    pred, target = pred.double(), target.double()
    a, b = pred.mean(-1), target.mean(-1)
    p, q = _time_distribution(pred), _time_distribution(target)
    distance = (p - q).cumsum(-1).abs()[..., :-1].sum(-1) / max(1, pred.size(-1) - 1)
    valid = (a > 0) & (b > 0)
    silent_target = b == 0
    ones = torch.ones_like(a)
    return {
        "macro_nrmse": nrmse_terms(pred, target),
        "amplitude_wape": ((a - b).abs(), b),
        "shape_w1": (distance * valid, valid),
        "one_silent_fraction": ((a == 0) ^ silent_target, ones),
        "silent_target_pred_mean": (a * silent_target, silent_target),
    }


def channel_rows(pred, target, channels):
    """Emit numerator/denominator so pooling never divides by a silent pair."""
    for metric, (num, den) in _channel_terms(pred, target).items():
        for channel, n, d in zip(channels, num.tolist(), den.tolist(), strict=True):
            yield {
                "metric": metric,
                "channel": channel,
                "numerator": float(n),
                "denominator": float(d),
                "value": n / d if d else math.nan,
            }


def batch_metric_totals(pred_log1p: Tensor, target: Tensor, *, all_metrics: bool):
    """Additive [numerator, denominator] per channel, or one column per scalar metric."""
    logged = pred_log1p.float()
    rates = logged.double().clamp_min(0).expm1()
    terms = (
        _channel_terms(rates, target)
        if all_metrics
        else {"macro_nrmse": nrmse_terms(rates, target.double())}
    )
    sums = {}
    for name, (num, den) in terms.items():
        parts = torch.stack((num, den)).double()
        finite_pair = parts.isfinite().all(dim=(0, 2))
        sums[name] = parts.masked_fill(~finite_pair[None, :, None], 0).sum(dim=1)
    if all_metrics:
        for name, values in _pair_scores(logged, target.float()).items():
            finite = values.isfinite()
            sums[name] = torch.stack(
                (values.masked_fill(~finite, 0).sum(dtype=torch.float64), finite.sum())
            ).reshape(2, 1)
    return sums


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
