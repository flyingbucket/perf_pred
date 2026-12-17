"""Per-pair sufficient statistics for channel-balanced reconstruction metrics."""

import math

import torch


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
