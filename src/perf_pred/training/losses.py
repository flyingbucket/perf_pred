"""Magnitude + distribution-shape loss over per-instruction rates (Task 6).

L = L_mag + lam * L_shape. Normalized-histogram KL alone is magnitude-blind
and is never used by itself. See plans/2.minmal_demo.md step 5 for formulas.

Every bin holds the same number of retired instructions, so summing rates over
bins is proportional to the program's total event count and keeps the total
term meaningful without any wall time.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-6
HUBER_DELTA = 1.0


def demo_loss(
    pred_rates_log1p: torch.Tensor,
    gt_rates: torch.Tensor,
    lam: float,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r_hat = torch.expm1(pred_rates_log1p).clamp_min(0)
    w = torch.ones_like(gt_rates) if weight is None else weight
    rw, rhw = gt_rates * w, r_hat * w

    gt_log1p = torch.log1p(gt_rates).expand_as(pred_rates_log1p)
    per_bin = F.huber_loss(
        pred_rates_log1p, gt_log1p, reduction="none", delta=HUBER_DELTA
    )
    mag_bin = (per_bin * w).sum() / w.sum().clamp_min(1)
    # log1p, not log: a channel whose per-instruction level is ~1e-4 sums to
    # ~3e-3 over the bins, and a raw log ratio there would swamp the loss with
    # a ratio that no model can improve.
    tot_hat = torch.log1p(rhw.sum(dim=-1))
    tot_gt = torch.log1p(rw.sum(dim=-1))
    # Huber, not squared error: a channel with a tiny absolute level (dtlb misses
    # can be 1e-4 per instruction) would otherwise send 1/sum-sized gradients
    # through the whole trunk and dominate every other channel.
    err = (tot_hat - tot_gt).abs()
    mag_tot = torch.where(
        err < HUBER_DELTA,
        0.5 * err**2,
        HUBER_DELTA * (err - 0.5 * HUBER_DELTA),
    ).mean()
    mag = mag_bin + mag_tot

    p = (rw + EPS) / (rw.sum(dim=-1, keepdim=True) + EPS * rw.shape[-1])
    p_hat = (rhw + EPS) / (rhw.sum(dim=-1, keepdim=True) + EPS * rhw.shape[-1])
    shape = (p * (p.log() - p_hat.log())).sum(dim=-1).mean()

    return mag + lam * shape, mag, shape
