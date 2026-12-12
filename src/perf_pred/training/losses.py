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

    per_bin = F.huber_loss(
        pred_rates_log1p, torch.log1p(gt_rates), reduction="none", delta=HUBER_DELTA
    )
    mag_bin = (per_bin * w).sum() / w.sum().clamp_min(1)
    tot_hat = torch.log(rhw.sum(dim=-1) + EPS)
    tot_gt = torch.log(rw.sum(dim=-1) + EPS)
    mag_tot = ((tot_hat - tot_gt) ** 2).mean()
    mag = mag_bin + mag_tot

    p = (rw + EPS) / (rw.sum(dim=-1, keepdim=True) + EPS * rw.shape[-1])
    p_hat = (rhw + EPS) / (rhw.sum(dim=-1, keepdim=True) + EPS * rhw.shape[-1])
    shape = (p * (p.log() - p_hat.log())).sum(dim=-1).mean()

    return mag + lam * shape, mag, shape
