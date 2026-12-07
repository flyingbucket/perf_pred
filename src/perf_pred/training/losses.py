"""Magnitude + distribution-shape loss (Task 6).

L = L_mag + lam * L_shape. Normalized-histogram KL alone is magnitude-blind
and is never used by itself. See plans/2.minmal_demo.md step 5 for formulas.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-6
HUBER_DELTA = 1.0


def demo_loss(
    pred_rates_log1p: torch.Tensor,
    pred_dur_log: torch.Tensor,
    gt_rates: torch.Tensor,
    gt_dur: torch.Tensor,
    lam: float,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r_hat = torch.expm1(pred_rates_log1p).clamp_min(0)
    d_hat = torch.exp(pred_dur_log).unsqueeze(-2)
    c_hat = r_hat * d_hat
    c = gt_rates * gt_dur.unsqueeze(-2)
    w = torch.ones_like(c) if weight is None else weight
    cw, chw = c * w, c_hat * w

    per_bin = F.huber_loss(
        pred_rates_log1p, torch.log1p(gt_rates), reduction="none", delta=HUBER_DELTA
    )
    mag_bin = (per_bin * w).sum() / w.sum().clamp_min(1)
    tot_hat = torch.log(chw.sum(dim=-1) + EPS)
    tot_gt = torch.log(cw.sum(dim=-1) + EPS)
    mag_tot = ((tot_hat - tot_gt) ** 2).mean()
    mag = mag_bin + mag_tot

    p = (cw + EPS) / (cw.sum(dim=-1, keepdim=True) + EPS * cw.shape[-1])
    p_hat = (chw + EPS) / (chw.sum(dim=-1, keepdim=True) + EPS * chw.shape[-1])
    shape = (p * (p.log() - p_hat.log())).sum(dim=-1).mean()

    return mag + lam * shape, mag, shape
