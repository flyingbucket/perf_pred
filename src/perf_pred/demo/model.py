"""FiLM-conditioned 1D CNN over the progress axis (Task 6).

Residual parameterization: the network predicts deltas over the source
series, so zero initialization reproduces the identity baseline and the
target magnitude scale never has to be learned from scratch.
"""
from __future__ import annotations

import torch
from torch import nn

from perf_pred.demo.prep import CHANNELS, TARGET_CHANNELS

_TARGET_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]
_DUR_ROW = len(CHANNELS)


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.head = nn.Linear(64, 2 * channels)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.head(h).chunk(2, dim=-1)
        return x * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


def reconstruct(x: torch.Tensor, delta_rates: torch.Tensor, delta_dur: torch.Tensor):
    """Source log1p rates (TARGET order) + delta, source log duration + delta."""
    return x[:, _TARGET_IDX, :] + delta_rates, x[:, _DUR_ROW, :] + delta_dur


class ProgressCNN(nn.Module):
    """Input (B, 8, T): 7 log1p rate rows + log duration row.
    Output (B, 6, T) log1p rate deltas in TARGET_CHANNELS order, (B, T) log
    duration deltas. Use reconstruct() to obtain absolute predictions."""

    def __init__(self, cond_dim: int = 40, T: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(cond_dim, 64), nn.ReLU())
        self.c1 = nn.Conv1d(8, 32, 7, padding=3)
        self.c2 = nn.Conv1d(32, 32, 7, padding=6, dilation=2)
        self.c3 = nn.Conv1d(32, 32, 7, padding=12, dilation=4)
        self.f1, self.f2, self.f3 = FiLM(cond_dim, 32), FiLM(cond_dim, 32), FiLM(cond_dim, 32)
        self.rate_head = nn.Conv1d(32, 6, 1)
        self.dur_head = nn.Conv1d(32, 1, 1)
        for head in (self.rate_head, self.dur_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(cond)
        z = self.f1(self.c1(x), h)
        z = self.f2(self.c2(z), h) + z
        z = self.f3(self.c3(z), h) + z
        return self.rate_head(z), self.dur_head(z).squeeze(1)
