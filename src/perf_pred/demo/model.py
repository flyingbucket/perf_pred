"""FiLM-conditioned 1D CNN over the progress axis (Task 6)."""
from __future__ import annotations

import torch
from torch import nn


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.head = nn.Linear(64, 2 * channels)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.head(h).chunk(2, dim=-1)
        return x * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


class ProgressCNN(nn.Module):
    """Input (B, 8, T): 7 log1p rate rows + log duration row.
    Output (B, 6, T) log1p rates in TARGET_CHANNELS order, (B, T) log durations."""

    def __init__(self, cond_dim: int = 40, T: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(cond_dim, 64), nn.ReLU())
        self.c1 = nn.Conv1d(8, 32, 7, padding=3)
        self.c2 = nn.Conv1d(32, 32, 7, padding=6, dilation=2)
        self.c3 = nn.Conv1d(32, 32, 7, padding=12, dilation=4)
        self.f1, self.f2, self.f3 = FiLM(cond_dim, 32), FiLM(cond_dim, 32), FiLM(cond_dim, 32)
        self.rate_head = nn.Conv1d(32, 6, 1)
        self.dur_head = nn.Conv1d(32, 1, 1)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(cond)
        z = self.f1(self.c1(x), h)
        z = self.f2(self.c2(z), h) + z
        z = self.f3(self.c3(z), h) + z
        rates = self.softplus(self.rate_head(z))
        dur = self.softplus(self.dur_head(z)).squeeze(1)
        return rates, dur
