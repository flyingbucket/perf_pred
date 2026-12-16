"""FiLM-conditioned 1D CNN over the progress axis (Task 6).

Residual parameterization: the network predicts deltas over the source
series, so zero initialization reproduces the identity baseline and the
target magnitude scale never has to be learned from scratch.
"""

from __future__ import annotations

import torch
from torch import nn

from perf_pred.models.static import STATIC_NORMED_DIM, StaticNorm


class MicroEncoder(nn.Module):
    """(B, M, C, T_m) micro progress series -> (B, 32) dynamic condition.
    Zero input yields zero output, so the no-aux control is exact."""

    def __init__(self, channels: int, emb: int = 32):
        super().__init__()
        self.c1 = nn.Conv1d(channels, 16, 3, padding=1)
        self.c2 = nn.Conv1d(16, 16, 3, padding=1)
        self.proj = nn.Linear(16, emb)

    def forward(self, micros: torch.Tensor) -> torch.Tensor:
        if micros.numel() == 0 or micros.shape[1] == 0:
            return torch.zeros(micros.shape[0], 32, device=micros.device)
        b, m, c, t = micros.shape
        z = micros.reshape(b * m, c, t)
        z = torch.relu(self.c1(z))
        z = torch.relu(self.c2(z)).mean(dim=-1)
        z = self.proj(z).reshape(b, m, -1)
        out = z.mean(dim=1)
        return out * (micros.abs().sum(dim=(1, 2, 3)) > 0).float().unsqueeze(-1)


class FiLM(nn.Module):
    def __init__(self, static_dim: int, channels: int):
        super().__init__()
        self.head = nn.Linear(64, 2 * channels)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.head(h).chunk(2, dim=-1)
        return x * (1 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


def reconstruct(x: torch.Tensor, delta_rates: torch.Tensor):
    """Source log1p rates plus the predicted delta, one row per channel."""
    return x + delta_rates


class ProgressCNN(nn.Module):
    """Input (B, C, T) log1p per-instruction rates.
    Output (B, C, T) log1p rate deltas over every channel.  Use
    reconstruct() to obtain absolute predictions."""

    def __init__(
        self,
        channels: int,
        static_dim: int = STATIC_NORMED_DIM,
        micro_emb: int = 32,
    ):
        super().__init__()
        self.static_norm = StaticNorm()
        self.micro_enc = MicroEncoder(channels=channels, emb=micro_emb)
        self.trunk = nn.Sequential(nn.Linear(static_dim + micro_emb, 64), nn.ReLU())
        self.c1 = nn.Conv1d(channels, 32, 7, padding=3)
        self.c2 = nn.Conv1d(32, 32, 7, padding=6, dilation=2)
        self.c3 = nn.Conv1d(32, 32, 7, padding=12, dilation=4)
        self.f1, self.f2, self.f3 = (
            FiLM(static_dim, 32),
            FiLM(static_dim, 32),
            FiLM(static_dim, 32),
        )
        self.rate_head = nn.Conv1d(32, channels, 1)
        nn.init.zeros_(self.rate_head.weight)
        if self.rate_head.bias is not None:
            nn.init.zeros_(self.rate_head.bias)

    def embed_probes(
        self, probe_series: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """(B, L, C, T_m) probe series and (B, L) weights -> (B, 32)."""
        if probe_series.numel() == 0 or probe_series.shape[1] == 0:
            return torch.zeros(probe_series.shape[0], 32, device=probe_series.device)
        b, l, c, t = probe_series.shape
        z = self.micro_enc(probe_series.reshape(b * l, 1, c, t)).reshape(b, l, -1)
        return (z * weights.unsqueeze(-1)).sum(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        src_static: torch.Tensor,
        dst_static: torch.Tensor,
        probe_series: torch.Tensor | None = None,
        probe_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.static_norm(src_static, dst_static)
        x = torch.nan_to_num(x)
        if probe_series is not None and probe_weights is not None:
            emb = self.embed_probes(probe_series, probe_weights)
        else:
            emb = torch.zeros(x.shape[0], 32, device=x.device)
        cond = torch.cat([cond, emb], dim=-1)
        h = self.trunk(cond)
        z = self.f1(self.c1(x), h)
        z = self.f2(self.c2(z), h) + z
        z = self.f3(self.c3(z), h) + z
        return self.rate_head(z)
