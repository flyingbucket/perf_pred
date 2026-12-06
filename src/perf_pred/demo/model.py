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


class MicroEncoder(nn.Module):
    """(B, M, 7, T_m) micro progress series -> (B, 32) dynamic condition.
    Zero input yields zero output, so the no-aux control is exact."""

    def __init__(self, channels: int = 7, emb: int = 32):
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


class Ranker(nn.Module):
    """Source-program signature -> soft weights over the probe library L.

    Hard top-k is for reporting only; training uses the soft distribution so
    gradients reach the signature encoder and the probe mix.
    """

    def __init__(self, sig_dim: int = 16, n_probes: int = 16, hidden: int = 32, temperature: float = 1.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sig_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_probes))
        self.temperature = temperature

    def forward(self, sig: torch.Tensor) -> torch.Tensor:
        logits = self.net(sig) / self.temperature
        return torch.softmax(logits, dim=-1)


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

    def __init__(self, cond_dim: int = 40, T: int = 128, micro_emb: int = 32):
        super().__init__()
        self.micro_enc = MicroEncoder(emb=micro_emb)
        self.trunk = nn.Sequential(nn.Linear(cond_dim + micro_emb, 64), nn.ReLU())
        self.c1 = nn.Conv1d(8, 32, 7, padding=3)
        self.c2 = nn.Conv1d(32, 32, 7, padding=6, dilation=2)
        self.c3 = nn.Conv1d(32, 32, 7, padding=12, dilation=4)
        self.f1, self.f2, self.f3 = FiLM(cond_dim, 32), FiLM(cond_dim, 32), FiLM(cond_dim, 32)
        self.rate_head = nn.Conv1d(32, 6, 1)
        self.dur_head = nn.Conv1d(32, 1, 1)
        for head in (self.rate_head, self.dur_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def embed_probes(self, probe_series: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """(B, L, 7, T_m) probe series and (B, L) weights -> (B, 32)."""
        if probe_series.numel() == 0 or probe_series.shape[1] == 0:
            return torch.zeros(probe_series.shape[0], 32, device=probe_series.device)
        b, l, c, t = probe_series.shape
        z = self.micro_enc(probe_series.reshape(b * l, 1, c, t)).reshape(b, l, -1)
        return (z * weights.unsqueeze(-1)).sum(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        micros: torch.Tensor | None = None,
        probe_series: torch.Tensor | None = None,
        probe_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if probe_series is not None and probe_weights is not None:
            emb = self.embed_probes(probe_series, probe_weights)
        else:
            if micros is None:
                micros = torch.zeros(x.shape[0], 0, 7, 32, device=x.device)
            emb = self.micro_enc(micros)
        cond = torch.cat([cond, emb], dim=-1)
        h = self.trunk(cond)
        z = self.f1(self.c1(x), h)
        z = self.f2(self.c2(z), h) + z
        z = self.f3(self.c3(z), h) + z
        return self.rate_head(z), self.dur_head(z).squeeze(1)
