"""Probe-rank model: source series -> soft weights over the probe library.

The ranker has its own encoder.  The translator's encoder learns how the
target series changes shape; the ranker's encoder learns which probe can
explain the source program.  Sharing them would let the translation loss
wash out the probe signal.

Probes act as queries, source tokens as keys and values, so the two time
axes (``T=128`` source bins, ``T_m=32`` probe bins) meet without padding.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from perf_pred.data.channels import CANONICAL


class RankerEncoder(nn.Module):
    """Source series (B, C, T) -> tokens (B, T, emb)."""

    def __init__(self, channels: int = len(CANONICAL), emb: int = 32):
        super().__init__()
        self.c1 = nn.Conv1d(channels, emb, 7, padding=3)
        self.c2 = nn.Conv1d(emb, emb, 7, padding=6, dilation=2)
        self.c3 = nn.Conv1d(emb, emb, 7, padding=12, dilation=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.c1(torch.nan_to_num(x)))
        z = torch.relu(self.c2(z))
        z = torch.relu(self.c3(z))
        return z.transpose(1, 2)


class ProbeTokenEncoder(nn.Module):
    """Probe bank (L, C, T_m) -> one token per probe (L, emb)."""

    def __init__(self, channels: int = len(CANONICAL), emb: int = 32):
        super().__init__()
        self.c1 = nn.Conv1d(channels, 16, 3, padding=1)
        self.c2 = nn.Conv1d(16, 16, 3, padding=1)
        self.proj = nn.Linear(16, emb)

    def forward(self, probes: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.c1(probes))
        z = torch.relu(self.c2(z)).mean(dim=-1)
        return self.proj(z)


class Ranker(nn.Module):
    """Source series + probe bank -> soft weights over the probe library.

    The score head is zero-initialized, so a fresh ranker is exactly the
    uniform mixture.  Encoder gradients appear once the head has moved.

    Hard top-k is for reporting only; training uses the soft distribution so
    gradients reach both encoders.
    """

    def __init__(
        self,
        n_probes: int = 16,
        emb: int = 32,
        temperature: float = 1.0,
        channels: int = len(CANONICAL),
    ):
        super().__init__()
        self.src_enc = RankerEncoder(channels=channels, emb=emb)
        self.probe_enc = ProbeTokenEncoder(channels=channels, emb=emb)
        self.q = nn.Linear(emb, emb)
        self.k = nn.Linear(emb, emb)
        self.v = nn.Linear(emb, emb)
        self.score = nn.Sequential(nn.Linear(emb, emb), nn.ReLU(), nn.Linear(emb, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        self.n_probes = n_probes
        self.temperature = temperature

    def forward(
        self, x: torch.Tensor, probes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` (B,8,T), ``probes`` (L,7,Tm) -> weights (B,L), attn (B,L,T)."""
        if probes.shape[0] != self.n_probes:
            raise ValueError(
                f"probe bank has {probes.shape[0]} rows, ranker expects {self.n_probes}"
            )
        src = self.src_enc(x)  # (B, T, emb)
        probe_tok = self.probe_enc(probes)  # (L, emb)
        q = self.q(probe_tok).unsqueeze(0)  # (1, L, emb)
        k = self.k(src)  # (B, T, emb)
        v = self.v(src)  # (B, T, emb)
        attn = torch.softmax(
            q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1
        )  # (B, L, T)
        ctx = attn @ v  # (B, L, emb)
        logits = self.score(ctx).squeeze(-1) / self.temperature
        return torch.softmax(logits, dim=-1), attn
