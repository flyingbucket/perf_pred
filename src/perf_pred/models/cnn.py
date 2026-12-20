"""FiLM-conditioned 1D CNN and its optional probe ranker.

Residual parameterization: the network predicts deltas over the source
series, so zero initialization reproduces the identity baseline and the
target magnitude scale never has to be learned from scratch.
"""

from __future__ import annotations

import math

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


class RankerEncoder(nn.Module):
    """Source series (B, C, T) -> tokens (B, T, emb)."""

    def __init__(self, channels: int, emb: int = 32):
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

    def __init__(self, channels: int, emb: int = 32):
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
        n_probes: int,
        channels: int,
        emb: int = 32,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.src_enc = RankerEncoder(channels=channels, emb=emb)
        self.probe_enc = ProbeTokenEncoder(channels=channels, emb=emb)
        self.q = nn.Linear(emb, emb)
        self.k = nn.Linear(emb, emb)
        self.v = nn.Linear(emb, emb)
        self.score = nn.Sequential(nn.Linear(emb, emb), nn.ReLU(), nn.Linear(emb, 1))
        output = self.score[-1]
        assert isinstance(output, nn.Linear)
        nn.init.zeros_(output.weight)
        if output.bias is not None:
            nn.init.zeros_(output.bias)
        self.n_probes = n_probes
        self.temperature = temperature

    def forward(
        self, x: torch.Tensor, probes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` (B,C,T), ``probes`` (B,L,C,Tm) -> weights (B,L), attn (B,L,T)."""
        b, l, c, t = probes.shape
        if l != self.n_probes:
            raise ValueError(f"probe bank has {l} rows, ranker expects {self.n_probes}")
        src = self.src_enc(x)  # (B, T, emb)
        probe_tok = self.probe_enc(probes.reshape(b * l, c, t)).reshape(b, l, -1)
        q = self.q(probe_tok)  # (B, L, emb)
        k = self.k(src)  # (B, T, emb)
        v = self.v(src)  # (B, T, emb)
        attn = torch.softmax(
            q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1
        )  # (B, L, T)
        ctx = attn @ v  # (B, L, emb)
        logits = self.score(ctx).squeeze(-1) / self.temperature
        return torch.softmax(logits, dim=-1), attn
