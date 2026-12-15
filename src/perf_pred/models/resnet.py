"""Length-preserving 1D ResNet with static and local probe conditioning."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from perf_pred.models.cnn import FiLM
from perf_pred.models.static import STATIC_NORMED_DIM, StaticNorm
from perf_pred.models.transformer import CrossAttention, ProbeEncoder

WIDTH = 32


class LocalProbeRanker(nn.Module):
    """Each program feature queries aligned source/target probe pairs."""

    def __init__(self, channels: int):
        super().__init__()
        self.encoder = ProbeEncoder(channels, hidden=WIDTH, d_model=WIDTH)
        self.pair_proj = nn.Linear(3 * WIDTH, WIDTH)
        self.attention = CrossAttention(WIDTH, n_heads=4, dropout=0.0)

    def forward(
        self, program: Tensor, src: Tensor, dst: Tensor, *, uniform: bool
    ) -> tuple[Tensor, Tensor | None]:
        src_token = self.encoder(torch.nan_to_num(src))
        dst_token = self.encoder(torch.nan_to_num(dst))
        pairs = self.pair_proj(
            torch.cat([src_token, dst_token, dst_token - src_token], dim=-1)
        )
        context, weights = self.attention(program.transpose(1, 2), pairs, uniform=uniform)
        return context.transpose(1, 2), weights


class ResidualBlock(nn.Module):
    def __init__(self, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * dilation, dilation=dilation)
        self.film1 = FiLM(STATIC_NORMED_DIM, WIDTH)
        self.film2 = FiLM(STATIC_NORMED_DIM, WIDTH)

    def forward(self, x: Tensor, static: Tensor, probe: Tensor | None) -> Tensor:
        z = self.film1(self.conv1(x), static)
        if probe is not None:
            z = z + probe
        z = self.film2(self.conv2(F.relu(z)), static)
        return x + z


class ProgressResNet(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.static_norm = StaticNorm()
        self.static_proj = nn.Sequential(nn.Linear(STATIC_NORMED_DIM, 64), nn.ReLU())
        self.stem = nn.Conv1d(channels, WIDTH, 5, padding=2)
        self.blocks = nn.ModuleList(ResidualBlock(d) for d in (1, 2, 4))
        self.rate_head = nn.Conv1d(WIDTH, channels, 1)
        nn.init.zeros_(self.rate_head.weight)
        nn.init.zeros_(self.rate_head.bias)

    def forward(
        self,
        x: Tensor,
        src_static: Tensor,
        dst_static: Tensor,
        src_probe: Tensor,
        dst_probe: Tensor,
        *,
        ranker: LocalProbeRanker | None,
        uniform: bool,
    ) -> tuple[Tensor, Tensor | None]:
        static = self.static_proj(self.static_norm(src_static, dst_static))
        z = self.stem(torch.nan_to_num(x))
        probe, weights = None, None
        if ranker is not None and src_probe.shape[1] and dst_probe.shape[1]:
            if src_probe.shape[1] != dst_probe.shape[1]:
                raise ValueError("ResNet probe conditioning requires aligned probe banks")
            probe, weights = ranker(z, src_probe, dst_probe, uniform=uniform)
        for block in self.blocks:
            z = block(z, static, probe)
        return self.rate_head(z), weights
