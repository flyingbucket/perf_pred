"""Transformer translator over progress bins with probe cross-attention.

A shared convolutional stem extracts local shape features.  A shared patch
convolution turns groups of bins into tokens.  The token count is capped at
``tokens`` by resizing only when the series has more patches than that, so short
series are never upsampled and keep one token per patch.  Each bin is decoded
separately: it gathers its own token context, adds a within-token
relative-position feature plus the raw bin and stem features, and predicts
rate/duration deltas at full resolution.  Probe cross-attention lets the
translation loss decide which probe explains the source program.  There is no
separate ranker: the attention weights are a reportable by-product of the
translator.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from perf_pred.models.static import STATIC_NORMED_DIM, StaticNorm


def reconstruct(x: torch.Tensor, delta_rates: torch.Tensor):
    """Source log1p rates plus the predicted delta, one row per channel."""
    return x + delta_rates


class ProbeEncoder(nn.Module):
    """(B, L, C, T_m) probe series -> (B, L, d_model) probe tokens."""

    def __init__(self, channels: int, hidden: int = 32, d_model: int = 64):
        super().__init__()
        self.c1 = nn.Conv1d(channels, hidden, 3, padding=1)
        self.c2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.proj = nn.Linear(hidden, d_model)

    def forward(self, probes: torch.Tensor) -> torch.Tensor:
        b, l, c, t = probes.shape
        z = probes.reshape(b * l, c, t)
        z = torch.relu(self.c1(z))
        z = torch.relu(self.c2(z)).mean(dim=-1)
        return self.proj(z).reshape(b, l, -1)


class CrossAttention(nn.Module):
    """Bin tokens query a set of probe tokens.

    ``uniform=True`` keeps the same projections but replaces the softmax
    weights with ``1 / L``, which isolates probe selection from the rest of
    the probe path.  ``mask`` (B, L) marks probes to drop from the softmax.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        probes: torch.Tensor,
        mask: torch.Tensor | None = None,
        uniform: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t, d = x.shape
        l = probes.shape[1]
        q = self.q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(probes).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(probes).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        if uniform:
            ctx = v.mean(dim=2, keepdim=True).expand(-1, -1, t, -1)
            attn = None
        else:
            if mask is not None and bool(mask.all(dim=-1).any()):
                raise ValueError("every probe is masked for at least one sample")
            logits = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
            if mask is not None:
                logits = logits.masked_fill(mask[:, None, None, :], float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            attn = self.attn_drop(attn)
            ctx = attn @ v
        ctx = ctx.transpose(1, 2).reshape(b, t, d)
        weights = None if attn is None else attn.mean(dim=1)
        return self.out(ctx), weights


class Block(nn.Module):
    """Pre-LN self-attention, probe cross-attention, feed-forward."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.ln_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.ln_cross = nn.LayerNorm(d_model)
        self.cross = CrossAttention(d_model, n_heads, dropout)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        probes: torch.Tensor | None,
        mask: torch.Tensor | None = None,
        uniform: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.ln_self(x)
        x = x + self.drop(
            self.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)[0]
        )
        attn = None
        if probes is not None:
            ctx, attn = self.cross(self.ln_cross(x), probes, mask, uniform)
            x = x + self.drop(ctx)
        return x + self.drop(self.ff(self.ln_ff(x))), attn


def bin_layout(
    t: int, tokens: int, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each of ``t`` bins to a token index and a fractional position in it.

    ``tokens`` is the actual token count after the patch convolution, so the
    fractional position stays distinct whenever a token spans more than one
    bin and stays inside ``[0, 1)`` per token.
    """
    bins = torch.arange(t, device=device)
    idx = (bins * tokens) // t
    u = ((bins + 0.5) * tokens / t - idx).float()
    return idx, u


class ProgressTransformer(nn.Module):
    """Input (B, C, T) -> rate deltas plus probe attention.

    ``mode`` selects the probe path: ``off`` (none), ``uniform`` (fixed average
    probe context), or ``attn`` (learned cross-attention).  The output head is
    zero-initialized, so a fresh model reproduces the source series.
    """

    def __init__(
        self,
        channels: int,
        static_dim: int = STATIC_NORMED_DIM,
        tokens: int = 256,
        patch: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        stem_channels: int = 32,
        probe_hidden: int = 24,
        window: int = 31,
    ):
        super().__init__()
        self.channels = channels
        self.static_norm = StaticNorm()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, stem_channels, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(stem_channels, stem_channels, 5, padding=4, dilation=2),
            nn.GELU(),
        )
        self.patch = patch
        self.tokens = tokens
        self.patch_conv = nn.Conv1d(
            stem_channels, d_model, kernel_size=patch, stride=patch
        )
        self.pos = nn.Parameter(torch.randn(1, tokens, d_model) * 0.02)
        self.cond_proj = nn.Linear(static_dim, d_model)
        self.probe_enc = ProbeEncoder(
            channels=channels, hidden=probe_hidden, d_model=d_model
        )
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.rel_dim = 8
        self.rel = nn.Sequential(
            nn.Linear(1, self.rel_dim),
            nn.GELU(),
            nn.Linear(self.rel_dim, self.rel_dim),
        )
        self.out = nn.Linear(
            d_model + self.rel_dim + channels + stem_channels,
            channels,
        )
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.window = window
        self.drop = nn.Dropout(dropout)

    def _attention_mask(self, t: int, device: torch.device, dtype: torch.dtype):
        if self.window <= 0 or self.window >= t:
            return None
        idx = torch.arange(t, device=device)
        radius = self.window // 2
        allowed = (idx[:, None] - idx[None, :]).abs() <= radius
        mask = torch.zeros(t, t, device=device, dtype=dtype)
        return mask.masked_fill(~allowed, float("-inf"))

    def forward(
        self,
        x: torch.Tensor,
        src_static: torch.Tensor,
        dst_static: torch.Tensor,
        probe_series: torch.Tensor | None = None,
        mode: str = "attn",
        probe_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if mode not in ("off", "uniform", "attn"):
            raise ValueError(f"unknown mode: {mode}")
        x = torch.nan_to_num(x)
        cond = self.static_norm(src_static, dst_static)
        local = self.stem(x)
        raw = x.transpose(1, 2)
        patched = local
        if patched.shape[-1] < self.patch:
            patched = F.pad(patched, (0, self.patch - patched.shape[-1]))
        tokens = self.patch_conv(patched)
        n_tok = min(self.tokens, tokens.shape[-1])
        if tokens.shape[-1] != n_tok:
            tokens = F.interpolate(
                tokens, size=n_tok, mode="linear", align_corners=False
            )
        tokens = tokens.transpose(1, 2)
        tokens = tokens + self.pos[:, :n_tok]
        tokens = tokens + self.cond_proj(cond).unsqueeze(1)
        tokens = self.drop(tokens)
        probes = None if mode == "off" else probe_series
        if probes is not None:
            probes = self.probe_enc(torch.nan_to_num(probes))
        attn_mask = self._attention_mask(tokens.shape[1], x.device, tokens.dtype)
        maps = []
        for block in self.blocks:
            tokens, attn = block(
                tokens, probes, probe_mask, mode == "uniform", attn_mask
            )
            if attn is not None:
                maps.append(attn)
        tokens = self.norm(tokens)
        weights = torch.stack(maps).mean(dim=0) if maps else None

        t = x.shape[-1]
        idx, u = bin_layout(t, n_tok, x.device)
        ctx = tokens[:, idx]
        rel = self.rel(u.unsqueeze(-1)).unsqueeze(0).expand(ctx.shape[0], -1, -1)
        z = torch.cat([ctx, rel, raw, local.transpose(1, 2)], dim=-1)
        out = self.out(z)
        return out.transpose(1, 2), weights
