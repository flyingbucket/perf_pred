"""Length-preserving 1D ResNet with static and local probe conditioning."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from perf_pred.data.schemas import ProbeLibrary
from perf_pred.models.cnn import FiLM
from perf_pred.models.static import STATIC_NORMED_DIM, StaticNorm
from perf_pred.models.transformer import CrossAttention, ProbeEncoder
from perf_pred.pairing import freq_ghz

WIDTH = 32


class LocalProbeRanker(nn.Module):
    """Each program feature queries the target's probe recordings."""

    def __init__(
        self,
        channels: int,
        *,
        channel_names: Sequence[str] = (),
        input_mode: str = "raw",
        use_aux_loss: bool = False,
        cosine_margin: float = 0.2,
    ):
        super().__init__()
        self.input_mode = input_mode
        self.use_aux_loss = use_aux_loss
        self.cosine_margin = cosine_margin
        self.center_channels = [
            index
            for index, name in enumerate(channel_names)
            if name not in {"cycles", "instructions"}
        ]
        encoder_channels = channels
        if input_mode in {"normalized", "concat"}:
            if len(channel_names) != channels or not self.center_channels:
                raise ValueError(
                    "ranker normalization requires named non-cycle channels"
                )
            encoder_channels = len(self.center_channels)
            if input_mode == "concat":
                encoder_channels += channels
        self.input_projection = (
            nn.Conv1d(channels, channels, 1) if input_mode == "linear" else None
        )
        if self.input_projection is not None:
            nn.init.eye_(self.input_projection.weight.squeeze(-1))
            if self.input_projection.bias is not None:
                nn.init.zeros_(self.input_projection.bias)
        self.encoder = ProbeEncoder(encoder_channels, hidden=WIDTH, d_model=WIDTH)
        self.probe_proj = nn.Linear(WIDTH + 1, WIDTH)
        self.query_freq = nn.Linear(2, WIDTH)
        self.attention = CrossAttention(WIDTH, n_heads=4, dropout=0.0)

    def _recordings(
        self, library: ProbeLibrary, like: Tensor
    ) -> tuple[Tensor, Tensor, list[int]]:
        rates, frequencies, counts = [], [], []
        for name in library.names():
            recorded_freqs = sorted(library.frequencies(name), key=freq_ghz)
            counts.append(len(recorded_freqs))
            for freq in recorded_freqs:
                phases = library[name][freq]
                rates.append(phases[min(phases)].rates)
                frequencies.append(freq_ghz(freq))
        return (
            like.new_tensor(np.stack(rates)).unsqueeze(0),
            like.new_tensor(frequencies),
            counts,
        )

    def _encoder_input(self, rates: Tensor, counts: Sequence[int]) -> Tensor:
        rates = torch.nan_to_num(rates)
        if self.input_projection is not None:
            return self.input_projection(rates.flatten(0, 1)).reshape_as(rates)
        if self.input_mode == "raw":
            return rates
        selected = rates[:, :, self.center_channels, :]
        # Average each program's frequencies first so each program has one vote.
        program_means = [
            group.mean(dim=1) for group in selected.split(tuple(counts), dim=1)
        ]
        centered = selected - torch.stack(program_means, dim=1).mean(
            dim=1, keepdim=True
        )
        if self.input_mode == "concat":
            return torch.cat([rates, centered], dim=2)
        return centered

    def forward(
        self,
        program: Tensor,
        libraries: tuple[ProbeLibrary, ...],
        pair_freqs: Tensor,
        *,
        uniform: bool,
        collect_tokens: bool = False,
    ) -> tuple[Tensor | None, Tensor | None, list[tuple[Tensor, Tensor]]]:
        probe_tokens: list[tuple[Tensor, Tensor]] = []
        if not any(libraries):
            return None, None, probe_tokens

        queries = program.transpose(1, 2) + self.query_freq(pair_freqs).unsqueeze(1)
        tokens_by_library = {}
        embeddings, weights = [], []
        for query, library in zip(queries.split(1), libraries, strict=True):
            if not library:
                embeddings.append(torch.zeros_like(query))
                weights.append(query.new_zeros((1, query.shape[1], 0)))
                continue
            if library not in tokens_by_library:
                rates, frequencies, counts = self._recordings(library, query)
                encoded = self.encoder(self._encoder_input(rates, counts))
                if collect_tokens:
                    probe_tokens.append((encoded.squeeze(0), frequencies))
                tokens_by_library[library] = self.probe_proj(
                    torch.cat([encoded, frequencies.view(1, -1, 1)], dim=-1)
                )
            context, attention = self.attention(
                query, tokens_by_library[library], uniform=uniform
            )
            embeddings.append(context)
            if attention is not None:
                weights.append(attention)

        embedding = torch.cat(embeddings).transpose(1, 2)
        if uniform:
            return embedding, None, probe_tokens
        width = max(weight.shape[-1] for weight in weights)
        weights = torch.cat(
            [F.pad(weight, (0, width - weight.shape[-1])) for weight in weights]
        )
        return embedding, weights, probe_tokens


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
        self.static_proj = nn.Sequential(
            nn.Linear(STATIC_NORMED_DIM + 2, 64), nn.ReLU()
        )
        self.stem = nn.Conv1d(channels, WIDTH, 5, padding=2)
        self.blocks = nn.ModuleList(ResidualBlock(d) for d in (1, 2, 4))
        self.rate_head = nn.Conv1d(WIDTH, channels, 1)
        nn.init.zeros_(self.rate_head.weight)
        if self.rate_head.bias is not None:
            nn.init.zeros_(self.rate_head.bias)

    def encode_program(self, x: Tensor) -> Tensor:
        return self.stem(torch.nan_to_num(x))

    def forward(
        self,
        z: Tensor,
        src_static: Tensor,
        dst_static: Tensor,
        pair_freqs: Tensor,
        probe: Tensor | None,
    ) -> Tensor:
        static = self.static_proj(
            torch.cat([self.static_norm(src_static, dst_static), pair_freqs], dim=-1)
        )
        for block in self.blocks:
            z = block(z, static, probe)
        return self.rate_head(z)
