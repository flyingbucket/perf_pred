"""Static hardware vectors: fit statistics and normalize inside the model.

Datasets hand models raw ``(STATIC_DIM,)`` vectors.  A model owns a
``StaticNorm`` buffer pair and turns the two machine vectors into the
``3 * STATIC_DIM`` modulation vector ``[z(src), z(dst), z(dst) - z(src)]``.
Fitting happens once per run; the buffers travel with the checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from perf_pred.data.schemas import STATIC_DIM, MachineData

STATIC_NORMED_DIM = 3 * STATIC_DIM
STD_FLOOR = 1e-6


def fit_static_stats(
    machines: Mapping[str, MachineData],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-feature ``(mean, std)`` over the run's loaded machines."""
    if not machines:
        raise ValueError("fit_static_stats needs at least one machine")
    x = np.stack([np.asarray(m.static, dtype=np.float64) for m in machines.values()])
    if x.ndim != 2 or x.shape[1] != STATIC_DIM:
        raise ValueError(f"static vectors must be ({STATIC_DIM},), got {x.shape}")
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), STD_FLOOR)
    return (
        torch.tensor(mean, dtype=torch.float32),
        torch.tensor(std, dtype=torch.float32),
    )


def static_normed(
    src: torch.Tensor,
    dst: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """``(B, 3 * STATIC_DIM) = [z(src), z(dst), z(dst) - z(src)]``."""
    a = (src - mean) / std
    b = (dst - mean) / std
    return torch.cat([a, b, b - a], dim=-1)


class StaticNorm(nn.Module):
    """Holds the run statistics; ``forward`` returns the normalized pair."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(STATIC_DIM))
        self.register_buffer("std", torch.ones(STATIC_DIM))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean.detach().float().to(self.mean.device))
        self.std.copy_(std.detach().float().to(self.std.device))

    def forward(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        return static_normed(src, dst, self.mean, self.std)
