"""Probe-rank model: program signature -> soft weights over the probe library.

This is the main model family. The CNN translator is conditioned on the
weighted probe mixture this module predicts; identity, affine, scratch and
uniform are baselines (see ``perf_pred.models.baselines`` and
``perf_pred.models.variants``).
"""

from __future__ import annotations

import torch
from torch import nn


class Ranker(nn.Module):
    """Source-program signature -> soft weights over the probe library L.

    Hard top-k is for reporting only; training uses the soft distribution so
    gradients reach the signature encoder and the probe mix.
    """

    def __init__(
        self,
        sig_dim: int = 16,
        n_probes: int = 16,
        hidden: int = 32,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sig_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_probes)
        )
        self.temperature = temperature

    def forward(self, sig: torch.Tensor) -> torch.Tensor:
        logits = self.net(sig) / self.temperature
        return torch.softmax(logits, dim=-1)
