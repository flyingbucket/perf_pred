"""How a fine-tuning stage is allowed to move the shared series stem.

The stem is trained on the large PerfCount pair corpus.  A fine-tuning stage
sees far fewer pairs, so unrestricted updates can overwrite what pretraining
bought.  Two mechanisms bound that drift:

``freeze``
    The stem keeps its pretrained weights exactly.  Parameters are excluded
    from the optimizer, so nothing can move them.
``momentum``
    The stem follows the gradient, but its weights are interpolated after
    every step: ``theta <- m * theta_old + (1 - m) * theta_new``.  ``m = 1``
    is freezing, ``m = 0`` is ordinary training.

Every stage reports ``drift`` so a mechanism that silently does nothing
cannot be mistaken for one that works.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

MODES = ("train", "freeze", "momentum")


@dataclass
class StemUpdate:
    """Stage-local policy for ``model.stem``."""

    mode: str = "train"
    momentum: float = 0.99
    _before: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown stem update {self.mode!r}; choose from {MODES}")
        if not 0.0 <= self.momentum <= 1.0:
            raise ValueError(f"stem momentum must be in [0, 1], got {self.momentum}")

    def begin(self, model: nn.Module) -> None:
        """Freeze if asked and snapshot the starting weights for the drift."""
        stem = _stem(model)
        for p in stem.parameters():
            p.requires_grad = self.mode != "freeze"
        self._before = {k: v.detach().clone() for k, v in stem.state_dict().items()}

    def after_step(self, model: nn.Module) -> None:
        """Pull the stem back toward its pre-step weights when in momentum mode."""
        if self.mode != "momentum":
            return
        stem = _stem(model)
        with torch.no_grad():
            for name, param in stem.state_dict().items():
                old = self._before[name]
                param.mul_(1.0 - self.momentum).add_(old, alpha=self.momentum)

    def drift(self, model: nn.Module) -> float:
        """Relative L2 change of the stem since ``begin`` (0 for freeze)."""
        stem = _stem(model)
        num = 0.0
        den = 0.0
        with torch.no_grad():
            for name, param in stem.state_dict().items():
                old = self._before[name].to(param.device)
                num += float((param - old).pow(2).sum())
                den += float(old.pow(2).sum())
        return float((num**0.5) / max(den**0.5, 1e-12))


def _stem(model: nn.Module) -> nn.Module:
    stem = getattr(model, "stem", None)
    if stem is None:
        raise AttributeError(f"{type(model).__name__} has no 'stem' module")
    return stem
