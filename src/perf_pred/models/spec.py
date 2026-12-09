"""Model-spec building blocks shared by every model family."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from perf_pred.models.variants import Variant

Prediction = tuple[Tensor, Tensor, Tensor | None]


def expand_probes(probes: Tensor, b: int) -> Tensor:
    return probes.unsqueeze(0).expand(b, -1, -1, -1)


def pred_from_tensors(pr: Tensor, pd: Tensor) -> SimpleNamespace:
    """Absolute rate/duration predictions from the model's relative heads."""
    return SimpleNamespace(
        rates=torch.expm1(pr[0]).clamp_min(0).numpy(),
        durations=torch.exp(pd[0]).numpy(),
    )


@dataclass(frozen=True)
class ModelSpec:
    """Hooks one model family exposes to training pipelines."""

    name: str
    default_pipeline: str
    allowed_pipelines: frozenset[str]
    variants: Mapping[str, Variant]
    baselines: tuple[str, ...]
    trained_variants: tuple[str, ...]
    build: Callable[[Any, Variant], Any]
    build_aux: Callable[[Any, Variant, int], Any | None]
    forward: Callable[..., Prediction]
    aux_loss: Callable[..., Tensor | None]
    no_decay: Callable[..., list[Tensor]]
    parameters: Callable[..., list[Tensor]]
    drop_test: Callable[..., dict]
    weight_report: Callable[..., dict]
    checkpoint: Callable[..., dict]
    load: Callable[..., tuple[Any, Any | None]]

    def all_parameters(self, model, aux) -> list[Tensor]:
        params = list(model.parameters())
        if aux is not None:
            params += list(aux.parameters())
        return params

    def save(self, model, aux) -> dict:
        return {
            "model": model.state_dict(),
            "aux": aux.state_dict() if aux is not None else None,
        }
