"""Model-spec building blocks shared by every model family."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from perf_pred.models.variants import Variant

#: Predicted ``(B, C, T)`` log1p rates plus an optional attention/weight signal.
Prediction = tuple[Tensor, Tensor | None]


def pred_from_tensors(pr: Tensor, attn: Tensor | None = None) -> SimpleNamespace:
    """Absolute per-instruction rate predictions from the model's relative head."""
    return SimpleNamespace(
        rates=torch.expm1(pr).clamp_min(0).detach().float().cpu().numpy()
    )


@dataclass(frozen=True)
class ModelSpec:
    """Hooks one model family exposes to the shared runner."""

    name: str
    default_pipeline: str
    allowed_pipelines: frozenset[str]
    variants: Mapping[str, Variant]
    baselines: tuple[str, ...]
    trained_variants: tuple[str, ...]
    build: Callable[[Any, Variant, int], Any]
    #: Destination-library builders also receive the canonical channel names.
    build_aux: Callable[..., Any | None]
    #: ``(model, aux, batch, probe mode) -> Prediction``
    forward: Callable[..., Prediction]
    #: ``(aux, batch, signal, probe mode) -> loss | None``
    aux_loss: Callable[..., Tensor | None]
    #: ``(model, aux) -> parameters that skip weight decay``
    no_decay: Callable[..., list[Tensor]]
    #: ``(model, (mean, std)) -> None``; models own their static buffers.
    attach_static: Callable[..., None]
    #: Provide raw destination probe libraries instead of aligned probe tensors.
    target_probe_library: bool = False
    #: Optional training forward that supplies a different signal to aux_loss.
    training_forward: Callable[..., tuple[Tensor, Any]] | None = None
    #: Optional family-specific objective on predicted log1p and target raw rates.
    prediction_loss: Callable[[Tensor, Tensor, float], Tensor] | None = None
    #: Optional objective needing latent statistics in addition to point predictions.
    batch_objective: Callable[..., tuple[Tensor, Any]] | None = None
    #: Configure trainable parameters before yielding each phase and its epoch budget.
    fit_phases: Callable[..., Iterator[tuple[str, int]]] | None = None
    #: Initialize a training-data-dependent prior using only this fit's training pairs.
    initialize_prior: Callable[..., None] | None = None
