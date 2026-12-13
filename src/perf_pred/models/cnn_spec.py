"""CNN family: FiLM translator with an optional probe ranker."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from perf_pred.models.cnn import ProgressCNN
from perf_pred.models.cnn import reconstruct as cnn_reconstruct
from perf_pred.models.ranker import Ranker
from perf_pred.models.spec import ModelSpec, Prediction
from perf_pred.models.variants import (
    CNN_BASELINES,
    CNN_TRAINED_VARIANTS,
    CNN_VARIANTS,
    Variant,
)


def _build(cfg: Any, variant: Variant, channels: int) -> ProgressCNN:
    return ProgressCNN(channels=channels, micro_emb=32)


def _build_aux(cfg: Any, variant: Variant, n_probes: int, channels: int):
    if variant.probes != "ranker":
        return None
    return Ranker(n_probes=n_probes, channels=channels)


def _forward(model, aux, batch, mode: str) -> Prediction:
    probes = None
    weights = None
    if mode != "off":
        probes = torch.cat([batch.src_probe, batch.dst_probe], dim=1)
        if probes.shape[1] == 0:
            probes = None
        elif mode == "uniform":
            n = probes.shape[1]
            weights = torch.full(
                (batch.x.shape[0], n), 1.0 / n, device=batch.x.device
            )
        else:
            weights = aux(batch.x, probes)[0]
    dr = model(batch.x, batch.src_static, batch.dst_static, probes, weights)
    return cnn_reconstruct(batch.x, dr), weights


def _aux_loss(aux, batch, signal: Tensor | None, mode: str) -> Tensor | None:
    if mode != "ranker" or signal is None:
        return None
    target = torch.full_like(signal, 1.0 / signal.shape[1])
    return -(target * torch.log(signal + 1e-8)).sum(-1).mean()


def _attach_static(model, stats: tuple[Tensor, Tensor]) -> None:
    model.static_norm.set_stats(*stats)


CNN_SPEC = ModelSpec(
    name="cnn-film",
    default_pipeline="staged_cv",
    allowed_pipelines=frozenset({"staged_cv", "single_loop"}),
    variants=CNN_VARIANTS,
    baselines=CNN_BASELINES,
    trained_variants=CNN_TRAINED_VARIANTS,
    build=_build,
    build_aux=_build_aux,
    forward=_forward,
    aux_loss=_aux_loss,
    no_decay=lambda model, aux: [],
    attach_static=_attach_static,
)

__all__ = ["CNN_SPEC"]
