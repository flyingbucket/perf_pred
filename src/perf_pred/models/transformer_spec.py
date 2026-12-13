"""Transformer model family: patch-token translator with probe attention."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from perf_pred.models.spec import ModelSpec, Prediction, pred_from_tensors
from perf_pred.models.transformer import ProgressTransformer
from perf_pred.models.transformer import reconstruct as transformer_reconstruct
from perf_pred.models.variants import (
    BASELINES,
    TRAINED_VARIANTS,
    VARIANTS,
    Variant,
)


def _build(cfg: Any, variant: Variant, channels: int) -> ProgressTransformer:
    return ProgressTransformer(
        channels=channels,
        tokens=cfg.tokens,
        patch=cfg.patch,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        stem_channels=cfg.stem_channels,
        probe_hidden=cfg.probe_hidden,
        window=cfg.window,
    )


def _forward(model, aux, batch, mode: str) -> Prediction:
    probes = (
        torch.cat([batch.src_probe, batch.dst_probe], dim=1)
        if mode != "off"
        else None
    )
    if probes is not None and probes.shape[1] == 0:
        probes = None
    dr, attn = model(
        batch.x, batch.src_static, batch.dst_static, probes, mode=mode
    )
    return transformer_reconstruct(batch.x, dr), attn


def _no_decay(model, aux) -> list[Tensor]:
    no_decay = list(model.probe_enc.parameters()) + [model.pos]
    for block in model.blocks:
        no_decay += list(block.cross.parameters())
    return no_decay


def _attach_static(model, stats: tuple[Tensor, Tensor]) -> None:
    model.static_norm.set_stats(*stats)


TRANSFORMER_SPEC = ModelSpec(
    name="transformer",
    default_pipeline="staged_cv",
    allowed_pipelines=frozenset({"staged_cv", "cross_machine", "mixed_pretrain"}),
    variants=VARIANTS,
    baselines=BASELINES,
    trained_variants=TRAINED_VARIANTS,
    build=_build,
    build_aux=lambda cfg, variant, n_probes, channels: None,
    forward=_forward,
    aux_loss=lambda aux, batch, signal, mode: None,
    no_decay=_no_decay,
    attach_static=_attach_static,
)

__all__ = ["TRANSFORMER_SPEC", "pred_from_tensors"]
