"""Transformer model family: patch-token translator with probe attention."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from perf_pred.data.channels import CANONICAL
from perf_pred.models.spec import (
    ModelSpec,
    Prediction,
    expand_probes,
    pred_from_tensors,
)
from perf_pred.models.transformer import ProgressTransformer
from perf_pred.models.transformer import reconstruct as transformer_reconstruct
from perf_pred.models.variants import (
    BASELINES,
    TRAINED_VARIANTS,
    VARIANTS,
    Variant,
)
from perf_pred.training.device import batch_to, model_device
from perf_pred.training.datasets import slice_batch
from perf_pred.training.metrics import _pred_from_series, metrics


def _build(cfg: Any, variant: Variant) -> ProgressTransformer:
    return ProgressTransformer(
        cond_dim=getattr(cfg, "cond_dim", 48),
        tokens=cfg.tokens,
        patch=cfg.patch,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        stem_channels=cfg.stem_channels,
        probe_hidden=cfg.probe_hidden,
        window=cfg.window,
        channels=len(getattr(cfg, "channels", CANONICAL)),
    )


def _forward(model, aux, batch, mode: str, probe_mask=None) -> Prediction:
    batch = batch_to(batch, model_device(model))
    probes = (
        expand_probes(batch["probes"], batch["x"].shape[0]) if mode != "off" else None
    )
    dr, attn = model(
        batch["x"], batch["cond"], probes, mode=mode, probe_mask=probe_mask
    )
    return transformer_reconstruct(batch["x"], dr), attn


def _no_decay(model, aux) -> list[Tensor]:
    no_decay = list(model.probe_enc.parameters()) + [model.pos]
    for block in model.blocks:
        no_decay += list(block.cross.parameters())
    return no_decay


def _drop_test(model, aux, full, pairs, mode: str) -> dict:
    n_probes = full["probes"].shape[0]
    full_rmse, top, bottom = [], [], []
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        gt = _pred_from_series(p.dst)
        with torch.no_grad():
            _, attn = _forward(model, aux, batch, "attn")
        w = attn.mean(dim=1)[0]
        scores = {}
        for name, pick in (
            ("full", None),
            ("drop_top", int(torch.argmax(w))),
            ("drop_bottom", int(torch.argmin(w))),
        ):
            probe_mask = None
            if pick is not None:
                probe_mask = torch.zeros(
                    1, n_probes, dtype=torch.bool, device=batch["x"].device
                )
                probe_mask[0, pick] = True
            with torch.no_grad():
                pr, _ = _forward(model, aux, batch, "attn", probe_mask)
            scores[name] = metrics(pred_from_tensors(pr), gt)["log1p_rmse"]
        full_rmse.append(scores["full"])
        top.append(scores["drop_top"] - scores["full"])
        bottom.append(scores["drop_bottom"] - scores["full"])
    return {
        "full_rmse": float(np.mean(full_rmse)),
        "drop_top_delta": float(np.mean(top)),
        "drop_bottom_delta": float(np.mean(bottom)),
        "drop_top_worse_frac": float(np.mean(np.array(top) > np.array(bottom))),
        "n": len(pairs),
    }


def _weight_report(model, aux, full, pairs, library, mode: str) -> dict:
    names = [p.get("name", str(i)) for i, p in enumerate(library["probes"])]
    rows, entropies = {}, []
    top1 = {n: 0 for n in names}
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        with torch.no_grad():
            _, attn = _forward(model, aux, batch, "attn")
        w = attn.mean(dim=1)[0]
        entropies.append(float(-(w * torch.log(w + 1e-8)).sum()))
        top1[names[int(torch.argmax(w))]] += 1
        rows[f"{p.benchmark}/{p.role}"] = [float(x) for x in w]
    return {
        "n_probes": len(names),
        "entropy_mean": float(np.mean(entropies)) if entropies else None,
        "entropy_min": float(np.min(entropies)) if entropies else None,
        "top1_counts": {k: v for k, v in top1.items() if v},
        "per_benchmark": rows,
    }


def _load(cfg: Any, variant: Variant, n_probes: int, state: dict):
    model = _build(cfg, variant)
    model.load_state_dict(state["model"])
    return model, None


TRANSFORMER_SPEC = ModelSpec(
    name="transformer",
    default_pipeline="staged_cv",
    allowed_pipelines=frozenset({"staged_cv", "cross_machine", "mixed_pretrain"}),
    variants=VARIANTS,
    baselines=BASELINES,
    trained_variants=TRAINED_VARIANTS,
    build=_build,
    build_aux=lambda cfg, variant, n_probes: None,
    forward=_forward,
    aux_loss=lambda aux, batch, signal, mode: None,
    no_decay=_no_decay,
    parameters=lambda model, aux: list(model.parameters()),
    drop_test=_drop_test,
    weight_report=_weight_report,
    checkpoint=lambda model, aux: {"model": model.state_dict()},
    load=_load,
)
