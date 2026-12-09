"""Model registry.

A run config names a model; this module maps that name to the hooks a
training pipeline needs.  Pipelines never branch on the model name: they call
the registered functions.

A spec owns both the main module and an optional auxiliary module (cnn's
probe ranker).  ``forward`` returns absolute predictions and an optional
probe signal, so pipelines do not need to know how each family mixes probes
into the translation.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import Tensor

from perf_pred.data.dataset import pair_mask
from perf_pred.models.cnn import ProgressCNN
from perf_pred.models.cnn import reconstruct as cnn_reconstruct
from perf_pred.models.ranker import Ranker
from perf_pred.models.transformer import ProgressTransformer
from perf_pred.models.transformer import reconstruct as transformer_reconstruct
from perf_pred.models.variants import (
    BASELINES,
    CNN_BASELINES,
    CNN_TRAINED_VARIANTS,
    CNN_VARIANTS,
    TRAINED_VARIANTS,
    VARIANTS,
    Variant,
)
from perf_pred.training.datasets import slice_batch
from perf_pred.training.metrics import _pred_from_series, metrics

Prediction = tuple[Tensor, Tensor, Tensor | None]


def _expand_probes(probes: Tensor, b: int) -> Tensor:
    return probes.unsqueeze(0).expand(b, -1, -1, -1)


def _pred_from_tensors(pr: Tensor, pd: Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        rates=torch.expm1(pr[0]).clamp_min(0).numpy(),
        durations=torch.exp(pd[0]).numpy(),
    )


def _mode_metrics(
    spec: "ModelSpec", model, aux, mode: str, full: dict, pairs: list
) -> dict:
    acc = []
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        with torch.no_grad():
            (pr, pd), _ = spec.forward(model, aux, batch, mode)
        acc.append(
            metrics(_pred_from_tensors(pr, pd), _pred_from_series(p.dst), pair_mask(p.dst))
        )
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}


# --------------------------------------------------------------------------- #
# transformer


def _transformer_build(cfg: Any, variant: Variant) -> ProgressTransformer:
    return ProgressTransformer(
        cond_dim=40,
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


def _transformer_forward(
    model, aux, batch, mode: str, probe_mask=None
) -> Prediction:
    probes = (
        _expand_probes(batch["probes"], batch["x"].shape[0]) if mode != "off" else None
    )
    dr, dd, attn = model(
        batch["x"], batch["cond"], probes, mode=mode, probe_mask=probe_mask
    )
    return transformer_reconstruct(batch["x"], dr, dd), attn


def _transformer_no_decay(model, aux) -> list[Tensor]:
    no_decay = list(model.probe_enc.parameters()) + [model.pos]
    for block in model.blocks:
        no_decay += list(block.cross.parameters())
    return no_decay


def _transformer_drop_test(model, aux, full, pairs, mode: str) -> dict:
    n_probes = full["probes"].shape[0]
    full_rmse, top, bottom = [], [], []
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        gt = _pred_from_series(p.dst)
        mask = pair_mask(p.dst)
        with torch.no_grad():
            (_, _), attn = _transformer_forward(model, aux, batch, "attn")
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
                (pr, pd), _ = _transformer_forward(
                    model, aux, batch, "attn", probe_mask
                )
            scores[name] = metrics(
                _pred_from_tensors(pr, pd), gt, mask
            )["log1p_rmse"]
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


def _transformer_weight_report(model, aux, full, pairs, library, mode: str) -> dict:
    names = [p.get("name", str(i)) for i, p in enumerate(library["probes"])]
    rows, entropies = {}, []
    top1 = {n: 0 for n in names}
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        with torch.no_grad():
            (_, _), attn = _transformer_forward(model, aux, batch, "attn")
        w = attn.mean(dim=1)[0]
        entropies.append(float(-(w * torch.log(w + 1e-8)).sum()))
        top1[names[int(torch.argmax(w))]] += 1
        rows[f"{p.benchmark}/{p.size}"] = [float(x) for x in w]
    return {
        "n_probes": len(names),
        "entropy_mean": float(np.mean(entropies)) if entropies else None,
        "entropy_min": float(np.min(entropies)) if entropies else None,
        "top1_counts": {k: v for k, v in top1.items() if v},
        "per_benchmark": rows,
    }


def _transformer_load(cfg: Any, variant: Variant, n_probes: int, state: dict):
    model = _transformer_build(cfg, variant)
    model.load_state_dict(state["model"])
    return model, None


# --------------------------------------------------------------------------- #
# cnn-film


def _cnn_build(cfg: Any, variant: Variant) -> ProgressCNN:
    return ProgressCNN(cond_dim=40, micro_emb=32)


def _cnn_build_aux(cfg: Any, variant: Variant, n_probes: int):
    if variant.probes != "ranker":
        return None
    return Ranker(n_probes=n_probes)


def _cnn_forward(model, aux, batch, mode: str, probe_mask=None) -> Prediction:
    probes = None
    weights = None
    if mode != "off":
        probes = _expand_probes(batch["probes"], batch["x"].shape[0])
        if mode == "uniform":
            n_probes = batch["probes"].shape[0]
            weights = torch.full(
                (batch["x"].shape[0], n_probes),
                1.0 / n_probes,
                device=batch["x"].device,
            )
        else:
            weights = aux(batch["x"], batch["probes"])[0]
    dr, dd = model(batch["x"], batch["cond"], probes, weights)
    return cnn_reconstruct(batch["x"], dr, dd), weights


def _cnn_aux_loss(aux, batch, signal, mode: str) -> Tensor | None:
    if mode != "ranker" or signal is None:
        return None
    return -(batch["target"] * torch.log(signal + 1e-8)).sum(-1).mean()


def _cnn_drop_test(model, aux, full, pairs, mode: str) -> dict:
    n_probes = full["probes"].shape[0]
    full_rmse, top, bottom = [], [], []
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        gt = _pred_from_series(p.dst)
        mask = pair_mask(p.dst)
        with torch.no_grad():
            (_, _), signal = _cnn_forward(model, aux, batch, "ranker")
        w = signal[0]
        variants = {"full": w}
        for name, pick in (
            ("drop_top", int(torch.argmax(w))),
            ("drop_bottom", int(torch.argmin(w))),
        ):
            wd = w.clone()
            wd[pick] = 0.0
            if wd.sum() > 0:
                wd = wd / wd.sum()
            variants[name] = wd
        scores = {}
        for name, wd in variants.items():
            with torch.no_grad():
                probes = _expand_probes(batch["probes"], batch["x"].shape[0])
                dr, dd = model(batch["x"], batch["cond"], probes, wd.unsqueeze(0))
                pr, pd = cnn_reconstruct(batch["x"], dr, dd)
            scores[name] = metrics(
                _pred_from_tensors(pr, pd), gt, mask
            )["log1p_rmse"]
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


def _cnn_weight_report(model, aux, full, pairs, library, mode: str) -> dict:
    names = [p.get("name", str(i)) for i, p in enumerate(library["probes"])]
    rows, entropies = {}, []
    top1 = {n: 0 for n in names}
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        with torch.no_grad():
            (_, _), signal = _cnn_forward(model, aux, batch, "ranker")
        w = signal[0]
        entropies.append(float(-(w * torch.log(w + 1e-8)).sum()))
        top1[names[int(torch.argmax(w))]] += 1
        rows[f"{p.benchmark}/{p.size}"] = [float(x) for x in w]
    return {
        "n_probes": len(names),
        "entropy_mean": float(np.mean(entropies)) if entropies else None,
        "entropy_min": float(np.min(entropies)) if entropies else None,
        "top1_counts": {k: v for k, v in top1.items() if v},
        "per_benchmark": rows,
    }


def _cnn_load(cfg: Any, variant: Variant, n_probes: int, state: dict):
    model = _cnn_build(cfg, variant)
    model.load_state_dict(state["model"])
    aux = _cnn_build_aux(cfg, variant, n_probes)
    aux_state = state.get("aux", state.get("ranker"))
    if aux is not None and aux_state is not None:
        aux.load_state_dict(aux_state)
    return model, aux


# --------------------------------------------------------------------------- #
# specs


@dataclass(frozen=True)
class ModelSpec:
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


TRANSFORMER_SPEC = ModelSpec(
    name="transformer",
    default_pipeline="staged_cv",
    allowed_pipelines=frozenset({"staged_cv"}),
    variants=VARIANTS,
    baselines=BASELINES,
    trained_variants=TRAINED_VARIANTS,
    build=_transformer_build,
    build_aux=lambda cfg, variant, n_probes: None,
    forward=_transformer_forward,
    aux_loss=lambda aux, batch, signal, mode: None,
    no_decay=_transformer_no_decay,
    parameters=lambda model, aux: list(model.parameters()),
    drop_test=_transformer_drop_test,
    weight_report=_transformer_weight_report,
    checkpoint=lambda model, aux: {"model": model.state_dict()},
    load=_transformer_load,
)

CNN_SPEC = ModelSpec(
    name="cnn-film",
    default_pipeline="single_loop",
    allowed_pipelines=frozenset({"single_loop"}),
    variants=CNN_VARIANTS,
    baselines=CNN_BASELINES,
    trained_variants=CNN_TRAINED_VARIANTS,
    build=_cnn_build,
    build_aux=_cnn_build_aux,
    forward=_cnn_forward,
    aux_loss=_cnn_aux_loss,
    no_decay=lambda model, aux: [],
    parameters=lambda model, aux: list(model.parameters())
    + (list(aux.parameters()) if aux is not None else []),
    drop_test=_cnn_drop_test,
    weight_report=_cnn_weight_report,
    checkpoint=lambda model, aux: {
        "model": model.state_dict(),
        "aux": aux.state_dict() if aux is not None else None,
    },
    load=_cnn_load,
)

MODELS: dict[str, ModelSpec] = {
    "transformer": TRANSFORMER_SPEC,
    "cnn-film": CNN_SPEC,
}


def get_model(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(
            f"unknown model {name!r}; choose from {sorted(MODELS)}"
        ) from None
