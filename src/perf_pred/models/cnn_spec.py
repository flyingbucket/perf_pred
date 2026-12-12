"""CNN family: FiLM translator with an optional probe ranker.

``end2end.toml`` trains it with the shared ``staged_cv`` pipeline; the older
``single_loop`` strategy stays available for early-stop runs.  The ranker's
composition cross-entropy is the family's auxiliary loss; ``staged_cv``
applies it during hybrid pretraining and anneals it to zero before the
ref-only stage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from perf_pred.data.channels import CANONICAL
from perf_pred.models.cnn import ProgressCNN
from perf_pred.models.cnn import reconstruct as cnn_reconstruct
from perf_pred.models.ranker import Ranker
from perf_pred.models.spec import (
    ModelSpec,
    Prediction,
    expand_probes,
    pred_from_tensors,
)
from perf_pred.models.variants import (
    CNN_BASELINES,
    CNN_TRAINED_VARIANTS,
    CNN_VARIANTS,
    Variant,
)
from perf_pred.training.device import batch_to, model_device
from perf_pred.training.datasets import slice_batch
from perf_pred.training.metrics import _pred_from_series, metrics


def _build(cfg: Any, variant: Variant) -> ProgressCNN:
    return ProgressCNN(
        cond_dim=getattr(cfg, "cond_dim", 48),
        micro_emb=32,
        channels=len(getattr(cfg, "channels", CANONICAL)),
    )


def _build_aux(cfg: Any, variant: Variant, n_probes: int):
    if variant.probes != "ranker":
        return None
    return Ranker(
        n_probes=n_probes, channels=len(getattr(cfg, "channels", CANONICAL))
    )


def _forward(model, aux, batch, mode: str, probe_mask=None) -> Prediction:
    batch = batch_to(batch, model_device(model))
    probes = None
    weights = None
    if mode != "off":
        probes = expand_probes(batch["probes"], batch["x"].shape[0])
        if mode == "uniform":
            n_probes = batch["probes"].shape[0]
            weights = torch.full(
                (batch["x"].shape[0], n_probes),
                1.0 / n_probes,
                device=batch["x"].device,
            )
        else:
            weights = aux(batch["x"], batch["probes"])[0]
    dr = model(batch["x"], batch["cond"], probes, weights)
    return cnn_reconstruct(batch["x"], dr), weights


def _aux_loss(aux, batch, signal, mode: str) -> Tensor | None:
    if mode != "ranker" or signal is None or "target" not in batch:
        return None
    return -(batch["target"] * torch.log(signal + 1e-8)).sum(-1).mean()


def _drop_test(model, aux, full, pairs, mode: str) -> dict:
    full_rmse, top, bottom = [], [], []
    for i, p in enumerate(pairs):
        batch = slice_batch(full, i)
        gt = _pred_from_series(p.dst)
        with torch.no_grad():
            _, signal = _forward(model, aux, batch, "ranker")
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
                probes = expand_probes(batch["probes"], batch["x"].shape[0])
                dr = model(batch["x"], batch["cond"], probes, wd.unsqueeze(0))
                pr = cnn_reconstruct(batch["x"], dr)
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
            _, signal = _forward(model, aux, batch, "ranker")
        w = signal[0]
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
    aux = _build_aux(cfg, variant, n_probes)
    aux_state = state.get("aux", state.get("ranker"))
    if aux is not None and aux_state is not None:
        aux.load_state_dict(aux_state)
    return model, aux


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
    parameters=lambda model, aux: (
        list(model.parameters()) + (list(aux.parameters()) if aux is not None else [])
    ),
    drop_test=_drop_test,
    weight_report=_weight_report,
    checkpoint=lambda model, aux: {
        "model": model.state_dict(),
        "aux": aux.state_dict() if aux is not None else None,
    },
    load=_load,
)
