"""Shared evaluation for every model family and pipeline.

A ``ModelSpec`` owns how a model turns a batch into predictions; this module
owns how those predictions are scored.  Keeping the scorer here means a new
pipeline reuses one metric loop instead of copying it.
"""

from __future__ import annotations

import numpy as np
import torch

from perf_pred.data.dataset import pair_mask
from perf_pred.models.spec import ModelSpec, pred_from_tensors
from perf_pred.training.datasets import slice_batch
from perf_pred.training.device import batch_to, model_device
from perf_pred.training.metrics import _pred_from_series, metrics


def mode_metrics(
    spec: ModelSpec, model, aux, mode: str, full: dict, pairs: list
) -> dict:
    """Average metrics over ``pairs`` for one probe mode and one model."""
    acc = []
    for i, p in enumerate(pairs):
        batch = batch_to(slice_batch(full, i), model_device(model))
        with torch.no_grad():
            pr, _ = spec.forward(model, aux, batch, mode)
        acc.append(
            metrics(
                pred_from_tensors(pr),
                _pred_from_series(p.dst),
                pair_mask(p.dst),
            )
        )
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}
