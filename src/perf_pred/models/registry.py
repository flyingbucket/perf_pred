"""Model registry: name -> model-family spec.

A run config names a model; this module maps that name to the hooks a
training pipeline needs.  Pipelines never branch on the model name: they call
the registered functions.

Each family lives in its own module (``transformer_spec`` / ``cnn_spec``) so
adding a model means adding one spec and one entry here.
"""

from __future__ import annotations

from perf_pred.models.cnn_spec import CNN_SPEC
from perf_pred.models.gaussian_cvae import GAUSSIAN_CVAE_SPEC
from perf_pred.models.resnet_sep import RESNET_SEP_SPEC
from perf_pred.models.resnet_spec import RESNET_SPEC
from perf_pred.models.spec import ModelSpec, Prediction, pred_from_tensors
from perf_pred.models.transformer_spec import TRANSFORMER_SPEC

__all__ = [
    "MODELS",
    "CNN_SPEC",
    "RESNET_SPEC",
    "TRANSFORMER_SPEC",
    "ModelSpec",
    "Prediction",
    "get_model",
    "pred_from_tensors",
]

MODELS: dict[str, ModelSpec] = {
    "transformer": TRANSFORMER_SPEC,
    "cnn-film": CNN_SPEC,
    "resnet-film": RESNET_SPEC,
    "resnet_sep": RESNET_SEP_SPEC,
    "gaussian_cvae": GAUSSIAN_CVAE_SPEC,
}


def get_model(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(
            f"unknown model {name!r}; choose from {sorted(MODELS)}"
        ) from None
