"""Training pipeline registry: a name, a config parser and a run callable."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    run: Callable[[Any], None]
    parse: Callable[[dict], Any]


def _load(name: str):
    from perf_pred.training.pipelines import (
        cross_machine,
        mixed_pretrain,
        single_loop,
        staged_cv,
    )

    return {
        "staged_cv": staged_cv,
        "single_loop": single_loop,
        "cross_machine": cross_machine,
        "mixed_pretrain": mixed_pretrain,
    }[name]


def _spec(name: str) -> PipelineSpec:
    module = _load(name)
    return PipelineSpec(name=name, run=module.run, parse=module.parse)


PIPELINES: dict[str, PipelineSpec] = {
    "staged_cv": _spec("staged_cv"),
    "single_loop": _spec("single_loop"),
    "cross_machine": _spec("cross_machine"),
    "mixed_pretrain": _spec("mixed_pretrain"),
}


def get_pipeline(name: str) -> PipelineSpec:
    try:
        return PIPELINES[name]
    except KeyError:
        raise ValueError(
            f"unknown pipeline {name!r}; choose from {sorted(PIPELINES)}"
        ) from None
