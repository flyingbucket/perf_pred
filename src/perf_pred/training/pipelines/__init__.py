"""Training pipeline registry.

A run config names a pipeline; this package maps that name to one training
strategy.  Every strategy receives the same ``RunContext`` and returns a
``PipelineResult``; ``train.py`` writes the report and owns the run directory.

Strategies are model-specific in practice, so a model declares which pipeline
names it accepts.  The implementations stay in the tree even when a pair is
not dispatched, so a later model can opt in without moving code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

from torch.utils.tensorboard import SummaryWriter

from perf_pred.models.registry import ModelSpec
from perf_pred.training.run_config import PipelineResult, RunCfg


@dataclass
class RunContext:
    cfg: RunCfg
    spec: ModelSpec
    data: dict
    run_dir: Path
    writer: SummaryWriter
    run_meta: dict
    noise: dict | None = None


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    run: Callable[[RunContext], PipelineResult]
    markdown: Callable[[dict], str]
    data_sizes: tuple[str, ...]
    gate_on_bins: bool


def _staged_cv_spec() -> PipelineSpec:
    from perf_pred.training.pipelines import staged_cv

    return PipelineSpec(
        name="staged_cv",
        run=staged_cv.run,
        markdown=staged_cv.markdown,
        data_sizes=("ref", "train", "test"),
        gate_on_bins=True,
    )


def _single_loop_spec() -> PipelineSpec:
    from perf_pred.training.pipelines import single_loop

    return PipelineSpec(
        name="single_loop",
        run=single_loop.run,
        markdown=single_loop.markdown,
        data_sizes=("ref", "test"),
        gate_on_bins=False,
    )


PIPELINES: dict[str, PipelineSpec] = {
    "staged_cv": _staged_cv_spec(),
    "single_loop": _single_loop_spec(),
}


def get_pipeline(name: str) -> PipelineSpec:
    try:
        return PIPELINES[name]
    except KeyError:
        raise ValueError(
            f"unknown pipeline {name!r}; choose from {sorted(PIPELINES)}"
        ) from None
