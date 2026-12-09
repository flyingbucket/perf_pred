"""Measurement noise floor for one run.

The floor compares two single-rate repetitions of the same benchmark.  It
depends only on the raw corpus, the benchmark names and the configured ref
width, so it is computed directly from the run config before any model or
pipeline is involved.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from perf_pred.data.channels import CHANNELS
from perf_pred.data.dataset import pair_mask
from perf_pred.data.progress import to_progress
from perf_pred.training.metrics import _pred_from_series, metrics

REPETITIONS = ("r01", "r02")


def _single_runs(base, rep: str) -> list:
    return [
        d
        for d in sorted(base.glob(f"*_{rep}"))
        if "rate_single" in d.name and (d / "stat.csv").exists()
    ]


def noise_floor(cfg) -> dict | None:
    """Average metric between two single-rate repeats, or ``None`` if absent."""
    acc = []
    for bench in cfg.noise_benchmarks:
        base = cfg.raw_desktop / bench / "ref"
        if not base.exists():
            continue
        runs = {rep: _single_runs(base, rep) for rep in REPETITIONS}
        if any(not found for found in runs.values()):
            continue
        dfs = {
            rep: pl.concat([pl.read_csv(d / "stat.csv") for d in found])
            for rep, found in runs.items()
        }
        a = to_progress(dfs["r01"], CHANNELS, cfg.bins["ref"])
        b = to_progress(dfs["r02"], CHANNELS, cfg.bins["ref"])
        acc.append(metrics(_pred_from_series(a), _pred_from_series(b), pair_mask(b)))
    if not acc:
        return None
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}
