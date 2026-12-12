"""Pair assembly, model input tensor, benchmark-level split.

Input: ``Manifest`` plus processed parquet rows.
Output: ``Pair`` objects, split lists, and model-ready arrays.

This is the big-program branch of the data DAG::

    processed/*.parquet -> prep.build_manifest -> Manifest
    Manifest + parquet -> pairs_from_manifest -> Pair
    Pair -> model_input / pair_mask / cond_stats -> numpy arrays
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.data.channels import CHANNELS
from perf_pred.data.features import cond_vector
from perf_pred.data.layout import DEFAULT_LAYOUT, DataLayout
from perf_pred.data.prep import Manifest
from perf_pred.data.progress import progress_from_parquet
from perf_pred.data.schemas import Pair, ProgressSeries

MASK_COVERAGE = 0.8


def model_input(ps: ProgressSeries) -> np.ndarray:
    """(C, T): log1p per-instruction rates, one row per channel."""
    return ps.model_input()


def pair_mask(ps: ProgressSeries) -> np.ndarray:
    """(C, T) 0/1 mask over TARGET_CHANNELS; bins with coverage < 0.8 are 0."""
    return ps.target_mask(MASK_COVERAGE)


def pairs_from_manifest(
    manifest: Manifest,
    processed_dir: Path,
    T: int = 128,
    layout: DataLayout = DEFAULT_LAYOUT,
    *,
    bins: dict[str, int] | None = None,
) -> list[Pair]:
    """Build big-program ``Pair`` objects from a manifest and processed tree."""
    pairs = []
    cond = cond_vector(layout)
    for p in manifest.pairs:
        if p["dropped_reason"]:
            continue
        width = T if bins is None else bins[p["size"]]
        # primary direction: magi_tp -> magi_desktop (plan 3)
        src_df = pl.read_parquet(
            processed_dir / "magi_tp" / f"{p['benchmark']}_{p['size']}.parquet"
        )
        dst_df = pl.read_parquet(
            processed_dir / "magi_desktop" / f"{p['benchmark']}_{p['size']}.parquet"
        )
        src = progress_from_parquet(
            src_df.filter(pl.col("run_id").is_in(list(p["dst_run_ids"].values()))),
            CHANNELS,
            width,
        )
        dst = progress_from_parquet(
            dst_df.filter(pl.col("run_id").is_in(list(p["src_run_ids"].values()))),
            CHANNELS,
            width,
        )
        pairs.append(
            Pair(
                src=src,
                dst=dst,
                cond=cond.copy(),
                benchmark=p["benchmark"],
                size=p["size"],
            )
        )
    return pairs


# Historical name kept for existing call sites and tests.
load_pairs = pairs_from_manifest


def split_by_benchmark(
    pairs: list[Pair], n_test: int, seed: int
) -> tuple[list[Pair], list[Pair]]:
    benchs = sorted({p.benchmark for p in pairs})
    rng = np.random.default_rng(seed)
    rng.shuffle(benchs)
    test_benchs = set(benchs[:n_test])
    train = [p for p in pairs if p.benchmark not in test_benchs]
    test = [p for p in pairs if p.benchmark in test_benchs]
    return train, test


def cond_stats(train: list[Pair]) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([p.cond for p in train])
    return x.mean(axis=0), x.std(axis=0) + 1e-8


def apply_cond_stats(pairs: list[Pair], stats: tuple[np.ndarray, np.ndarray]) -> None:
    mean, std = stats
    for p in pairs:
        p.cond = (p.cond - mean) / std
