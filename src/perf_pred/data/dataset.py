"""Pair assembly, model input tensor, benchmark-level split.

Input: ``Manifest`` plus processed parquet rows.
Output: ``Pair`` objects, split lists, and model-ready arrays.

This is the big-program branch of the data DAG::

    processed/*.parquet -> prep.build_manifest -> Manifest
    Manifest + parquet -> pairs_from_manifest -> Pair
    Pair -> model_input / pair_mask / cond_stats -> numpy arrays
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.data.features import cond_vector
from perf_pred.data.layout import DEFAULT_LAYOUT, DataLayout
from perf_pred.data.prep import Manifest
from perf_pred.data.progress import progress_from_parquet
from perf_pred.data.schemas import Pair, ProgressSeries

MASK_COVERAGE = 0.8


def model_input(ps: ProgressSeries) -> np.ndarray:
    """(8, T): seven log1p rate rows plus one log duration row."""
    return ps.model_input()


def pair_mask(ps: ProgressSeries) -> np.ndarray:
    """(6, T) 0/1 mask over TARGET_CHANNELS; bins with coverage < 0.8 are 0."""
    return ps.target_mask(MASK_COVERAGE)


def _load_micros(micro_root: Path, benchmark: str, T_m: int = 32) -> np.ndarray:
    from perf_pred.data.micros import load_micro_series

    mpath = micro_root / benchmark / "manifest.json"
    if not mpath.exists():
        return np.zeros((0, 7, T_m))
    ids = json.loads(mpath.read_text())["micros"]
    ids = [
        i
        for i in ids
        if (micro_root / benchmark / i / "meta.json").exists()
        and all(
            (micro_root / benchmark / i / f"{g}.parquet").exists()
            for g in ("base", "cache", "tlb")
        )
    ]
    series = [load_micro_series(micro_root / benchmark / i, T_m) for i in ids]
    if not series:
        return np.zeros((0, 7, T_m))
    return np.stack([s.rates for s in series])


def pairs_from_manifest(
    manifest: Manifest,
    processed_dir: Path,
    T: int,
    micro_root: Path = DEFAULT_LAYOUT.micros,
    layout: DataLayout = DEFAULT_LAYOUT,
) -> list[Pair]:
    """Build big-program ``Pair`` objects from a manifest and processed tree."""
    pairs = []
    cond = cond_vector(layout)
    for p in manifest.pairs:
        if p["dropped_reason"]:
            continue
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
            T,
        )
        dst = progress_from_parquet(
            dst_df.filter(pl.col("run_id").is_in(list(p["src_run_ids"].values()))),
            CHANNELS,
            T,
        )
        pairs.append(
            Pair(
                src=src,
                dst=dst,
                cond=cond.copy(),
                benchmark=p["benchmark"],
                size=p["size"],
                micros=_load_micros(micro_root, p["benchmark"]),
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
