"""Pair assembly, model input tensor, benchmark-level split (Task 4)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.demo.prep import CHANNELS, TARGET_CHANNELS, Manifest
from perf_pred.demo.reparam import ProgressSeries, to_progress
from perf_pred.demo.static_feats import vector

MASK_COVERAGE = 0.8


@dataclass
class Pair:
    src: ProgressSeries
    dst: ProgressSeries
    cond: np.ndarray  # (40,) raw concat of source and destination static vectors
    benchmark: str
    size: str


def model_input(ps: ProgressSeries) -> np.ndarray:
    """(8, T): seven log1p rate rows plus one log duration row."""
    return np.vstack([np.log1p(ps.rates), np.log(ps.durations)[None, :]])


def pair_mask(ps: ProgressSeries) -> np.ndarray:
    """(6, T) 0/1 mask over TARGET_CHANNELS; bins with coverage < 0.8 are 0."""
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    return (ps.coverage[idx] >= MASK_COVERAGE).astype(np.float64)


def load_pairs(manifest: Manifest, processed_dir: Path, T: int) -> list[Pair]:
    pairs = []
    for p in manifest.pairs:
        if p["dropped_reason"]:
            continue
        # primary direction: magi_tp -> magi_desktop (plan 3)
        src_df = pl.read_parquet(processed_dir / "magi_tp" / f"{p['benchmark']}_{p['size']}.parquet")
        dst_df = pl.read_parquet(processed_dir / "magi_desktop" / f"{p['benchmark']}_{p['size']}.parquet")
        src = to_progress(src_df.filter(pl.col("run_id").is_in(list(p["dst_run_ids"].values()))), CHANNELS, T)
        dst = to_progress(dst_df.filter(pl.col("run_id").is_in(list(p["src_run_ids"].values()))), CHANNELS, T)
        cond = np.concatenate(
            [
                vector(Path("data/machines/magi_tp/static.toml")),
                vector(Path("data/machines/magi_desktop/static.toml")),
            ]
        )
        pairs.append(Pair(src=src, dst=dst, cond=cond, benchmark=p["benchmark"], size=p["size"]))
    return pairs


def split_by_benchmark(pairs: list[Pair], n_test: int, seed: int) -> tuple[list[Pair], list[Pair]]:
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
