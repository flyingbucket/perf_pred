"""Dataset splits shared by every training pipeline.

Both model families use the same hybrid split and the same benchmark-level
k-fold cross-validation over ref pairs.  Keeping the functions here makes the
evaluation protocol identical: a benchmark is held out once per fold no matter
which model is trained.
"""

from __future__ import annotations

import numpy as np

from perf_pred.data.schemas import Pair


def split_three(items: list, n_test: int, n_val: int, seed: int):
    """Random train/val/test split used for the hybrid corpus."""
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(items)))
    test = [items[i] for i in order[:n_test]]
    val = [items[i] for i in order[n_test : n_test + n_val]]
    train = [items[i] for i in order[n_test + n_val :]]
    return train, val, test


def cv_folds(pairs: list[Pair], folds: int, seed: int):
    """Benchmark-level folds so ref/test sizes of one program never straddle."""
    benches = sorted({p.benchmark for p in pairs})
    if folds < 2 or folds > len(benches):
        raise SystemExit(
            f"folds={folds} needs 2..{len(benches)} distinct big benchmarks"
        )
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(benches)))
    chunks = np.array_split(order, folds)
    out = []
    for chunk in chunks:
        test_b = {benches[int(i)] for i in chunk}
        test = [p for p in pairs if p.benchmark in test_b]
        train = [p for p in pairs if p.benchmark not in test_b]
        out.append((train, test))
    return out


def pretrain_subset(use: list[Pair], sizes: list[str], held: set[str]) -> list[Pair]:
    """Pairs a fold may pretrain on: right size, benchmark not held out."""
    return [p for p in use if p.size in sizes and p.benchmark not in held]
