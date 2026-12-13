"""Benchmark-level split helpers shared by the pipelines."""

from __future__ import annotations

import random
from collections.abc import Iterable


def _names(benches: Iterable[str]) -> list[str]:
    names = sorted(set(benches))
    if not names:
        raise ValueError("no benchmarks to split")
    return names


def folds(
    benches: Iterable[str], k: int, seed: int = 0
) -> list[tuple[list[str], list[str]]]:
    """``k`` benchmark folds as ``(train, test)`` name lists."""
    names = _names(benches)
    if k < 1:
        raise ValueError(f"folds must be >= 1, got {k}")
    if k > len(names):
        raise ValueError(
            f"folds={k} exceeds the {len(names)} available benchmarks {names}"
        )
    random.Random(seed).shuffle(names)
    return [
        ([name for j, name in enumerate(names) if j % k != i], names[i::k])
        for i in range(k)
    ]


def split(
    benches: Iterable[str], val_frac: float, test_frac: float, seed: int = 0
) -> tuple[list[str], list[str], list[str]]:
    """Benchmark-level ``(train, val, test)`` with at least one train name."""
    names = _names(benches)
    random.Random(seed).shuffle(names)
    n = len(names)
    n_test = max(1, round(n * test_frac)) if test_frac > 0 else 0
    n_val = max(1, round(n * val_frac)) if val_frac > 0 else 0
    if n_test + n_val >= n:
        raise ValueError(
            f"val_frac={val_frac} and test_frac={test_frac} leave no training "
            f"benchmark out of {n} names"
        )
    test = names[:n_test]
    val = names[n_test : n_test + n_val]
    train = names[n_test + n_val :]
    return train, val, test
