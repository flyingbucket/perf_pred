"""Training-side normalization of static hardware vectors.

Pairing emits raw samples; this module fits and applies the z-score that turns
two 20-dim static vectors into the 60-dim condition a model consumes.  Keeping
it here means pairing never changes raw ``MachineData`` values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from perf_pred.data.resolve_static import FEATURE_ORDER
from perf_pred.data.schemas import STATIC_DIM, FloatArray

STATIC_FEATURES: tuple[str, ...] = FEATURE_ORDER
"""Static fields used by the condition; length equals ``STATIC_DIM``."""
assert len(STATIC_FEATURES) == STATIC_DIM, "condition encoding is 3 x STATIC_DIM"

_STATS_STD_FLOOR = 1e-6


@dataclass(frozen=True)
class CondStats:
    """Per-feature mean and std used to z-score static vectors."""

    mean: FloatArray
    std: FloatArray


def fit_cond_stats(statics: Sequence[FloatArray]) -> CondStats:
    """Pooled ``(mean, std)`` over machine static vectors.

    The std is floored so a constant feature cannot divide by zero.  Callers fit
    this once and pin it: refitting per stage would move the condition.
    """
    if not statics:
        raise ValueError("fit_cond_stats needs at least one static vector")
    x = np.stack([np.asarray(v, dtype=np.float64) for v in statics])
    if x.ndim != 2 or x.shape[1] != STATIC_DIM:
        raise ValueError(f"static vectors must be ({STATIC_DIM},), got {x.shape}")
    return CondStats(
        mean=x.mean(axis=0),
        std=np.maximum(x.std(axis=0), _STATS_STD_FLOOR),
    )


def _z(vector: FloatArray, stats: CondStats) -> FloatArray:
    x = np.asarray(vector, dtype=np.float64)
    if x.shape != stats.mean.shape:
        raise ValueError(
            f"static vector has shape {x.shape} but CondStats has "
            f"{stats.mean.shape}"
        )
    return (x - stats.mean) / stats.std


def cond_pair(src: FloatArray, dst: FloatArray, stats: CondStats) -> FloatArray:
    """``(60,) = [z(src), z(dst), z(dst) - z(src)]``."""
    a = _z(src, stats)
    b = _z(dst, stats)
    return np.concatenate([a, b, b - a]).astype(np.float64)
