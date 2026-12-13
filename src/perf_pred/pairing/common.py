"""Rule-independent pairing math: condition encoding, phases and probes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from perf_pred.data.resolve_static import FEATURE_ORDER
from perf_pred.data.schemas import (
    STATIC_DIM,
    FloatArray,
    MachineData,
    ProbeLibrary,
    ProgressSeries,
)

STATIC_FEATURES: tuple[str, ...] = FEATURE_ORDER
"""Static fields used by the condition; ``length`` must equal STATIC_DIM."""
assert len(STATIC_FEATURES) == STATIC_DIM, "condition encoding is 3 x STATIC_DIM"

_STATS_STD_FLOOR = 1e-6
_FREQ_RE = re.compile(r"^(?P<major>\d+)\.(?P<minor>\d+)GHz$")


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
        raise ValueError(
            f"static vectors must be ({STATIC_DIM},), got {x.shape}"
        )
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
    """``(3 * STATIC_DIM,) = [z(src), z(dst), z(dst) - z(src)]``."""
    a = _z(src, stats)
    b = _z(dst, stats)
    return np.concatenate([a, b, b - a]).astype(np.float64)


def _freq_key(freq: str) -> tuple[int, int]:
    """``4.10GHz`` -> ``(4, 10)``; numeric order only, never a match key."""
    match = _FREQ_RE.match(freq)
    if match is None:
        raise ValueError(f"frequency {freq!r} is not <major>.<minor>GHz")
    return int(match["major"]), int(match["minor"])


def phase_combinations(
    src: Mapping[int, ProgressSeries],
    dst: Mapping[int, ProgressSeries],
    mode: str,
    length_tol: float,
) -> list[tuple[int, int]]:
    """Ordered ``(src_phase, dst_phase)`` combinations allowed by ``mode``.

    ``all`` keeps the full cross product.  ``length`` keeps pairs whose retired
    instruction totals differ by at most ``length_tol`` relative to the larger.
    A series without a known total never passes the length test.
    """
    if mode == "all":
        return sorted((s, d) for s in src for d in dst)
    if mode != "length":
        raise ValueError(
            f"unknown phase_match {mode!r}; use 'all' or 'length'"
        )
    if length_tol < 0:
        raise ValueError(f"length_tol must be non-negative, got {length_tol}")
    out: list[tuple[int, int]] = []
    for s in sorted(src):
        a = src[s].instructions
        for d in sorted(dst):
            b = dst[d].instructions
            if a <= 0 or b <= 0:
                continue
            if abs(a - b) / max(a, b) <= length_tol:
                out.append((s, d))
    return out


def _pick_probe(library: ProbeLibrary, name: str) -> ProgressSeries:
    """One probe run: its highest measured frequency, lowest phase."""
    freqs = library.frequencies(name)
    if not freqs:
        raise ValueError(f"probe {name!r} has no frequency")
    freq = max(freqs, key=_freq_key)
    phases = library.phases(name, freq)
    if not phases:
        raise ValueError(f"probe {name!r} has no phase at {freq}")
    series = library.at(name, freq, min(phases))
    if series is None:
        raise ValueError(f"probe {name!r} has no series at {freq}")
    return series


def probe_bank(
    md: MachineData, channels: Sequence[str], T: int
) -> tuple[tuple[str, ...], NDArray[np.float32]]:
    """Probe rows of one machine as ``(names, (L, C, T) float32)``.

    ``names`` is lexicographically sorted and fixes the row order.  ``channels``
    fixes the column order and must match the series' channel count; every probe
    series must already be exactly ``T`` wide.
    """
    names = md.probe_library.names()
    values = np.zeros((len(names), len(channels), T), dtype=np.float32)
    for row, name in enumerate(names):
        series = _pick_probe(md.probe_library, name)
        got_channels, got_T = series.rates.shape
        if got_channels != len(channels):
            raise ValueError(
                f"probe {name!r} has {got_channels} channels but channels lists "
                f"{len(channels)}"
            )
        if got_T != T:
            raise ValueError(f"probe {name!r} has width {got_T} but T is {T}")
        values[row] = series.rates
    return names, values
