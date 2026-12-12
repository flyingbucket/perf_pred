"""Pair two machines' collected data and expose the probe bank.

``data.load_machine`` produces one ``MachineData`` per machine and knows
nothing about pairing.  This module is the single place that decides which
source series faces which destination series: it matches on
``(benchmark, phase)``, picks one frequency per benchmark, fits and applies the
static condition encoding, and lays out probe rows for the ranker.

Everything here is a pure set/array operation on in-memory ``MachineData``;
no file is read.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from perf_pred.data.features import FEATURE_ORDER
from perf_pred.data.machines import within_arch_pairs
from perf_pred.data.schemas import FloatArray, MachineData, Pair, ProgressSeries

STATIC_FEATURES: tuple[str, ...] = FEATURE_ORDER
"""Static vector fields used by the condition; ``FEATURE_ORDER`` has no ways."""
assert len(STATIC_FEATURES) == 16, "the condition encoding is 3 x 16 wide"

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
    """(48,) = ``[z(src), z(dst), z(dst) - z(src)]``."""
    a = _z(src, stats)
    b = _z(dst, stats)
    return np.concatenate([a, b, b - a]).astype(np.float64)


def _freq_key(freq: str) -> tuple[int, int]:
    """``4.10GHz`` -> ``(4, 10)``; numeric, never lexicographic."""
    match = _FREQ_RE.match(freq)
    if match is None:
        raise ValueError(f"frequency {freq!r} is not <major>.<minor>GHz")
    return int(match["major"]), int(match["minor"])


def freq_pick(md: MachineData, bench: str, policy: str = "max") -> str:
    """The one frequency this machine contributes for ``bench``."""
    freqs = md.data.get(bench)
    if not freqs:
        raise ValueError(f"{md.machine!r} has no data for benchmark {bench!r}")
    if policy == "max":
        pick = max
    elif policy == "min":
        pick = min
    else:
        raise ValueError(f"unknown freq policy {policy!r}; use 'max' or 'min'")
    return pick(freqs, key=_freq_key)


def series(
    md: MachineData,
    bench: str,
    phase: int,
    *,
    freq_policy: str = "max",
) -> ProgressSeries:
    """One series of ``md`` at ``phase`` for ``bench``.

    Missing machine data, benchmark, or phase all raise ``KeyError`` that names
    the machine, the benchmark and the phase, so a protocol can skip a
    benchmark it does not share without swallowing real misconfiguration.
    """
    freq = freq_pick(md, bench, freq_policy)
    try:
        return md.data[bench][freq][phase]
    except KeyError:
        raise KeyError(
            f"{md.machine!r} has no phase {phase} for benchmark {bench!r} "
            f"at {freq}"
        ) from None


def phase_for_role(phase_roles: Mapping[int, str], role: str) -> int:
    """The single phase that plays ``role`` in a phase registry."""
    found = sorted(phase for phase, name in phase_roles.items() if name == role)
    if len(found) != 1:
        raise ValueError(
            f"expected exactly one phase for role {role!r}, got {found}"
        )
    return found[0]


def pairs(
    md_src: MachineData,
    md_dst: MachineData,
    *,
    phases: Mapping[int, str],
    stats: CondStats,
    freq_policy: str = "max",
) -> list[Pair]:
    """All ``(benchmark, phase)`` pairs shared by two machines.

    A pair needs both machines to have the benchmark, the phase to be listed in
    ``phases``, and the phase to exist at each machine's picked frequency.
    Output is sorted by ``(benchmark, phase)``; ``role`` comes from ``phases``.
    """
    out: list[Pair] = []
    for bench in sorted(set(md_src.data) & set(md_dst.data)):
        src_freq = freq_pick(md_src, bench, freq_policy)
        dst_freq = freq_pick(md_dst, bench, freq_policy)
        src_series = md_src.data[bench][src_freq]
        dst_series = md_dst.data[bench][dst_freq]
        for phase in sorted(phases):
            if phase not in src_series or phase not in dst_series:
                continue
            out.append(
                Pair(
                    src=src_series[phase],
                    dst=dst_series[phase],
                    cond=cond_pair(md_src.static, md_dst.static, stats),
                    benchmark=bench,
                    role=phases[phase],
                )
            )
    return out


def paired_by_arch(
    mds: Mapping[str, MachineData],
    machines: Sequence[str],
    *,
    phase: int,
    role: str,
    stats: CondStats,
    freq_policy: str = "max",
) -> list[Pair]:
    """Same-architecture pairs that both machines have at ``phase``.

    Both directions are produced. A benchmark missing on either side is skipped;
    it is not an error, because architectures do not share every program.
    """
    out: list[Pair] = []
    for src, dst in within_arch_pairs(machines):
        if src not in mds or dst not in mds:
            continue
        for bench in sorted(set(mds[src].data) & set(mds[dst].data)):
            try:
                src_series = series(mds[src], bench, phase, freq_policy=freq_policy)
                dst_series = series(mds[dst], bench, phase, freq_policy=freq_policy)
            except KeyError:
                continue
            out.append(
                Pair(
                    src=src_series,
                    dst=dst_series,
                    cond=cond_pair(mds[src].static, mds[dst].static, stats),
                    benchmark=bench,
                    role=role,
                )
            )
    return out


def _pick_probe(freqs: Mapping[str, Mapping[int, ProgressSeries]]) -> ProgressSeries:
    """One probe run: its highest measured frequency, lowest phase."""
    freq = max(freqs, key=_freq_key)
    return freqs[freq][min(freqs[freq])]


def probe_bank(
    md: MachineData, channels: Sequence[str], T: int
) -> tuple[tuple[str, ...], NDArray[np.float32]]:
    """Probe rows of one machine as ``(names, (L, C, T) float32)``.

    ``names`` is lexicographically sorted and fixes the row order.  ``channels``
    fixes the column order and must match the series' channel count; every probe
    series must already be exactly ``T`` wide.
    """
    names = tuple(sorted(md.probe_library))
    values = np.zeros((len(names), len(channels), T), dtype=np.float32)
    for row, name in enumerate(names):
        series = _pick_probe(md.probe_library[name])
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
