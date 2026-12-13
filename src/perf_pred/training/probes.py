"""Probe tensors assembled from one machine's ``ProbeLibrary``.

Pairing emits raw samples; turning a machine's probe runs into a fixed
``(L, C, T)`` tensor is dataset work.  Nothing here changes ``MachineData``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from perf_pred.data.schemas import MachineData, ProgressSeries
from perf_pred.pairing import freq_ghz


def _pick_probe(library, name: str) -> ProgressSeries:
    """One probe run: its highest measured frequency, lowest phase."""
    freqs = library.frequencies(name)
    if not freqs:
        raise ValueError(f"probe {name!r} has no frequency")
    freq = max(freqs, key=freq_ghz)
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
