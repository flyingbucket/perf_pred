"""Core data schemas for the perf_pred data DAG.

Dependency direction::

    channels (leaf)
        ^
    schemas (this module)
        ^
    npz_io / features / progress / prep / probe_library
        ^
    corpus / micro_adapter / dataset
        ^
    audit / training

``schemas`` is intentionally free of IO.  A schema owns only the derived data
that needs no external state; every cross-schema conversion lives in the stage
module that performs it (for example ``progress.progress_from_parquet`` and
``dataset.pairs_from_manifest``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
"""Convenience alias; all arrays in the pipeline are float64 unless noted."""


class ManifestEntry(TypedDict):
    """One (benchmark, size) pair inside a Manifest.

    ``src_run_ids`` are ``magi_tp`` run ids, ``dst_run_ids`` are
    ``magi_desktop`` run ids.  ``dropped_reason`` is ``None`` for usable pairs.
    """

    benchmark: str
    size: str
    workload_class: str
    src_run_ids: dict[str, str]
    dst_run_ids: dict[str, str]
    dropped_reason: str | None


@dataclass
class Manifest:
    """Processed-tree manifest: the output of ``prep.build_manifest``."""

    pairs: list[ManifestEntry] = field(default_factory=list)


@dataclass(frozen=True, eq=False)
class ProgressSeries:
    """One run reparameterized onto an equal-instruction progress axis.

    ``rates`` is ``(C, T)`` events per retired instruction in each progress
    bin.  ``T`` may be 1024 for spec/hybrid series or 64 for probe series.
    """

    rates: FloatArray

    def log_input(self) -> FloatArray:
        """(C, T): log1p per-instruction rates, one row per channel."""
        return np.log1p(self.rates)


@dataclass(frozen=True, eq=False)
class MachineData:
    """One machine's collected data, keyed by benchmark, frequency and phase.

    ``data[bench][freq][phase]`` is a spec or hybrid series; the same lookup in
    ``probe_library`` yields probe series.  ``static`` is the machine's static
    hardware vector.
    """

    machine: str
    data: dict[str, dict[str, dict[int, ProgressSeries]]]
    static: FloatArray
    probe_library: dict[str, dict[str, dict[int, ProgressSeries]]]


@dataclass(frozen=True, eq=False)
class Pair:
    """A source/destination big-program pair, ready for tensorization."""

    src: ProgressSeries
    dst: ProgressSeries
    cond: FloatArray  # (48,) raw concat of source and destination static vectors
    benchmark: str
    role: str


@dataclass(eq=False)
class SeriesPair:
    """A source/destination micro or hybrid pair loaded from npz."""

    src: ProgressSeries
    dst: ProgressSeries
    bench: str
    src_meta: dict[str, Any]
    dst_meta: dict[str, Any]

    @property
    def shares(self) -> dict[str, float]:
        return self.src_meta.get("shares") or {}
