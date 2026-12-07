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
from typing import Any, NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS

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


@dataclass(eq=False)
class ProgressSeries:
    """One run reparameterized onto an equal-instruction progress axis.

    Shapes::

        rates      (C, T)  events per second in each progress bin
        durations  (T,)    wall seconds in each progress bin
        coverage   (C, T)  fraction of bin wall time actually observed
        i_total    scalar  total per-copy instructions (progress-axis length)
        meta       dict    adapter metadata (knobs, composition, machine, ...)

    ``T`` is 32 for micro/probe series and 128 for translation/signature series.
    """

    rates: FloatArray
    durations: FloatArray
    i_total: float
    coverage: FloatArray
    meta: dict[str, Any]

    def signature(self) -> FloatArray:
        """16-d descriptor: log1p-rate mean/std (7+7) plus log-duration stats."""
        x = np.log1p(self.rates)
        return np.concatenate(
            [
                x.mean(axis=1),
                x.std(axis=1),
                [np.log(self.durations).mean(), np.log(self.durations).std()],
            ]
        ).astype(np.float64)

    def model_input(self) -> FloatArray:
        """(8, T): seven log1p rate rows plus one log duration row."""
        return np.vstack([np.log1p(self.rates), np.log(self.durations)[None, :]])

    def target_mask(self, coverage_threshold: float = 0.8) -> FloatArray:
        """(6, T) 0/1 mask over TARGET_CHANNELS; low-coverage bins are 0."""
        idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
        return (self.coverage[idx] >= coverage_threshold).astype(np.float64)


class SignatureStats(NamedTuple):
    """Standardization statistics fitted on a set of signatures."""

    mean: FloatArray
    std: FloatArray


@dataclass(eq=False)
class Pair:
    """A source/destination big-program pair, ready for tensorization."""

    src: ProgressSeries
    dst: ProgressSeries
    cond: FloatArray  # (40,) raw concat of source and destination static vectors
    benchmark: str
    size: str
    micros: FloatArray = field(
        default_factory=lambda: np.zeros((0, 7, 32))
    )  # (M, 7, 32)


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


class ProbeSpec(TypedDict, total=False):
    """One entry of the machine-level probe library."""

    name: str
    bench: str
    function: str
    note: str


class ProbeLibraryDoc(TypedDict, total=False):
    """JSON document stored at ``data/demo/probe_library.json``."""

    version: int
    probes: list[ProbeSpec]
    functions: list[str]
    n: int


class ProbeBank(NamedTuple):
    """Target-machine probe series for the model's dynamic condition.

    ``values`` is ``(L, 7, T_m)`` log1p-transformed rates.  The named tuple
    keeps the historical ``bank, missing = load_probe_bank(...)`` unpacking.
    """

    values: FloatArray
    missing: list[str]
