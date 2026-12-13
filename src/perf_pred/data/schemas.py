from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

type Rates = NDArray[np.float32]
"""事件率。所有 ProgressSeries.rates 都是 float32。"""

type FloatArray = NDArray[np.float64]
"""静态向量与条件向量。保持 float64，避免 z-score 精度损失。"""

type SeriesTree = dict[str, dict[str, dict[int, ProgressSeries]]]
"""bench/name -> freq -> phase -> ProgressSeries。"""


@dataclass(frozen=True, eq=False)
class ProgressSeries:
    rates: Rates
    instructions: float = 0.0
    """Retired instructions in the whole series; 0.0 when unknown."""

    def __post_init__(self) -> None:
        rates = np.asarray(self.rates, dtype=np.float32)
        if rates.ndim != 2 or rates.shape[0] < 1 or rates.shape[1] < 1:
            raise ValueError(
                f"rates must be a non-empty (C, T) array, got {rates.shape}"
            )
        instructions = float(self.instructions)
        if instructions < 0.0:
            raise ValueError(
                f"instructions must be non-negative, got {instructions}"
            )
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "instructions", instructions)

    @property
    def channels(self) -> int:
        return self.rates.shape[0]

    @property
    def bins(self) -> int:
        return self.rates.shape[1]

    def log_input(self) -> Rates:
        return np.log1p(self.rates)


@dataclass(frozen=True, eq=False)
class ProbeLibrary:
    series: SeriesTree = field(default_factory=dict)

    def __getitem__(self, name: str) -> dict[str, dict[int, ProgressSeries]]:
        return self.series[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.series)

    def __len__(self) -> int:
        return len(self.series)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.series))

    def frequencies(self, name: str) -> tuple[str, ...]:
        return tuple(sorted(self.series[name]))

    def phases(self, name: str, freq: str) -> tuple[int, ...]:
        return tuple(sorted(self.series[name][freq]))

    def at(self, name: str, freq: str, phase: int) -> ProgressSeries | None:
        return self.series.get(name, {}).get(freq, {}).get(phase)


STATIC_DIM = 20
"""静态硬件向量维度。features.FEATURE_ORDER 必须与之相等。"""

COND_DIM = 3 * STATIC_DIM
"""条件向量维度：[z(src), z(dst), z(dst) - z(src)]。"""


@dataclass(frozen=True, eq=False)
class MachineData:
    machine: str
    data: SeriesTree
    static: FloatArray
    probe_library: ProbeLibrary = field(default_factory=ProbeLibrary)

    def __post_init__(self) -> None:
        if not self.machine:
            raise ValueError("machine id must not be empty")
        static = np.asarray(self.static, dtype=np.float64)
        if static.shape != (STATIC_DIM,):
            raise ValueError(
                f"static must have shape ({STATIC_DIM},), got {static.shape}"
            )
        object.__setattr__(self, "static", static)


@dataclass(frozen=True, eq=False)
class Pair:
    """One raw src/dst sample; static/cond assembly belongs to the pipeline."""

    src_rate: Rates
    dst_rate: Rates
    src_machine: str
    dst_machine: str
    bench_name: str
    src_freq_float: float
    dst_freq_float: float
    src_phase: int = 0
    dst_phase: int = 0

    def __post_init__(self) -> None:
        for name in ("src_rate", "dst_rate"):
            rates = np.asarray(getattr(self, name), dtype=np.float32)
            if rates.ndim != 2 or rates.shape[0] < 1 or rates.shape[1] < 1:
                raise ValueError(
                    f"{name} must be a non-empty (C, T) array, got {rates.shape}"
                )
            object.__setattr__(self, name, rates)
        for name in ("src_freq_float", "dst_freq_float"):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
            object.__setattr__(self, name, value)
        if not self.src_machine or not self.dst_machine:
            raise ValueError("src_machine and dst_machine must be non-empty")
        if not self.bench_name:
            raise ValueError("bench_name must be non-empty")
