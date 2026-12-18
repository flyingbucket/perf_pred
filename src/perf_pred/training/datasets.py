"""Torch dataset over raw ``Pair`` samples and per-machine probe libraries.

Samples carry raw static vectors and the whole probe library of each machine.
No normalization happens here; models own it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from perf_pred.data.schemas import MachineData, Pair, ProbeLibrary
from perf_pred.pairing import freq_ghz


@dataclass(frozen=True)
class Sample:
    pair: Pair
    src_static: Tensor
    dst_static: Tensor
    src_probe: Tensor
    dst_probe: Tensor
    dst_library: ProbeLibrary | None = None


@dataclass
class Batch:
    pairs: list[Pair]
    x: Tensor
    gr: Tensor
    src_static: Tensor
    dst_static: Tensor
    src_probe: Tensor
    dst_probe: Tensor
    dst_libraries: tuple[ProbeLibrary, ...] = ()

    def to(self, device: torch.device) -> Batch:
        names = ("x", "gr", "src_static", "dst_static", "src_probe", "dst_probe")
        moved = {n: getattr(self, n).to(device, non_blocking=True) for n in names}
        return replace(self, **moved)


def _t(a: np.ndarray) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32))


def probe_bank(machine: MachineData, channels: Sequence[str], probes_t: int) -> Tensor:
    """Whole probe library as ``(L, C, Tp)``; rows sorted by probe name."""
    library, names = machine.probe_library, machine.probe_library.names()
    shape = (len(channels), probes_t)
    out = np.zeros((len(names),) + shape, dtype=np.float32)
    for row, name in enumerate(names):
        freq = max(library.frequencies(name), key=freq_ghz)
        series = library.at(name, freq, min(library.phases(name, freq)))
        if series is None or series.rates.shape != shape:
            got = None if series is None else series.rates.shape
            raise ValueError(f"probe {name!r} has shape {got}, expected {shape}")
        out[row] = series.rates
    return _t(out)


class PairDataset(Dataset):
    """``Pair`` -> raw ``Sample``; machines are shared, never copied."""

    def __init__(
        self,
        pairs: Sequence[Pair],
        machines: Mapping[str, MachineData],
        channels: Sequence[str],
        probes_t: int,
        *,
        target_probe_library: bool = False,
    ):
        self.pairs = list(pairs)
        self.machines = machines
        self.channels = tuple(channels)
        self.probes_t = int(probes_t)
        self.target_probe_library = target_probe_library
        self._empty_probe = torch.empty((0, len(channels), probes_t))
        self._probes: dict[str, Tensor] = {}

    def __len__(self) -> int:
        return len(self.pairs)

    def _probe(self, name: str) -> Tensor:
        if name not in self._probes:
            machine = self.machines[name]
            self._probes[name] = probe_bank(machine, self.channels, self.probes_t)
        return self._probes[name]

    def __getitem__(self, index: int) -> Sample:
        pair = self.pairs[index]
        src = self.machines[pair.src_machine]
        dst = self.machines[pair.dst_machine]
        return Sample(
            pair=pair,
            src_static=_t(src.static),
            dst_static=_t(dst.static),
            src_probe=self._empty_probe
            if self.target_probe_library
            else self._probe(pair.src_machine),
            dst_probe=self._empty_probe
            if self.target_probe_library
            else self._probe(pair.dst_machine),
            dst_library=dst.probe_library if self.target_probe_library else None,
        )


def _shapes(sample: Sample) -> dict[str, tuple[int, ...]]:
    return {
        "x": sample.pair.src_rate.shape,
        "gr": sample.pair.dst_rate.shape,
        "src_probe": tuple(sample.src_probe.shape),
        "dst_probe": tuple(sample.dst_probe.shape),
    }


def collate(samples: list[Sample]) -> Batch:
    """Stack every field; a shape mismatch names the field and both shapes."""
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    expected = _shapes(samples[0])
    for i, sample in enumerate(samples):
        for field, shape in _shapes(sample).items():
            if shape != expected[field]:
                raise ValueError(
                    f"sample {i} field {field!r} has shape {shape}, "
                    f"expected {expected[field]}"
                )
    stack = torch.stack
    return Batch(
        pairs=[s.pair for s in samples],
        x=stack([_t(np.log1p(s.pair.src_rate)) for s in samples]),
        gr=stack([_t(s.pair.dst_rate) for s in samples]),
        src_static=stack([s.src_static for s in samples]),
        dst_static=stack([s.dst_static for s in samples]),
        src_probe=stack([s.src_probe for s in samples]),
        dst_probe=stack([s.dst_probe for s in samples]),
        dst_libraries=tuple(
            s.dst_library for s in samples if s.dst_library is not None
        ),
    )


def loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int | None = None,
    num_workers: int = 0,
) -> DataLoader:
    generator = None
    if shuffle or seed is not None:
        generator = torch.Generator()
        generator.manual_seed(0 if seed is None else seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
