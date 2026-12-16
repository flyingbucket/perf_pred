"""Dataset samples: raw static/probe arrays, per-machine probe cache, collate."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from perf_pred.data.schemas import MachineData, Pair, ProbeLibrary, ProgressSeries
from perf_pred.training.datasets import Batch, PairDataset, collate, loader

C, T, TP = 6, 16, 8
CHANNELS = tuple(f"c{i}" for i in range(C))


def _series(seed: int, width: int) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(rates=rng.uniform(0.1, 5.0, (C, width)).astype(np.float32))


def _machine(name: str, seed: int, probes: int = 2) -> MachineData:
    data = {"b0": {"3.0GHz": {0: _series(seed, T)}}}
    library = {
        f"p{i}": {"3.0GHz": {0: _series(seed + i + 1, TP)}} for i in range(probes)
    }
    return MachineData(
        machine=name,
        data=data,
        static=np.full(20, seed, dtype=np.float64),
        probe_library=ProbeLibrary(library),
    )


def _pair(seed: int, src: str, dst: str) -> Pair:
    return Pair(
        src_rate=_series(seed, T).rates,
        dst_rate=_series(seed + 10, T).rates,
        src_machine=src,
        dst_machine=dst,
        bench_name=f"b{seed}",
        src_freq_float=3.0,
        dst_freq_float=2.5,
    )


def _dataset() -> PairDataset:
    machines = {"a": _machine("a", 1), "b": _machine("b", 2)}
    pairs = [_pair(1, "a", "b"), _pair(2, "a", "b")]
    return PairDataset(pairs, machines, CHANNELS, TP)


def test_sample_carries_raw_static_and_probe():
    ds = _dataset()
    sample = ds[0]
    assert torch.allclose(sample.src_static, torch.full((20,), 1.0))
    assert sample.src_probe.shape == (2, C, TP)
    assert torch.allclose(
        sample.src_probe[0],
        torch.tensor(ds.machines["a"].probe_library.series["p0"]["3.0GHz"][0].rates),
    )
    assert torch.allclose(
        sample.src_probe[1],
        torch.tensor(ds.machines["a"].probe_library.series["p1"]["3.0GHz"][0].rates),
    )


def test_probe_bank_is_cached_per_machine():
    ds = _dataset()
    first = ds[0].src_probe
    second = ds[1].src_probe
    assert first is second
    assert set(ds._probes) == {"a", "b"}


def test_collate_shapes_and_pairs():
    batch = collate([_dataset()[i] for i in range(2)])
    assert isinstance(batch, Batch)
    assert batch.x.shape == (2, C, T)
    assert batch.src_probe.shape == (2, 2, C, TP)
    assert len(batch.pairs) == 2
    assert torch.allclose(
        batch.x[0],
        torch.log1p(torch.tensor(batch.pairs[0].src_rate, dtype=torch.float32)),
    )


def test_collate_names_the_mismatched_field():
    ds = _dataset()
    good = ds[0]
    ds2 = PairDataset(
        [_pair(3, "a", "b")],
        {"a": _machine("a", 1, probes=1), "b": _machine("b", 2, probes=1)},
        CHANNELS,
        TP,
    )
    with pytest.raises(ValueError, match="src_probe"):
        collate([good, ds2[0]])


def test_batch_to_moves_tensors_but_keeps_pairs():
    batch = collate([_dataset()[0]])
    moved = batch.to(torch.device("cpu"))
    assert moved.pairs is batch.pairs
    assert moved.x.device.type == "cpu"


def test_loader_yields_batches():
    batches = list(loader(_dataset(), 2, num_workers=0))
    assert len(batches) == 1
    assert batches[0].x.shape[0] == 2


def test_empty_collate_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        collate([])
