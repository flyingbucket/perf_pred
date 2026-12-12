"""Torch dataset adapters: pair samples, uniform targets, collate, seeded loader."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from perf_pred.data.schemas import Pair, ProgressSeries
from perf_pred.training.datasets import (
    PairDataset,
    collate,
    full_batch,
    loader,
    slice_batch,
)

CHANNELS = 6


def _series(seed: int, t: int = 32) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(rates=rng.uniform(1, 10, (CHANNELS, t)))


def _pair(i: int, t: int = 32) -> Pair:
    return Pair(
        src=_series(i, t),
        dst=_series(i + 100, t),
        cond=np.arange(48.0) * (i + 1),
        benchmark=f"bench{i % 2}",
        role="ref" if i % 2 == 0 else "test",
    )


def _probes(n: int = 3) -> np.ndarray:
    return np.random.default_rng(0).uniform(1, 5, (n, CHANNELS, 32))


def test_sample_schema_and_shapes():
    ds = PairDataset([_pair(i) for i in range(4)], probes=_probes())
    s = ds[0]
    assert set(s) == {"x", "cond", "gr", "probes", "target"}
    assert tuple(s["x"].shape) == (CHANNELS, 32)
    assert tuple(s["gr"].shape) == (CHANNELS, 32)
    assert tuple(s["cond"].shape) == (48,)
    assert tuple(s["probes"].shape) == (3, CHANNELS, 32)
    assert "mask" not in s
    assert torch.isclose(s["target"].sum(), torch.tensor(1.0))


def test_sample_without_probes_has_no_target():
    ds = PairDataset([_pair(0)])
    assert set(ds[0]) == {"x", "cond", "gr"}


def test_x_is_log_input_of_the_source():
    pair = _pair(0)
    assert torch.allclose(
        PairDataset([pair])[0]["x"],
        torch.as_tensor(pair.src.log_input(), dtype=torch.float32),
    )


def test_gr_is_every_destination_channel():
    pair = _pair(0)
    assert torch.allclose(
        PairDataset([pair])[0]["gr"],
        torch.as_tensor(pair.dst.rates, dtype=torch.float32),
    )


def test_cond_comes_from_each_pair():
    a, b = _pair(0), _pair(1)
    ds = PairDataset([a, b])
    assert torch.allclose(ds[0]["cond"], torch.as_tensor(a.cond, dtype=torch.float32))
    assert not torch.equal(ds[0]["cond"], ds[1]["cond"])


def test_target_is_uniform():
    ds = PairDataset([_pair(0)], probes=_probes())
    assert torch.allclose(ds[0]["target"], torch.full((3,), 1 / 3))


def test_dataset_takes_no_cond_or_library_argument():
    params = inspect.signature(PairDataset).parameters
    assert "cond" not in params and "library" not in params


def test_batch_has_no_mask_and_pair_cond():
    pairs = [_pair(0), _pair(1)]
    batch = next(iter(DataLoader(PairDataset(pairs), batch_size=2)))
    assert "mask" not in batch
    assert tuple(batch["cond"].shape) == (2, 48)
    assert not torch.equal(batch["cond"][0], batch["cond"][1])


def test_collate_keeps_one_probe_bank():
    ds = PairDataset([_pair(i) for i in range(4)], probes=_probes())
    batch = collate([ds[i] for i in range(4)])
    assert tuple(batch["x"].shape) == (4, CHANNELS, 32)
    assert tuple(batch["cond"].shape) == (4, 48)
    assert tuple(batch["gr"].shape) == (4, CHANNELS, 32)
    assert tuple(batch["target"].shape) == (4, 3)
    assert tuple(batch["probes"].shape) == (3, CHANNELS, 32)


def test_loader_shuffle_is_seeded_and_complete():
    ds = PairDataset([_pair(i) for i in range(6)], probes=_probes())
    a = [int(b["x"].sum()) for b in loader(ds, 2, shuffle=True, seed=7)]
    b = [int(b["x"].sum()) for b in loader(ds, 2, shuffle=True, seed=7)]
    assert a == b
    assert len(a) == 3


def test_full_batch_matches_collate():
    ds = PairDataset([_pair(i) for i in range(3)], probes=_probes())
    batch = full_batch(ds)
    assert torch.equal(batch["x"], collate([ds[i] for i in range(3)])["x"])


def test_slice_batch_keeps_the_probe_bank_and_drops_mask():
    ds = PairDataset([_pair(i) for i in range(3)], probes=_probes())
    full = full_batch(ds)
    one = slice_batch(full, 1)
    assert set(one) == {"x", "cond", "gr", "probes"}
    assert tuple(one["x"].shape) == (1, CHANNELS, 32)
    assert tuple(one["cond"].shape) == (1, 48)
    assert tuple(one["probes"].shape) == (3, CHANNELS, 32)


def test_collate_rejects_mixed_series_widths():
    narrow = PairDataset([_pair(0, 32)], probes=_probes())
    wide = PairDataset([_pair(1, 64)], probes=_probes())
    with pytest.raises(ValueError, match="mixes series widths"):
        collate([narrow[0], wide[0]])
