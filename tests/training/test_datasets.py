"""Torch dataset adapters: sample schema, targets, collate, seeded loader."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from perf_pred.data.channels import CHANNELS
from perf_pred.data.schemas import Pair, ProgressSeries, SeriesPair
from perf_pred.training.datasets import (
    PairDataset,
    collate,
    condition_vector,
    full_batch,
    loader,
    normalize_cond,
)


def _series(seed: int, t: int = 32) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (len(CHANNELS), t)),
        i_total=1e10,
        coverage=np.ones((len(CHANNELS), t)),
        meta={},
    )


def _pair(i: int, t: int = 32) -> Pair:
    return Pair(
        src=_series(i, t),
        dst=_series(i + 100, t),
        cond=np.arange(40.0),
        benchmark=f"bench{i % 2}",
        size="ref" if i % 2 == 0 else "test",
    )


def _series_pair(i: int, shares: dict | None = None) -> SeriesPair:
    return SeriesPair(
        src=_series(i),
        dst=_series(i + 100),
        bench=f"hybrid_cfg{i:03d}_r",
        src_meta={"shares": shares or {}},
        dst_meta={},
    )


def _probes() -> np.ndarray:
    return np.random.default_rng(0).uniform(1, 5, (3, len(CHANNELS), 32))


def _lib() -> dict:
    return {
        "n": 3,
        "probes": [
            {"function": "chase"},
            {"function": "fma"},
            {"function": "tt_chained"},
        ],
    }


def test_sample_schema_and_shapes():
    ds = PairDataset([_pair(i) for i in range(4)], condition_vector(), probes=_probes())
    s = ds[0]
    assert set(s) == {"x", "cond", "gr", "mask", "target", "probes"}
    assert tuple(s["x"].shape) == (len(CHANNELS), 32)
    assert tuple(s["gr"].shape) == (6, 32)
    assert tuple(s["probes"].shape) == (3, len(CHANNELS), 32)
    assert torch.isclose(s["target"].sum(), torch.tensor(1.0))


def test_target_follows_composition_shares():
    ds = PairDataset(
        [_series_pair(0, {"chase": 1.0})],
        condition_vector(),
        probes=_probes(),
        library=_lib(),
    )
    assert torch.allclose(ds[0]["target"], torch.tensor([1.0, 0.0, 0.0]))


def test_target_is_uniform_without_shares():
    ds = PairDataset(
        [_series_pair(0)], condition_vector(), probes=_probes(), library=_lib()
    )
    assert torch.allclose(ds[0]["target"], torch.full((3,), 1 / 3))


def test_collate_keeps_one_probe_bank():
    ds = PairDataset([_pair(i) for i in range(4)], condition_vector(), probes=_probes())
    batch = collate([ds[i] for i in range(4)])
    assert tuple(batch["x"].shape) == (4, len(CHANNELS), 32)
    assert tuple(batch["target"].shape) == (4, 3)
    assert tuple(batch["probes"].shape) == (3, len(CHANNELS), 32)


def test_loader_shuffle_is_seeded_and_complete():
    ds = PairDataset([_pair(i) for i in range(6)], condition_vector(), probes=_probes())
    a = [int(b["x"].sum()) for b in loader(ds, 2, shuffle=True, seed=7)]
    b = [int(b["x"].sum()) for b in loader(ds, 2, shuffle=True, seed=7)]
    assert a == b
    assert len(a) == 3


def test_full_batch_matches_collate():
    ds = PairDataset([_pair(i) for i in range(3)], condition_vector(), probes=_probes())
    batch = full_batch(ds)
    assert torch.equal(batch["x"], collate([ds[i] for i in range(3)])["x"])


def test_normalize_cond_keeps_constant_pattern():
    a = normalize_cond(np.array([1.0, 2.0, 4.0, 8.0]))
    b = normalize_cond(np.array([1.0, 2.0, 4.0, 8.0]))
    assert np.allclose(a, b) and np.abs(a).sum() > 0 and abs(a.mean()) < 1e-9


def test_collate_rejects_mixed_series_widths():
    narrow = PairDataset([_pair(0, 32)], condition_vector(), probes=_probes())
    wide = PairDataset([_pair(1, 64)], condition_vector(), probes=_probes())
    with pytest.raises(ValueError, match="mixes series widths"):
        collate([narrow[0], wide[0]])
