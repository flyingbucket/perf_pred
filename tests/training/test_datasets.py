"""Torch dataset adapters: sample schema, collate, shuffle, legacy path."""

from __future__ import annotations

import numpy as np
import torch

from perf_pred.data.schemas import Pair, ProgressSeries, SeriesPair
from perf_pred.training.datasets import (
    LegacyPairDataset,
    PairDataset,
    RankerDataset,
    collate,
    condition_vector,
    full_batch,
    loader,
    probe_weights,
)


def _series(seed: int) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (7, 32)),
        durations=np.full(32, 0.5),
        i_total=1e10,
        coverage=np.ones((7, 32)),
        meta={},
    )


def _pair(i: int) -> Pair:
    src = _series(i)
    return Pair(
        src=src,
        dst=_series(i + 100),
        cond=np.arange(40.0),
        benchmark=f"bench{i % 2}",
        size="ref" if i % 2 == 0 else "test",
        micros=np.ones((2, 7, 32)),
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
    return np.random.default_rng(0).uniform(1, 5, (3, 7, 32))


def test_pair_dataset_sample_keys_and_shapes():
    ds = PairDataset([_pair(i) for i in range(4)], condition_vector(), probes=_probes())
    s = ds[0]
    assert set(s) == {"x", "cond", "gr", "gd", "mask", "sig", "probes", "weights"}
    assert tuple(s["x"].shape) == (8, 32)
    assert tuple(s["gr"].shape) == (6, 32)
    assert tuple(s["probes"].shape) == (3, 7, 32)
    assert s["weights"].sum().item() == 1.0


def test_pair_dataset_attaches_composition_weights():
    lib = {
        "n": 3,
        "probes": [
            {"function": "chase"},
            {"function": "fma"},
            {"function": "tt_chained"},
        ],
    }
    ds = PairDataset(
        [_series_pair(0, {"chase": 1.0})],
        condition_vector(),
        probes=_probes(),
        library=lib,
    )
    w = ds[0]["weights"]
    assert w.sum().item() == 1.0
    assert w[0].item() == 1.0


def test_collate_keeps_one_probe_bank():
    ds = PairDataset([_pair(i) for i in range(4)], condition_vector(), probes=_probes())
    batch = collate([ds[i] for i in range(4)])
    assert tuple(batch["x"].shape) == (4, 8, 32)
    assert tuple(batch["probes"].shape) == (3, 7, 32)


def test_loader_shuffle_is_seeded_and_complete():
    ds = PairDataset([_pair(i) for i in range(6)], condition_vector(), probes=_probes())
    a = [int(b["x"].sum()) for b in loader(ds, 2, shuffle=True, seed=7)]
    b = [int(b["x"].sum()) for b in loader(ds, 2, shuffle=True, seed=7)]
    assert a == b
    assert len(a) == 3


def test_probe_weights_follow_composition():
    lib = {
        "n": 3,
        "probes": [
            {"function": "chase"},
            {"function": "fma"},
            {"function": "tt_chained"},
        ],
    }
    pairs = [
        _series_pair(0, {"chase": 1.0}),
        _series_pair(1, {"fma": 1.0}),
        _series_pair(2),
    ]
    w = probe_weights(pairs, lib, lib["n"])
    assert np.allclose(w[0], [1.0, 0.0, 0.0])
    assert np.allclose(w[1], [0.0, 1.0, 0.0])
    assert np.allclose(w[2], np.full(3, 1 / 3))


def test_ranker_dataset_targets_are_distributions():
    lib = {
        "n": 3,
        "probes": [
            {"function": "chase"},
            {"function": "fma"},
            {"function": "tt_chained"},
        ],
    }
    pairs = [_series_pair(i, {"chase": 1.0}) for i in range(4)]
    sig = [p.src.signature() for p in pairs]
    mean, std = np.mean(sig, axis=0), np.std(sig, axis=0) + 1e-8
    ds = RankerDataset(pairs, (mean, std), lib)
    for i in range(len(ds)):
        s = ds[i]
        assert tuple(s["sig"].shape) == (16,)
        assert torch.isclose(s["target"].sum(), torch.tensor(1.0))


def test_legacy_reverse_swaps_cond_and_drops_micros():
    p = _pair(0)
    fwd = LegacyPairDataset([p], reverse=False)
    rev = LegacyPairDataset([p], reverse=True)
    f, r = fwd[0], rev[0]
    assert torch.allclose(
        r["x"], torch.as_tensor(p.dst.model_input(), dtype=torch.float32)
    )
    assert torch.allclose(
        r["cond"],
        torch.as_tensor(
            np.concatenate([p.cond[20:], p.cond[:20]]), dtype=torch.float32
        ),
    )
    assert tuple(r["micros"].shape) == (0, 7, 32)
    assert tuple(f["micros"].shape) == (2, 7, 32)


def test_full_batch_matches_collate():
    ds = PairDataset([_pair(i) for i in range(3)], condition_vector(), probes=_probes())
    batch = full_batch(ds)
    assert torch.equal(batch["x"], collate([ds[i] for i in range(3)])["x"])
