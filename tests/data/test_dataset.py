"""Task 4 tests: pair dataset, benchmark split, masks."""

from pathlib import Path

import numpy as np

from perf_pred.data.dataset import (
    load_pairs,
    model_input,
    pair_mask,
    split_by_benchmark,
)
from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.data.prep import build_manifest
from perf_pred.data.reparam import ProgressSeries
from perf_pred.data.schemas import Manifest

PROCESSED = Path("data/processed")


def _ps(seed: int) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (len(CHANNELS), 128)),
        i_total=1e11,
        coverage=np.ones((len(CHANNELS), 128)),
        meta={},
    )


def fake_pairs(n: int):
    from perf_pred.data.dataset import Pair

    return [
        Pair(
            src=_ps(i),
            dst=_ps(i + 100),
            cond=np.zeros(40),
            benchmark=f"b{i:02d}",
            size="ref",
        )
        for i in range(n)
    ]


def fake_pairs_with_sizes():
    from perf_pred.data.dataset import Pair

    ps = []
    for i in range(20):
        for size in ("ref", "test"):
            ps.append(
                Pair(
                    src=_ps(i),
                    dst=_ps(i + 100),
                    cond=np.zeros(40),
                    benchmark=f"b{i:02d}",
                    size=size,
                )
            )
    return ps


def test_split_no_benchmark_leakage():
    tr, te = split_by_benchmark(fake_pairs(24), n_test=6, seed=42)
    assert {p.benchmark for p in tr}.isdisjoint({p.benchmark for p in te})
    assert len({p.benchmark for p in te}) == 6


def test_same_benchmark_sizes_stay_together():
    tr, te = split_by_benchmark(fake_pairs_with_sizes(), n_test=6, seed=42)
    for b in {p.benchmark for p in te}:
        assert all(p.benchmark != b for p in tr)


def test_cond_dim_and_input_channels():
    m = build_manifest(PROCESSED)
    p = load_pairs(m, PROCESSED, T=128)[0]
    assert p.cond.shape == (40,)
    assert model_input(p.src).shape == (len(CHANNELS), 128)


def test_load_pairs_direction_tp_to_desktop():
    from perf_pred.data.static_feats import vector

    m = build_manifest(PROCESSED)
    p = load_pairs(m, PROCESSED, T=128)[0]
    assert p.src.meta["machine"] == "magi_tp"
    assert p.dst.meta["machine"] == "magi_desktop"
    assert np.allclose(p.cond[:20], vector(Path("data/machines/magi_tp/static.toml")))


def test_pairs_use_per_size_bins():
    bins = {"ref": 64, "test": 32, "train": 48}
    m = build_manifest(
        PROCESSED, sizes=("ref", "test"), bins=bins, min_rows_per_bin=0.0
    )
    ref = [p for p in m.pairs if p["size"] == "ref" and not p["dropped_reason"]][0]
    one = Manifest(pairs=[ref])
    p = load_pairs(one, PROCESSED, bins=bins)[0]
    assert model_input(p.src).shape == (len(CHANNELS), 64)
    assert model_input(p.dst).shape == (len(CHANNELS), 64)


def test_pair_mask_targets_six_channels_and_holes():
    ps = _ps(1)
    ps.coverage[CHANNELS.index("dtlb-load-misses:u"), 5] = 0.5
    mask = pair_mask(ps)
    assert mask.shape == (6, 128)
    assert mask[TARGET_CHANNELS.index("dtlb-load-misses:u"), 5] == 0
    assert mask.sum() == 6 * 128 - 1
