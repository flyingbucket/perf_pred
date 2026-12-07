"""Task 4 tests: pair dataset, benchmark split, masks."""

from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.data.dataset import (
    load_pairs,
    model_input,
    pair_mask,
    split_by_benchmark,
)
from perf_pred.data.prep import CHANNELS, TARGET_CHANNELS, build_manifest
from perf_pred.data.reparam import ProgressSeries

PROCESSED = Path("data/processed")


def _ps(seed: int) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (7, 128)),
        durations=np.full(128, 1.5),
        i_total=1e11,
        coverage=np.ones((7, 128)),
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
    assert model_input(p.src).shape == (8, 128)


def test_load_pairs_direction_tp_to_desktop():
    from perf_pred.data.static_feats import vector

    m = build_manifest(PROCESSED)
    p = load_pairs(m, PROCESSED, T=128)[0]
    assert p.src.meta["machine"] == "magi_tp"
    assert p.dst.meta["machine"] == "magi_desktop"
    assert np.allclose(p.cond[:20], vector(Path("data/machines/magi_tp/static.toml")))


def test_pair_micros_loaded_and_missing_zero(tmp_path):
    import json

    from perf_pred.data.micros import GROUPS

    bench = "505.mcf_r"
    mroot = tmp_path / "micros"
    mdir = mroot / bench / "m1"
    mdir.mkdir(parents=True)
    t0 = 1_000_000_000
    for group, evs in [
        ("base", CHANNELS[:4]),
        ("cache", CHANNELS[4:6]),
        ("tlb", CHANNELS[6:]),
    ]:
        rows = [
            {
                "machine": "magi_desktop",
                "spec_config": "micro",
                "benchmark": "micro",
                "size": "ref",
                "run_id": f"micro_m1_{group}",
                "event_group": group,
                "timestamp_mono_ns": t0 + j * 100_000_000,
                "event": ev,
                "value": 1000,
                "unit": "",
                "enabled_ns": 100_000_000,
                "running_ns": 100_000_000,
                "enabled_pct": 100.0,
            }
            for ev in evs
            for j in range(200)
        ]
        pl.DataFrame(rows).write_parquet(mdir / f"{group}.parquet")
    (mdir / "meta.json").write_text(
        json.dumps({"micro_id": "m1", "status": "valid", "duration_s": 20.0})
    )
    (mroot / bench / "manifest.json").write_text(json.dumps({"micros": ["m1"]}))
    m = build_manifest(PROCESSED)
    pairs = load_pairs(m, PROCESSED, T=128, micro_root=mroot)
    with_m = [p for p in pairs if p.benchmark == bench][0]
    without = [p for p in pairs if p.benchmark != bench][0]
    assert with_m.micros.shape == (1, 7, 32)
    assert without.micros.shape == (0, 7, 32)


def test_pair_mask_targets_six_channels_and_holes():
    ps = _ps(1)
    ps.coverage[CHANNELS.index("dtlb-load-misses:u"), 5] = 0.5
    mask = pair_mask(ps)
    assert mask.shape == (6, 128)
    assert mask[TARGET_CHANNELS.index("dtlb-load-misses:u"), 5] == 0
    assert mask.sum() == 6 * 128 - 1
