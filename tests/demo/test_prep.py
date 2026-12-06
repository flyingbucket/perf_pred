"""Task 1 tests: repeat collapse, quality gate, manifest drops."""
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.demo.prep import (
    CHANNELS,
    build_manifest,
    quality_gate,
    select_run,
)

PROCESSED = Path("data/processed")


def make_df(null_frac: float = 0.0, enabled_zero: bool = False, n: int = 100) -> pl.DataFrame:
    rows = []
    t0 = 1_000_000_000
    for ei, ev in enumerate(CHANNELS):
        for j in range(n):
            null = (j % max(1, round(1 / null_frac)) == 0) if null_frac > 0 else False
            en = 0 if (enabled_zero and null) else 100_000_000
            rows.append(
                {
                    "machine": "m",
                    "spec_config": "c",
                    "benchmark": "b",
                    "size": "ref",
                    "run_id": "batch_rate_single_ref_g_r01",
                    "event_group": "g",
                    "timestamp_mono_ns": t0 + j * 100_000_000,
                    "event": ev,
                    "value": None if null else 1000 + ei,
                    "unit": "",
                    "enabled_ns": en,
                    "running_ns": en,
                    "enabled_pct": 100.0 if en else 0.0,
                }
            )
    return pl.DataFrame(rows)


def test_select_run_prefers_r01_and_collapses_multi():
    ids = ["b_cache_r03", "b_cache_r01"]
    assert select_run(ids) == "b_cache_r01"


def test_select_run_accepts_single_other_index():
    assert select_run(["b_cache_r03"]) == "b_cache_r03"


def test_quality_gate_rejects_not_counted_run():
    df = make_df(null_frac=0.7, enabled_zero=True)
    assert quality_gate(df, CHANNELS) is False


def test_quality_gate_bridges_small_nulls():
    df = make_df(null_frac=0.02, enabled_zero=False)
    assert quality_gate(df, CHANNELS) is True


def test_quality_gate_tolerates_few_enabled_zero_rows():
    df = make_df(null_frac=0.0, enabled_zero=False)
    zero = pl.int_range(pl.len()) < 2
    df = df.with_columns(
        pl.when(zero).then(0).otherwise(pl.col("enabled_ns")).alias("enabled_ns"),
        pl.when(zero).then(0).otherwise(pl.col("running_ns")).alias("running_ns"),
    )
    assert quality_gate(df, CHANNELS) is True


def test_manifest_keeps_pairs_with_irrelevant_groups():
    m = build_manifest(PROCESSED)
    kept = {(p["benchmark"], p["size"]) for p in m.pairs if not p["dropped_reason"]}
    assert ("511.povray_r", "test") in kept
    assert ("557.xz_r", "ref") in kept


def test_pop2_marked_speed_single():
    m = build_manifest(PROCESSED)
    p = [p for p in m.pairs if p["benchmark"] == "628.pop2_s"][0]
    assert p["workload_class"] == "speed_single"


def test_manifest_drops_known_bad_pairs():
    m = build_manifest(PROCESSED)
    dropped = {(p["benchmark"], p["size"]) for p in m.pairs if p["dropped_reason"]}
    assert dropped == {
        ("500.perlbench_r", "test"),
        ("520.omnetpp_r", "test"),
        ("628.pop2_s", "test"),
    }
    assert len([p for p in m.pairs if not p["dropped_reason"]]) == 45
