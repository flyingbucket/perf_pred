"""Task 1 tests: repeat collapse, quality gate, manifest drops."""

from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.data.channels import CHANNELS
from perf_pred.data.prep import build_manifest, quality_gate, select_run

PROCESSED = Path("data/processed")


def make_df(
    null_frac: float = 0.0, enabled_zero: bool = False, n: int = 100
) -> pl.DataFrame:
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


def test_quality_gate_rejects_runs_too_short_for_progress_bins():
    assert quality_gate(make_df(null_frac=0.0), CHANNELS) is True
    # 140 rows over 1.9 s: below both MIN_RUN_ROWS and MIN_RUN_SPAN_S.
    assert quality_gate(make_df(null_frac=0.0, n=20), CHANNELS) is False


def test_quality_gate_scales_min_rows_with_bins():
    df = make_df(null_frac=0.0, n=200)  # 20 s, 1400 rows across 7 channels
    assert quality_gate(df, CHANNELS, min_rows=2048) is False
    assert quality_gate(df, CHANNELS, min_rows=1024) is True


def test_manifest_reads_train_and_drops_sparse_train_runs():
    bins = {"ref": 1024, "train": 1024}
    m = build_manifest(
        PROCESSED, sizes=("ref", "train"), bins=bins, min_rows_per_bin=2.0
    )
    kept = {(p["benchmark"], p["size"]) for p in m.pairs if not p["dropped_reason"]}
    assert ("557.xz_r", "ref") in kept
    assert ("548.exchange2_r", "train") in kept
    assert ("511.povray_r", "train") not in kept
    assert {s for _, s in kept} == {"ref", "train"}


def test_manifest_keeps_pairs_with_irrelevant_groups():
    m = build_manifest(PROCESSED)
    kept = {(p["benchmark"], p["size"]) for p in m.pairs if not p["dropped_reason"]}
    assert ("511.povray_r", "ref") in kept
    assert ("557.xz_r", "ref") in kept
    assert ("511.povray_r", "test") not in kept


def test_pop2_marked_speed_single():
    m = build_manifest(PROCESSED)
    p = [p for p in m.pairs if p["benchmark"] == "628.pop2_s"][0]
    assert p["workload_class"] == "speed_single"


def test_manifest_drops_short_test_runs():
    """SPEC "test" inputs finish in milliseconds; only long ones can be binned."""
    m = build_manifest(PROCESSED)
    kept = {(p["benchmark"], p["size"]) for p in m.pairs if not p["dropped_reason"]}
    dropped = {(p["benchmark"], p["size"]) for p in m.pairs if p["dropped_reason"]}
    assert len(kept) == 26
    assert {s for _, s in dropped} == {"test"}
    # x264/cam4 test runs last 11-27 s and stay usable.
    assert ("525.x264_r", "test") in kept
    assert ("527.cam4_r", "test") in kept
    for bad in ("500.perlbench_r", "502.gcc_r", "520.omnetpp_r", "628.pop2_s"):
        assert (bad, "test") in dropped


def test_manifest_cache_avoids_reparsing(tmp_path, monkeypatch):
    if not PROCESSED.exists():
        import pytest

        pytest.skip("processed corpus not present")
    import perf_pred.data.prep as prep

    first = build_manifest(PROCESSED, sizes=("ref",), bins={"ref": 128}, cache_dir=tmp_path)
    calls = []
    real = prep.pl.read_parquet

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(prep.pl, "read_parquet", counting)
    second = build_manifest(PROCESSED, sizes=("ref",), bins={"ref": 128}, cache_dir=tmp_path)
    assert calls == []
    assert first.pairs == second.pairs


def test_manifest_cache_key_tracks_the_bin_count(tmp_path):
    if not PROCESSED.exists():
        import pytest

        pytest.skip("processed corpus not present")
    a = build_manifest(PROCESSED, sizes=("ref",), bins={"ref": 64}, cache_dir=tmp_path)
    b = build_manifest(PROCESSED, sizes=("ref",), bins={"ref": 128}, cache_dir=tmp_path)
    assert [m.name for m in (tmp_path / "manifest").glob("*.json")] != []
    assert len(list((tmp_path / "manifest").glob("*.json"))) == 2
    assert a.pairs == b.pairs  # same pairs, different quality gate
