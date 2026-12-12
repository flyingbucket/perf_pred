"""Pairing tests: matching, condition arithmetic and probe bank layout."""

from dataclasses import replace

import numpy as np
import pytest

from perf_pred.data.features import FEATURE_ORDER
from perf_pred.data.schemas import MachineData, ProgressSeries
from perf_pred.pairing import (
    STATIC_FEATURES,
    cond_pair,
    fit_cond_stats,
    freq_pick,
    pairs,
    probe_bank,
)


def _ps(t: int = 4, c: int = 1, value: float = 1.0) -> ProgressSeries:
    return ProgressSeries(rates=np.full((c, t), value, dtype=np.float32))


def _md(machine: str, data: dict) -> MachineData:
    return MachineData(
        machine=machine, data=data, static=np.zeros(16), probe_library={}
    )


def test_static_features_is_the_full_feature_order():
    assert STATIC_FEATURES == FEATURE_ORDER
    assert len(STATIC_FEATURES) == 16


def test_pairs_match_on_bench_and_phase_only():
    src = _md("magi_tp", {"500.perlbench_r": {"4.2GHz": {0: _ps()}}})
    dst = _md("magi_desktop", {"500.perlbench_r": {"4.8GHz": {0: _ps()}}})
    got = pairs(
        src, dst, phases={0: "train"}, stats=fit_cond_stats([src.static, dst.static])
    )
    assert len(got) == 1 and got[0].role == "train"


def test_missing_counterpart_is_skipped():
    src = _md("magi_tp", {"500.perlbench_r": {"4.2GHz": {0: _ps()}}})
    other = _md("magi_desktop", {})
    assert (
        pairs(
            src,
            other,
            phases={0: "train"},
            stats=fit_cond_stats([src.static, other.static]),
        )
        == []
    )


def test_cond_is_48_dim_and_encodes_difference():
    stats = fit_cond_stats([np.ones(16), np.zeros(16)])
    c = cond_pair(np.ones(16), np.zeros(16), stats)
    assert c.shape == (48,)
    assert np.allclose(c[32:], c[16:32] - c[:16])


def test_cond_z_scores_with_fitted_stats():
    stats = fit_cond_stats([np.ones(16), np.zeros(16)])
    c = cond_pair(np.ones(16), np.zeros(16), stats)
    assert np.allclose(c[:16], 1.0)
    assert np.allclose(c[16:32], -1.0)
    assert np.allclose(c[32:], -2.0)


def test_fit_cond_stats_floors_a_zero_std():
    stats = fit_cond_stats([np.ones(16), np.ones(16)])
    assert np.all(stats.std > 0)


def test_freq_policy_picks_max_by_default():
    md = _md("x86_server", {"b1": {"1.0GHz": {0: _ps()}, "3.0GHz": {0: _ps()}}})
    assert freq_pick(md, "b1") == "3.0GHz"


def test_freq_is_compared_numerically_not_lexicographically():
    md = _md("x86_server", {"b1": {"4.9GHz": {0: _ps()}, "4.10GHz": {0: _ps()}}})
    assert freq_pick(md, "b1") == "4.10GHz"


def test_freq_min_policy():
    md = _md("x86_server", {"b1": {"4.9GHz": {0: _ps()}, "4.10GHz": {0: _ps()}}})
    assert freq_pick(md, "b1", "min") == "4.9GHz"


def test_unknown_freq_policy_raises():
    md = _md("x86_server", {"b1": {"1.0GHz": {0: _ps()}}})
    with pytest.raises(ValueError, match="median"):
        freq_pick(md, "b1", "median")


def test_pairs_only_emit_configured_phases_in_sorted_order():
    src = _md("magi_tp", {"b": {"4.2GHz": {2: _ps(), 0: _ps(), 1: _ps()}}})
    dst = _md("magi_desktop", {"b": {"4.8GHz": {2: _ps(), 0: _ps(), 1: _ps()}}})
    stats = fit_cond_stats([src.static, dst.static])
    got = pairs(src, dst, phases={2: "test", 0: "train"}, stats=stats)
    assert [(p.benchmark, p.role) for p in got] == [("b", "train"), ("b", "test")]


def test_pairs_are_sorted_by_benchmark_then_phase():
    src = _md(
        "magi_tp",
        {"b": {"4.2GHz": {0: _ps()}}, "a": {"4.2GHz": {0: _ps(), 1: _ps()}}},
    )
    dst = _md(
        "magi_desktop",
        {"b": {"4.8GHz": {0: _ps()}}, "a": {"4.8GHz": {0: _ps(), 1: _ps()}}},
    )
    stats = fit_cond_stats([src.static, dst.static])
    got = pairs(src, dst, phases={0: "train", 1: "test"}, stats=stats)
    assert [(p.benchmark, p.role) for p in got] == [
        ("a", "train"),
        ("a", "test"),
        ("b", "train"),
    ]


def test_pair_cond_comes_from_cond_pair_of_the_statics():
    src = _md("magi_tp", {"b": {"4.2GHz": {0: _ps()}}})
    dst = _md("magi_desktop", {"b": {"4.8GHz": {0: _ps()}}})
    src = replace(src, static=np.arange(16, dtype=float))
    dst = replace(dst, static=np.arange(16, dtype=float)[::-1].copy())
    stats = fit_cond_stats([src.static, dst.static])
    (pair,) = pairs(src, dst, phases={0: "train"}, stats=stats)
    assert np.allclose(pair.cond, cond_pair(src.static, dst.static, stats))


def test_probe_bank_is_name_sorted():
    md = _md("magi_tp", {})
    md = replace(
        md,
        probe_library={
            "tt_chained": {"4.2GHz": {0: _ps()}},
            "chase_dram": {"4.2GHz": {0: _ps()}},
        },
    )
    names, bank = probe_bank(md, ["cycles:u"], 4)
    assert names == ("chase_dram", "tt_chained") and bank.shape == (2, 1, 4)


def test_probe_bank_uses_channel_count_and_is_float32():
    md = _md("magi_tp", {})
    md = replace(
        md,
        probe_library={"chase_dram": {"4.2GHz": {0: _ps(t=6, c=3, value=2.0)}}},
    )
    names, bank = probe_bank(md, ["cycles:u", "branches:u", "l1-dcache-loads:u"], 6)
    assert names == ("chase_dram",)
    assert bank.dtype == np.float32 and bank.shape == (1, 3, 6)
    assert np.allclose(bank, 2.0)


def test_probe_bank_rejects_width_mismatch():
    md = _md("magi_tp", {})
    md = replace(md, probe_library={"chase_dram": {"4.2GHz": {0: _ps(t=5)}}})
    with pytest.raises(ValueError, match="chase_dram.*5.*4"):
        probe_bank(md, ["cycles:u"], 4)


def test_probe_bank_rejects_channel_count_mismatch():
    md = _md("magi_tp", {})
    md = replace(md, probe_library={"chase_dram": {"4.2GHz": {0: _ps(t=4, c=2)}}})
    with pytest.raises(ValueError, match="chase_dram.*2.*1"):
        probe_bank(md, ["cycles:u"], 4)


def test_empty_probe_library_is_an_empty_bank():
    names, bank = probe_bank(_md("magi_tp", {}), ["cycles:u"], 4)
    assert names == () and bank.shape == (0, 1, 4)
