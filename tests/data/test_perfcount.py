"""PerfCount corpus: per-instruction rates, same-architecture pairing only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import perf_pred.data.perfcount as perfcount
from perf_pred.data.channels import CHANNELS
from perf_pred.data.perfcount import (
    ARCH_MACHINES,
    COND_DIM,
    STATIC_DIM,
    cond_pair,
    load_perfcount_pairs,
    pair_cover_mask,
    perfcount_index,
    perfcount_series,
    series_bundle,
    program_name,
    static_stats,
    static_vector,
    within_arch_pairs,
)

COLUMNS = {
    "cycles:u": "cpu_cycles",
    "branches:u": "branches",
    "branch-misses:u": "branch_misses",
    "l1-dcache-loads:u": "l1_dcache_loads",
    "l1-dcache-load-misses:u": "l1_dcache_load_misses",
    "dtlb-load-misses:u": "dtlb_load_misses",
}


def _csv(root: Path, machine: str, bench: str, drop: tuple[str, ...] = ()) -> Path:
    d = root / machine / "spec_2017"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"aligned_{bench}_2.0GHz_phase0.csv"
    header = ["instructions"] + [
        c for c in COLUMNS.values() if c not in {COLUMNS[x] for x in drop}
    ]
    rows = []
    for _ in range(40):
        row = [1000]
        for c in header[1:]:
            row.append(2000 if c == "cpu_cycles" else 500)
        rows.append(",".join(str(v) for v in row))
    path.write_text(",".join(header) + "\n" + "\n".join(rows) + "\n")
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "pc"
    for machine in ("x86_server", "x86_desktop_heterogeneous", "arm_server", "arm_desktop"):
        _csv(root, machine, "spec_500.perlbench_r")
    return root


def test_program_name_strips_spec_prefix():
    assert program_name("spec_500.perlbench_r") == "500.perlbench_r"
    assert program_name("dacapo_xalan") == "dacapo_xalan"


def test_within_arch_pairs_never_cross_architectures():
    machines = ("x86_server", "x86_desktop_heterogeneous", "arm_server", "arm_desktop")
    pairs = within_arch_pairs(machines)
    assert ("x86_server", "x86_desktop_heterogeneous") in pairs
    assert ("x86_desktop_heterogeneous", "x86_server") in pairs
    assert ("arm_server", "arm_desktop") in pairs
    assert ("arm_desktop", "arm_server") in pairs
    assert len(pairs) == 4
    for src, dst in pairs:
        assert src != dst


def test_perfcount_series_is_per_instruction(corpus: Path):
    path = perfcount_index("x86_server", corpus)[("spec_500.perlbench_r", "0")]
    ps = perfcount_series(path, T=8, machine="x86_server")
    assert ps.rates.shape == (len(CHANNELS), 8)
    assert np.allclose(ps.rates[CHANNELS.index("cycles:u")], 2.0)
    assert np.allclose(ps.rates[CHANNELS.index("branches:u")], 0.5)


def test_missing_channel_gets_zero_coverage(corpus: Path):
    path = _csv(corpus, "arm_server", "spec_500.perlbench_r", drop=("dtlb-load-misses:u",))
    ps = perfcount_series(path, T=8, machine="arm_server")
    ci = CHANNELS.index("dtlb-load-misses:u")
    assert np.all(ps.coverage[ci] == 0.0)


def test_pairs_are_same_arch_and_ordered(corpus: Path):
    machines = ("x86_server", "x86_desktop_heterogeneous", "arm_server", "arm_desktop")
    pairs = load_perfcount_pairs(machines, T=8, root=corpus)
    arch = {m: a for a, ms in ARCH_MACHINES.items() for m in ms}
    # Two ordered directions per architecture, and no cross-architecture pair.
    assert len(pairs) == 4
    for p in pairs:
        src, dst = p.src.meta["machine"], p.dst.meta["machine"]
        assert src != dst
        assert arch[src] == arch[dst]
        assert p.cond.shape == (COND_DIM,)
        assert p.benchmark == "500.perlbench_r"
        assert p.size == "phase0"
    assert {p.src.meta["machine"] for p in pairs} == set(machines)


def test_pair_cover_mask_intersects_coverage(corpus: Path):
    machines = ("x86_server", "arm_server", "arm_desktop")
    pairs = load_perfcount_pairs(machines, T=8, root=corpus)
    for p in pairs:
        m = pair_cover_mask(p)
        ci = CHANNELS.index("dtlb-load-misses:u")
        assert m.shape == (len(CHANNELS), 8)
        if p.src.coverage[ci].min() == 0 or p.dst.coverage[ci].min() == 0:
            assert m[ci].max() == 0


def test_static_and_cond_shapes():
    stats = static_stats(("x86_server", "magi_desktop"))
    assert static_vector("x86_server").shape == (STATIC_DIM,)
    cond = cond_pair("x86_server", "magi_desktop", stats)
    assert cond.shape == (COND_DIM,)
    assert np.all(np.isfinite(cond))


def test_series_bundle_hit_does_not_parse(corpus: Path, tmp_path: Path, monkeypatch):
    cache = tmp_path / "cache"
    first = series_bundle("x86_server", T=8, cache_dir=cache, root=corpus)

    def boom(*args, **kwargs):
        raise AssertionError("a cache hit must not parse a CSV")

    monkeypatch.setattr(perfcount, "perfcount_series", boom)
    second = series_bundle("x86_server", T=8, cache_dir=cache, root=corpus)
    assert set(first) == set(second)
    for key in first:
        assert np.allclose(first[key].rates, second[key].rates)
        assert first[key].i_total == pytest.approx(second[key].i_total)


def test_bundle_is_one_file_per_machine_and_bin_count(corpus: Path, tmp_path: Path):
    cache = tmp_path / "cache"
    series_bundle("x86_server", T=8, cache_dir=cache, root=corpus)
    assert (cache / "perfcount" / "x86_server_T8.npz").exists()
    assert not (cache / "perfcount" / "x86_server_T16.npz").exists()
    series_bundle("x86_server", T=16, cache_dir=cache, root=corpus)
    assert (cache / "perfcount" / "x86_server_T16.npz").exists()


def test_bundle_rebuilds_only_the_changed_file(corpus: Path, tmp_path: Path, monkeypatch):
    import os

    cache = tmp_path / "cache"
    first = series_bundle("x86_server", T=8, cache_dir=cache, root=corpus)
    key = ("spec_500.perlbench_r", "0")
    path = perfcount_index("x86_server", corpus)[key]
    os.utime(path, (1, 1))  # a different mtime than the bundle records

    parsed = []
    real = perfcount.perfcount_series

    def counting(p, T, machine):
        parsed.append(p.name)
        return real(p, T, machine)

    monkeypatch.setattr(perfcount, "perfcount_series", counting)
    second = series_bundle("x86_server", T=8, cache_dir=cache, root=corpus)
    assert parsed == [path.name]
    assert set(first) == set(second)
