"""Assemble one machine's series into ``MachineData`` with strict filtering."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from perf_pred.data import machine_data
from perf_pred.data.machine_data import load_machine

CHANNELS = ["cycles", "l1_dcache_loads"]
KW = dict(channels=CHANNELS, bins={"spec": 4, "hybrid": 4, "probe": 4})

ROWS = 4
"""Instruction blocks per synthetic series; each block retires 10."""

INSTRUCTIONS = 10


def _write_csv(
    path: Path, values: dict[str, list[int]], drop_column: str | None = None
) -> None:
    """Write one PerfCount-like wide CSV, optionally without one column."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {name: col for name, col in values.items() if name != drop_column}
    header = ",".join(columns)
    rows = [
        ",".join(str(column[i]) for column in columns.values())
        for i in range(len(next(iter(columns.values()))))
    ]
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def _columns(rows: int = ROWS) -> dict[str, list[int]]:
    return {
        "cpu_cycles": [1] * rows,
        "l1_dcache_loads": [2] * rows,
        "instructions": [INSTRUCTIONS] * rows,
    }


def _tree(
    tmp_path: Path,
    *,
    drop_column: str | None = None,
    only_phase: int | None = None,
    short_phases: frozenset[int] = frozenset(),
    with_probe: bool = False,
) -> Path:
    """Mimic the real layout: <root>/<host>/<scheme>/<scheme>_<freq>/<file>."""
    root = tmp_path / "PerfCount_processed"
    for bench in ("bench_a", "bench_b"):
        for phase in range(3):
            drop = (
                drop_column if only_phase is None or phase == only_phase else None
            )
            _write_csv(
                root
                / "magi_tp/spec_2017/spec_2017_4.2GHz"
                / f"aligned_spec_{bench}_4.2GHz_phase{phase}.csv",
                _columns(2 if phase in short_phases else ROWS),
                drop,
            )
    if with_probe:
        _write_csv(
            root
            / "magi_tp/probe/probe_4.2GHz"
            / "aligned_probe_tt_chained_4.2GHz_phase0.csv",
            _columns(),
        )
    return root


def test_series_missing_a_channel_is_dropped(tmp_path):
    root = _tree(tmp_path, drop_column="l1_dcache_loads", only_phase=1)
    with pytest.warns(RuntimeWarning, match="l1_dcache_loads"):
        md = load_machine(
            root, "magi_tp", cache_dir=tmp_path / "cache", max_missing_frac=0.5, **KW
        )
    assert md is not None
    assert {p for t in md.data.values() for p in t["4.2GHz"]} == {0, 2}
    assert md.static.shape == (20,)


def test_short_series_do_not_drop_the_machine(tmp_path):
    root = _tree(tmp_path)  # 4 atomic rows cannot fill 8 bins: every series short
    with pytest.warns(RuntimeWarning, match="short"):
        md = load_machine(
            root,
            "magi_tp",
            cache_dir=tmp_path / "cache",
            bins={"spec": 8, "hybrid": 8, "probe": 8},
            channels=CHANNELS,
        )
    assert md is not None and md.data == {}


def test_short_series_below_threshold_do_not_warn(tmp_path):
    root = _tree(tmp_path, short_phases=frozenset({1}))
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        md = load_machine(
            root, "magi_tp", cache_dir=tmp_path / "cache", max_missing_frac=0.5, **KW
        )
    assert md is not None
    assert [w for w in recorded if issubclass(w.category, RuntimeWarning)] == []
    assert {p for t in md.data.values() for p in t["4.2GHz"]} == {0, 2}


def test_machine_over_threshold_is_dropped_with_warning(tmp_path):
    root = _tree(tmp_path, drop_column="l1_dcache_loads")
    with pytest.warns(RuntimeWarning, match="magi_tp.*dropped"):
        md = load_machine(root, "magi_tp", cache_dir=tmp_path / "cache", **KW)
    assert md is None


def test_probe_library_is_three_level(tmp_path):
    md = load_machine(
        _tree(tmp_path, with_probe=True),
        "magi_tp",
        cache_dir=tmp_path / "cache",
        **KW,
    )
    assert md is not None
    assert md.probe_library["tt_chained"]["4.2GHz"][0].rates.shape == (2, 4)


def test_probe_series_use_the_probe_width(tmp_path):
    md = load_machine(
        _tree(tmp_path, with_probe=True),
        "magi_tp",
        cache_dir=tmp_path / "cache",
        channels=CHANNELS,
        bins={"spec": 4, "hybrid": 4, "probe": 2},
    )
    assert md is not None
    assert md.data["bench_a"]["4.2GHz"][0].rates.shape == (2, 4)
    assert md.probe_library["tt_chained"]["4.2GHz"][0].rates.shape == (2, 2)


def test_second_load_skips_decoding(tmp_path, monkeypatch):
    root = _tree(tmp_path, with_probe=True)
    first = load_machine(root, "magi_tp", cache_dir=tmp_path / "cache", **KW)
    assert first is not None
    calls = []
    monkeypatch.setattr(
        "perf_pred.data.machine_data.decode", lambda *a, **k: calls.append(1)
    )
    md = load_machine(root, "magi_tp", cache_dir=tmp_path / "cache", **KW)
    assert md is not None and calls == []
    assert np.array_equal(md.static, first.static)
    assert np.array_equal(
        md.data["bench_a"]["4.2GHz"][0].rates,
        first.data["bench_a"]["4.2GHz"][0].rates,
    )
    assert md.probe_library.names() == first.probe_library.names()


def test_cache_is_one_npz_under_the_machine_directory(tmp_path):
    root = _tree(tmp_path)
    cache_dir = tmp_path / "cache"
    md = load_machine(root, "magi_tp", cache_dir=cache_dir, **KW)
    assert md is not None
    cached = list((cache_dir / "machine_data" / "magi_tp").glob("*.npz"))
    assert len(cached) == 1 and cached[0].with_suffix(".json").exists()


def test_new_channels_miss_the_cache(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    load_machine(root, "magi_tp", cache_dir=tmp_path / "cache", **KW)
    calls = []
    real = machine_data.decode

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr("perf_pred.data.machine_data.decode", counting)
    load_machine(
        root,
        "magi_tp",
        cache_dir=tmp_path / "cache",
        channels=["cycles"],
        bins=KW["bins"],
    )
    assert len(calls) == 6


def test_dropped_machine_is_not_cached(tmp_path):
    root = _tree(tmp_path, drop_column="l1_dcache_loads")
    cache_dir = tmp_path / "cache"
    with pytest.warns(RuntimeWarning):
        assert load_machine(root, "magi_tp", cache_dir=cache_dir, **KW) is None
    assert not (cache_dir / "machine_data" / "magi_tp").exists()


def test_machine_without_files_returns_none(tmp_path):
    root = _tree(tmp_path)
    assert (
        load_machine(root, "x86_server", cache_dir=tmp_path / "cache", **KW) is None
    )


def test_mismatched_spec_and_hybrid_bins_raise(tmp_path):
    root = _tree(tmp_path)
    with pytest.raises(ValueError, match="hybrid"):
        load_machine(
            root,
            "magi_tp",
            cache_dir=tmp_path / "cache",
            channels=CHANNELS,
            bins={"spec": 4, "hybrid": 8, "probe": 4},
        )


def test_duplicate_bench_freq_phase_key_raises(tmp_path):
    root = _tree(tmp_path)
    _write_csv(
        root
        / "magi_tp/hybrid/hybrid_4.2GHz"
        / "aligned_hybrid_bench_a_4.2GHz_phase0.csv",
        _columns(),
    )
    with pytest.raises(ValueError, match="bench_a"):
        load_machine(root, "magi_tp", cache_dir=tmp_path / "cache", **KW)


def test_unknown_channel_raises_before_decoding(tmp_path):
    with pytest.raises(ValueError, match="nope"):
        load_machine(
            _tree(tmp_path),
            "magi_tp",
            cache_dir=tmp_path / "cache",
            channels=["nope"],
            bins=KW["bins"],
        )


def test_unknown_machine_raises_before_scanning(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("perf_pred.data.machine_data.scan", lambda root: calls.append(1))
    with pytest.raises(ValueError, match="unknown machine"):
        load_machine(tmp_path, "nope", cache_dir=tmp_path / "cache", **KW)
    assert calls == []


def test_custom_machines_root_is_used(tmp_path):
    import shutil

    from perf_pred.data.paths import MACHINES_ROOT

    meta_root = tmp_path / "meta"
    shutil.copytree(MACHINES_ROOT / "magi_tp", meta_root / "magi_tp")
    md = load_machine(
        _tree(tmp_path), "magi_tp", cache_dir=tmp_path / "cache",
        machines_root=meta_root, **KW,
    )
    assert md is not None and md.static.shape == (20,)


def test_changing_the_missing_threshold_misses_the_cache(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    load_machine(root, "magi_tp", cache_dir=tmp_path / "cache", **KW)
    calls = []
    real = machine_data.decode

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr("perf_pred.data.machine_data.decode", counting)
    load_machine(
        root, "magi_tp", cache_dir=tmp_path / "cache", max_missing_frac=0.25, **KW
    )
    assert len(calls) == 6


def test_touching_static_metadata_misses_the_cache(tmp_path, monkeypatch):
    import os
    import shutil

    from perf_pred.data.paths import MACHINES_ROOT

    root = _tree(tmp_path)
    meta_root = tmp_path / "meta"
    shutil.copytree(MACHINES_ROOT / "magi_tp", meta_root / "magi_tp")
    load_machine(
        root, "magi_tp", cache_dir=tmp_path / "cache", machines_root=meta_root, **KW
    )
    calls = []
    real = machine_data.decode

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr("perf_pred.data.machine_data.decode", counting)
    static = meta_root / "magi_tp" / "static.toml"
    stat = static.stat()
    os.utime(static, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    load_machine(
        root, "magi_tp", cache_dir=tmp_path / "cache", machines_root=meta_root, **KW
    )
    assert len(calls) == 6
