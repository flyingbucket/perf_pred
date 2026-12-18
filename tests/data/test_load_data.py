"""One machine-data entry point: load every configured machine, skip drops."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perf_pred.data.machine_data import load_data
from perf_pred.data.schemas import MachineData

CHANNELS = ("cycles", "l1_dcache_loads")
HEADERS = {"cycles": "cpu_cycles", "l1_dcache_loads": "l1_dcache_loads"}

ROWS = 4
INSTRUCTIONS = 10


def _write_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {header: [i + 1] * ROWS for i, header in enumerate(HEADERS.values())}
    columns["instructions"] = [INSTRUCTIONS] * ROWS
    header = ",".join(columns)
    rows = [
        ",".join(str(column[i]) for column in columns.values()) for i in range(ROWS)
    ]
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def _tree(root: Path) -> Path:
    """Mimic the real layout: <root>/<host>/<scheme>/<scheme>_<freq>/<file>."""
    _write_csv(
        root
        / "magi_tp/spec_2017/spec_2017_4.2GHz"
        / "aligned_spec_bench_a_4.2GHz_phase0.csv"
    )
    return root


def _md(machine: str) -> MachineData:
    return MachineData(machine=machine, data={}, static=np.zeros(20))


def _cfg(machines: tuple[str, ...], **kw) -> SimpleNamespace:
    fields = {
        "perfcount_root": Path("data/PerfCount_processed"),
        "channels": CHANNELS,
        "machines": machines,
        "bins": {"spec": ROWS, "hybrid": ROWS, "probe": ROWS},
        "cache_dir": Path("data/cache"),
        "max_missing_frac": 0.1,
        "machines_root": Path("data/machines"),
    }
    fields.update(kw)
    return SimpleNamespace(**fields)


@pytest.fixture
def cfg_with_csv_root(tmp_path: Path) -> SimpleNamespace:
    return _cfg(
        ("magi_tp",),
        perfcount_root=_tree(tmp_path / "PerfCount_processed"),
        cache_dir=tmp_path / "cache",
    )


def test_load_data_keeps_config_machine_order(monkeypatch):
    seen = []

    def fake(root, machine, **kw):
        seen.append(machine)
        return None if machine == "m2" else _md(machine)

    monkeypatch.setattr("perf_pred.data.machine_data.load_machine", fake)
    cfg = _cfg(("m1", "m2", "m3"))
    with pytest.warns(RuntimeWarning, match="m2"):
        got = load_data(cfg)
    assert [m.machine for m in got] == ["m1", "m3"]
    assert seen == ["m1", "m2", "m3"]


def test_dropped_machine_warns_exactly_once(monkeypatch):
    monkeypatch.setattr(
        "perf_pred.data.machine_data.load_machine",
        lambda root, machine, **kw: None,
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        got = load_data(_cfg(("m1", "m2")))
    runtime = [w for w in recorded if issubclass(w.category, RuntimeWarning)]
    assert got == []
    assert len(runtime) == 2
    assert "m1" in str(runtime[0].message)
    assert "m2" in str(runtime[1].message)


def test_rate_scale_applies_to_programs_and_probes_without_changing_cache(
    cfg_with_csv_root,
):
    cfg = cfg_with_csv_root
    _write_csv(
        cfg.perfcount_root
        / "magi_tp/probe/probe_4.2GHz/aligned_probe_probe_a_4.2GHz_phase0.csv"
    )
    original = load_data(cfg)[0]
    cfg.rate_scale = 100.0
    scaled = load_data(cfg)[0]
    cfg.rate_scale = 1.0
    reloaded = load_data(cfg)[0]
    for before, after, cached in (
        (
            original.data["bench_a"]["4.2GHz"][0],
            scaled.data["bench_a"]["4.2GHz"][0],
            reloaded.data["bench_a"]["4.2GHz"][0],
        ),
        (
            original.probe_library["probe_a"]["4.2GHz"][0],
            scaled.probe_library["probe_a"]["4.2GHz"][0],
            reloaded.probe_library["probe_a"]["4.2GHz"][0],
        ),
    ):
        np.testing.assert_array_equal(after.rates, before.rates * 100)
        np.testing.assert_array_equal(cached.rates, before.rates)
        assert before.instructions == after.instructions == cached.instructions
    np.testing.assert_array_equal(scaled.static, original.static)


def test_load_data_forwards_the_config_to_load_machine(monkeypatch):
    seen = []

    def fake(root, machine, **kw):
        seen.append((root, machine, kw))
        return _md(machine)

    monkeypatch.setattr("perf_pred.data.machine_data.load_machine", fake)
    cfg = _cfg(("m1",), cache_dir=Path("some/cache"), max_missing_frac=0.25)
    load_data(cfg)
    root, machine, kw = seen[0]
    assert (root, machine) == (cfg.perfcount_root, "m1")
    assert kw == {
        "channels": cfg.channels,
        "bins": cfg.bins,
        "cache_dir": cfg.cache_dir,
        "max_missing_frac": cfg.max_missing_frac,
        "machines_root": cfg.machines_root,
        "probe_names": None,
        "schemes": None,
    }


def test_load_data_names_every_channel_in_config(cfg_with_csv_root):
    md = load_data(cfg_with_csv_root)[0]
    bench = next(iter(md.data.values()))
    phases = next(iter(bench.values()))
    series = next(iter(phases.values()))
    assert series.rates.shape[0] == len(cfg_with_csv_root.channels) == len(HEADERS)


def test_scheme_selection_keeps_spec_and_probes(cfg_with_csv_root):
    cfg = cfg_with_csv_root
    host = cfg.perfcount_root / "magi_tp"
    _write_csv(host / "hybrid/freq/aligned_hybrid_cfg001_4.2GHz_phase0.csv")
    _write_csv(host / "probe/freq/aligned_probe_probe_a_4.2GHz_phase0.csv")
    assert set(load_data(cfg)[0].data) == {"bench_a", "cfg001"}
    cfg.schemes = ("spec_2017", "probe")
    (selected,) = load_data(cfg)
    assert set(selected.data) == {"bench_a"}
    assert selected.probe_library.names() == ("probe_a",)


def test_probe_names_filter_disk_library_and_keep_recorded_frequencies(
    cfg_with_csv_root,
):
    cfg = cfg_with_csv_root
    for name, freq in (("keep", "3.0GHz"), ("keep", "4.2GHz"), ("skip", "4.2GHz")):
        _write_csv(
            cfg.perfcount_root
            / "magi_tp"
            / "probe"
            / f"probe_{freq}"
            / f"aligned_probe_{name}_{freq}_phase0.csv"
        )
    assert load_data(cfg)[0].probe_library.names() == ("keep", "skip")

    cfg.probe_names = ["keep"]
    filtered = load_data(cfg)[0]
    assert "bench_a" in filtered.data
    assert filtered.probe_library.names() == ("keep",)
    assert filtered.probe_library.frequencies("keep") == ("3.0GHz", "4.2GHz")
    assert load_data(cfg)[0].probe_library.names() == ("keep",)


def test_load_data_skips_a_machine_without_files(cfg_with_csv_root):
    cfg = _cfg(
        ("magi_tp", "x86_server"),
        perfcount_root=cfg_with_csv_root.perfcount_root,
        cache_dir=cfg_with_csv_root.cache_dir,
    )
    with pytest.warns(RuntimeWarning, match="x86_server"):
        got = load_data(cfg)
    assert [m.machine for m in got] == ["magi_tp"]
