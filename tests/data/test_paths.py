"""Explicit roots for the reduced data layer."""

from pathlib import Path

from perf_pred.data.paths import (
    CACHE_ROOT,
    MACHINES_ROOT,
    PERFCOUNT_ROOT,
    machine_toml,
    static_toml,
)


def test_roots_exist_in_repo():
    assert PERFCOUNT_ROOT.is_dir()
    assert MACHINES_ROOT.is_dir()


def test_roots_are_relative_paths():
    assert PERFCOUNT_ROOT == Path("data/PerfCount_processed")
    assert MACHINES_ROOT == Path("data/machines")
    assert CACHE_ROOT == Path("data/cache")
    assert not PERFCOUNT_ROOT.is_absolute()
    assert not MACHINES_ROOT.is_absolute()
    assert not CACHE_ROOT.is_absolute()


def test_static_toml_points_at_machine_file():
    assert static_toml("magi_tp").name == "static.toml"


def test_static_toml_lives_under_machines_root():
    assert static_toml("magi_tp") == MACHINES_ROOT / "magi_tp" / "static.toml"
    assert static_toml("magi_tp").is_file()


def test_machine_toml_lives_under_machines_root():
    assert machine_toml("magi_tp") == MACHINES_ROOT / "magi_tp" / "machine.toml"
    assert machine_toml("magi_tp").name == "machine.toml"
    assert machine_toml("magi_tp").is_file()
    assert machine_toml("magi_tp") != static_toml("magi_tp")
