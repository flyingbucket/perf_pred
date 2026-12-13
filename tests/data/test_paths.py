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
    assert static_toml(MACHINES_ROOT, "magi_tp").name == "static.toml"


def test_static_toml_lives_under_machines_root():
    path = static_toml(MACHINES_ROOT, "magi_tp")
    assert path == MACHINES_ROOT / "magi_tp" / "static.toml"
    assert path.is_file()


def test_machine_toml_lives_under_machines_root():
    path = machine_toml(MACHINES_ROOT, "magi_tp")
    assert path == MACHINES_ROOT / "magi_tp" / "machine.toml"
    assert path.name == "machine.toml"
    assert path.is_file()
    assert path != static_toml(MACHINES_ROOT, "magi_tp")


def test_custom_machines_root_is_used():
    root = Path("/tmp/some-machines")
    assert static_toml(root, "arm_server") == root / "arm_server" / "static.toml"
    assert machine_toml(root, "arm_server") == root / "arm_server" / "machine.toml"
