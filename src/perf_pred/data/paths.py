"""Explicit filesystem roots for the data layer."""

from pathlib import Path

PERFCOUNT_ROOT = Path("data/PerfCount_processed")
MACHINES_ROOT = Path("data/machines")
CACHE_ROOT = Path("data/cache")


def static_toml(machines_root: Path, host: str) -> Path:
    return Path(machines_root) / host / "static.toml"


def machine_toml(machines_root: Path, host: str) -> Path:
    return Path(machines_root) / host / "machine.toml"
