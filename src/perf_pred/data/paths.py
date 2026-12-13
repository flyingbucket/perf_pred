"""Explicit filesystem roots for the data layer."""

from pathlib import Path

PERFCOUNT_ROOT = Path("data/PerfCount_processed")
MACHINES_ROOT = Path("data/machines")
CACHE_ROOT = Path("data/cache")


def static_toml(host: str) -> Path:
    return MACHINES_ROOT / host / "static.toml"


def machine_toml(host: str) -> Path:
    return MACHINES_ROOT / host / "machine.toml"
