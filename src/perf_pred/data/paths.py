"""Explicit filesystem roots for the reduced data layer.

The data pipeline has one raw input root (``PERFCOUNT_ROOT``), one directory of
per-host machine descriptions (``MACHINES_ROOT``), and one scratch cache
(``CACHE_ROOT``). Paths are relative to the repository root, which is the
working directory for tests and scripts; nothing here resolves them against the
environment.
"""

from __future__ import annotations

from pathlib import Path

PERFCOUNT_ROOT = Path("data/PerfCount_processed")
"""Raw ``perf stat`` output, one directory per host."""

MACHINES_ROOT = Path("data/machines")
"""Per-host descriptions: ``static.toml``, ``machine.toml``, events, profiles."""

CACHE_ROOT = Path("data/cache")
"""Scratch space for derived artefacts."""


def static_toml(host: str) -> Path:
    """Static hardware description for ``host``."""
    return MACHINES_ROOT / host / "static.toml"


def machine_toml(host: str) -> Path:
    """Core-group table for ``host``."""
    return MACHINES_ROOT / host / "machine.toml"
