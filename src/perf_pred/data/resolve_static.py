"""Resolve ``static.toml`` and ``machine.toml`` into a 20-dim hardware vector.

Sizes and total memory are ``log1p``-scaled.  Cache ways stay raw.  When a core
group is given, its ``max_mhz`` and the cache instance that serves its CPUs are
selected; otherwise the largest cache instance per level is used.
"""

from __future__ import annotations

import tomllib
from functools import cache
from pathlib import Path

import numpy as np

from perf_pred.data.schemas import FloatArray

FEATURE_ORDER: tuple[str, ...] = (
    "l1d_size_kib",
    "l1d_ways",
    "l1d_line_bytes",
    "l1i_size_kib",
    "l1i_ways",
    "l1i_line_bytes",
    "l2_size_kib",
    "l2_ways",
    "l2_line_bytes",
    "l3_size_kib",
    "l3_ways",
    "l3_line_bytes",
    "physical_cores",
    "logical_cpus",
    "threads_per_core",
    "sockets",
    "max_mhz",
    "min_mhz",
    "memory_total_kib",
    "numa_nodes",
)

_LOG_FIELDS = {
    "l1d_size_kib",
    "l1i_size_kib",
    "l2_size_kib",
    "l3_size_kib",
    "memory_total_kib",
}

_CACHE_SPECS = (
    ("l1d", 1, "data"),
    ("l1i", 1, "instruction"),
    ("l2", 2, "unified"),
    ("l3", 3, "unified"),
)


def vector(static_toml: Path, core_group: str | None = None) -> FloatArray:
    """``static.toml`` -> fixed-order 20-dim hardware vector.

    ``core_group`` selects the matching ``machine.toml`` group's peak frequency
    and the cache instance whose ``shared_cpu_list`` covers that group.
    Parsing is cached per file state.
    """
    path = Path(static_toml)
    machine = path.with_name("machine.toml")
    machine_mtime = machine.stat().st_mtime_ns if machine.exists() else 0
    return _vector_cached(path, path.stat().st_mtime_ns, core_group, machine_mtime)


@cache
def _vector_cached(
    static_toml: Path,
    _mtime: int,
    core_group: str | None,
    _machine_mtime: int,
) -> FloatArray:
    with open(static_toml, "rb") as handle:
        doc = tomllib.load(handle)
    cpu = doc["cpu"]

    max_mhz = float(cpu["max_mhz"])
    group_cpus: set[int] | None = None
    if core_group is not None:
        group = _core_group(static_toml.with_name("machine.toml"), core_group)
        max_mhz = float(group["max_mhz"])
        group_cpus = set(group["cpus"])

    raw: dict[str, float] = {}
    for prefix, level, kind in _CACHE_SPECS:
        cache = _pick_cache(doc["caches"], level, kind, group_cpus)
        raw[f"{prefix}_size_kib"] = float(cache["size_kib"])
        raw[f"{prefix}_ways"] = float(cache.get("ways", 0))
        raw[f"{prefix}_line_bytes"] = float(cache["line_bytes"])

    for name in (
        "physical_cores",
        "logical_cpus",
        "threads_per_core",
        "sockets",
    ):
        raw[name] = float(cpu[name])
    raw["max_mhz"] = max_mhz
    raw["min_mhz"] = float(cpu["min_mhz"])
    raw["memory_total_kib"] = float(doc["memory"]["total_kib"])
    raw["numa_nodes"] = float(len(doc["memory"].get("numa", [])))

    values = [
        np.log1p(raw[name]) if name in _LOG_FIELDS else raw[name]
        for name in FEATURE_ORDER
    ]
    return np.asarray(values, dtype=np.float64)


def group_for_cpu(machine_toml: Path, cpu: int | None) -> str | None:
    """Name of the core group that owns ``cpu``, or ``None``."""
    if cpu is None:
        return None
    with open(machine_toml, "rb") as handle:
        doc = tomllib.load(handle)
    for group in doc.get("core_groups", []):
        if cpu in group["cpus"]:
            return group["name"]
    return None


def _core_group(machine_toml: Path, name: str) -> dict:
    with open(machine_toml, "rb") as handle:
        doc = tomllib.load(handle)
    groups = doc.get("core_groups", [])
    for group in groups:
        if group["name"] == name:
            return group
    available = ", ".join(group["name"] for group in groups)
    raise ValueError(f"unknown core group {name!r}; available groups: {available}")


def _pick_cache(
    caches: list[dict], level: int, kind: str, group_cpus: set[int] | None
) -> dict:
    candidates = [
        cache
        for cache in caches
        if int(cache["level"]) == level and cache["type"] == kind
    ]
    if not candidates:
        raise ValueError(f"static.toml has no {kind} cache at level {level}")
    if group_cpus:
        matched = [
            cache
            for cache in candidates
            if _cpu_set(cache.get("shared_cpu_list", "")) & group_cpus
        ]
        if matched:
            candidates = matched
    return max(
        candidates,
        key=lambda cache: (
            int(cache.get("size_kib", 0)),
            int(cache.get("ways", 0)),
            int(cache.get("line_bytes", 0)),
        ),
    )


def _cpu_set(spec: object) -> set[int]:
    """Parse a Linux CPU list such as ``0-3,8``."""
    cpus: set[int] = set()
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            cpus.update(range(int(low), int(high) + 1))
        else:
            cpus.add(int(part))
    return cpus
