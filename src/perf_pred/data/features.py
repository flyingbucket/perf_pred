"""Static hardware vector extracted from machine descriptions.

``static.toml`` owns caches, core counts, and memory.  ``machine.toml`` is the
source of truth for core groups: it maps CPUs to groups and records each
group's collected peak frequency, so a group-specific vector can override the
machine-wide ``max_mhz``.
"""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np

from perf_pred.data.schemas import FloatArray

FEATURE_ORDER: tuple[str, ...] = (
    "l1d_size_kib",
    "l1d_line_bytes",
    "l1i_size_kib",
    "l1i_line_bytes",
    "l2_size_kib",
    "l2_line_bytes",
    "l3_size_kib",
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
_CACHE_KEY = {
    "l1d": (1, "data"),
    "l1i": (1, "instruction"),
    "l2": (2, "unified"),
    "l3": (3, "unified"),
}


def vector(static_toml: Path, core_group: str | None = None) -> FloatArray:
    """static.toml -> fixed-order 16-dim numeric hardware vector.

    Sizes and memory total are log1p-transformed; other fields stay raw.  When
    ``core_group`` is given, the sibling ``machine.toml`` overrides ``max_mhz``
    with that group's collected peak.  Both files are static hardware
    descriptions, so parsing is cached per file state.
    """
    path = Path(static_toml)
    machine = path.with_name("machine.toml")
    machine_mtime = machine.stat().st_mtime_ns if machine.exists() else 0
    return _vector_cached(path, path.stat().st_mtime_ns, core_group, machine_mtime)


@lru_cache(maxsize=None)
def _vector_cached(
    static_toml: Path,
    _mtime: int,
    core_group: str | None,
    _machine_mtime: int,
) -> FloatArray:
    with open(static_toml, "rb") as f:
        doc = tomllib.load(f)
    cpu = doc["cpu"]
    caches = {}
    for c in doc["caches"]:
        key = (c["level"], c["type"])
        if key not in caches:
            caches[key] = c
    raw = {}
    for prefix, key in _CACHE_KEY.items():
        c = caches[key]
        raw[f"{prefix}_size_kib"] = c["size_kib"]
        raw[f"{prefix}_line_bytes"] = c["line_bytes"]
    for f in (
        "physical_cores",
        "logical_cpus",
        "threads_per_core",
        "sockets",
        "max_mhz",
        "min_mhz",
    ):
        raw[f] = cpu[f]
    raw["memory_total_kib"] = doc["memory"]["total_kib"]
    raw["numa_nodes"] = len(doc["memory"].get("numa", []))
    if core_group is not None:
        machine_toml = static_toml.with_name("machine.toml")
        raw["max_mhz"] = _group_max_mhz(machine_toml, core_group)
    vals = []
    for name in FEATURE_ORDER:
        x = float(raw[name])
        vals.append(np.log1p(x) if name in _LOG_FIELDS else x)
    return np.asarray(vals, dtype=np.float64)


def group_for_cpu(machine_toml: Path, cpu: int | None) -> str | None:
    """Name of the core group that owns ``cpu``.

    Returns ``None`` when ``cpu`` is ``None`` or no group claims it.
    """
    if cpu is None:
        return None
    with open(machine_toml, "rb") as f:
        doc = tomllib.load(f)
    for group in doc.get("core_groups", []):
        if cpu in group["cpus"]:
            return group["name"]
    return None


def _group_max_mhz(machine_toml: Path, name: str) -> float:
    with open(machine_toml, "rb") as f:
        doc = tomllib.load(f)
    groups = doc.get("core_groups", [])
    for group in groups:
        if group["name"] == name:
            return float(group["max_mhz"])
    available = ", ".join(g["name"] for g in groups)
    raise ValueError(f"unknown core group {name!r}; available groups: {available}")
