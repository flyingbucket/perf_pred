"""static.toml -> fixed-order 20-dim numeric hardware vector (Task 3).

Sizes and memory total are log1p-transformed; other fields stay raw.
Standardization with train-fold statistics happens in dataset.py (Task 4).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np

FEATURE_ORDER = [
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
]
_LOG_FIELDS = {"l1d_size_kib", "l1i_size_kib", "l2_size_kib", "l3_size_kib", "memory_total_kib"}
_CACHE_KEY = {"l1d": (1, "data"), "l1i": (1, "instruction"), "l2": (2, "unified"), "l3": (3, "unified")}


def vector(static_toml: Path) -> np.ndarray:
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
        raw[f"{prefix}_ways"] = c["ways"]
        raw[f"{prefix}_line_bytes"] = c["line_bytes"]
    for f in ("physical_cores", "logical_cpus", "threads_per_core", "sockets", "max_mhz", "min_mhz"):
        raw[f] = cpu[f]
    raw["memory_total_kib"] = doc["memory"]["total_kib"]
    raw["numa_nodes"] = len(doc["memory"].get("numa", []))
    vals = []
    for name in FEATURE_ORDER:
        x = float(raw[name])
        vals.append(np.log1p(x) if name in _LOG_FIELDS else x)
    return np.asarray(vals, dtype=np.float64)
