"""Feature extraction: static hardware vectors and program signatures.

Inputs are schemas from ``schemas.py``; this module owns no filesystem state
except reading ``static.toml`` through ``vector``.  ``signature`` is a thin
wrapper over ``ProgressSeries.signature`` so both call styles remain valid.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np

from perf_pred.data.channels import CHANNELS
from perf_pred.data.layout import DEFAULT_LAYOUT, DataLayout
from perf_pred.data.schemas import FloatArray, ProgressSeries, SignatureStats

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


def vector(static_toml: Path) -> FloatArray:
    """static.toml -> fixed-order 20-dim numeric hardware vector.

    Sizes and memory total are log1p-transformed; other fields stay raw.
    """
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
    vals = []
    for name in FEATURE_ORDER:
        x = float(raw[name])
        vals.append(np.log1p(x) if name in _LOG_FIELDS else x)
    return np.asarray(vals, dtype=np.float64)


def cond_vector(layout: DataLayout = DEFAULT_LAYOUT) -> FloatArray:
    """(40,) concatenated static vector: source (tp) then destination (desktop)."""
    return np.concatenate(
        [
            vector(layout.machine_static("magi_tp")),
            vector(layout.machine_static("magi_desktop")),
        ]
    )


SIGNATURE_FEATURES = [f"mean_rate_{i}" for i in range(len(CHANNELS))] + [
    f"std_rate_{i}" for i in range(len(CHANNELS))
]
SIGNATURE_DIM = len(SIGNATURE_FEATURES)


def signature(ps: ProgressSeries) -> FloatArray:
    """2C-d descriptor of one program's per-instruction execution shape."""
    return ps.signature()


def signature_stats(sigs: list[FloatArray]) -> SignatureStats:
    x = np.stack(sigs)
    return SignatureStats(x.mean(axis=0), x.std(axis=0) + 1e-8)


def apply_signature_stats(
    sigs: list[FloatArray], stats: SignatureStats
) -> list[FloatArray]:
    mean, std = stats
    return [(s - mean) / std for s in sigs]
