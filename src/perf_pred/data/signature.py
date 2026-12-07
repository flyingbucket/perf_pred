"""Compatibility wrapper for the historical ``signature`` module.

New code imports descriptors from ``features`` and library helpers from
``probe_library``.  Re-exports keep plan 6 call sites and tests unchanged.
"""

from __future__ import annotations

from perf_pred.data.features import (
    SIGNATURE_DIM,
    SIGNATURE_FEATURES,
    apply_signature_stats,
    signature,
    signature_stats,
)
from perf_pred.data.probe_library import (
    PROBE_SPECS,
    build_library,
    composition_target,
    function_probe_map,
    load_library,
)

__all__ = [
    "SIGNATURE_DIM",
    "SIGNATURE_FEATURES",
    "apply_signature_stats",
    "signature",
    "signature_stats",
    "PROBE_SPECS",
    "build_library",
    "composition_target",
    "function_probe_map",
    "load_library",
]
