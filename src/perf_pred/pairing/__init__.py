"""Pairing package: pluggable rules behind one ``pair_all`` entry point.

A rule is a ``PairingSpec`` registered in ``registry.PAIRINGS``; the run
config picks one by name.  Adding a rule means a new module plus one registry
entry, never a branch in the caller.
"""

from perf_pred.pairing.common import (
    STATIC_FEATURES,
    CondStats,
    cond_pair,
    fit_cond_stats,
    phase_combinations,
    probe_bank,
)
from perf_pred.pairing.registry import (
    PAIRINGS,
    get_pairing,
    pair_all,
    register_pairing,
)
from perf_pred.pairing.spec import (
    MachinePair,
    PairingCfg,
    PairingContext,
    PairingSpec,
)

__all__ = [
    "PAIRINGS",
    "STATIC_FEATURES",
    "CondStats",
    "MachinePair",
    "PairingCfg",
    "PairingContext",
    "PairingSpec",
    "cond_pair",
    "fit_cond_stats",
    "get_pairing",
    "pair_all",
    "phase_combinations",
    "probe_bank",
    "register_pairing",
]
