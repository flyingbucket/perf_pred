"""Pairing package: pluggable rules behind one ``pair_all`` entry point.

A rule is a ``PairingSpec`` registered in ``registry.PAIRINGS``; the run
config picks one by name.  Adding a rule means a new module plus one registry
entry, never a branch in the caller.

Rules emit raw samples only.  Static vectors, condition encoding and probe
banks are looked up by machine in the training dataset.
"""

from perf_pred.pairing.common import freq_ghz, phase_combinations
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
    "MachinePair",
    "PairingCfg",
    "PairingContext",
    "PairingSpec",
    "freq_ghz",
    "get_pairing",
    "pair_all",
    "phase_combinations",
    "register_pairing",
]
