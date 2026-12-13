"""Pairing rule registry: name -> ``PairingSpec``.

The run config names one rule.  ``pair_all`` never branches on the name; it
looks the spec up and calls its ``build`` callable.
"""

from __future__ import annotations

from collections.abc import Mapping

from perf_pred.data.schemas import MachineData, Pair
from perf_pred.pairing.common import CondStats
from perf_pred.pairing.directed import DIRECTED_SPEC
from perf_pred.pairing.spec import PairingCfg, PairingContext, PairingSpec

PAIRINGS: dict[str, PairingSpec] = {"directed": DIRECTED_SPEC}


def register_pairing(spec: PairingSpec) -> None:
    """Add a rule; a duplicate name is a programming error, not a fallback."""
    if spec.name in PAIRINGS:
        raise ValueError(
            f"pairing mode {spec.name!r} is already registered; "
            f"choose from {sorted(PAIRINGS)}"
        )
    PAIRINGS[spec.name] = spec


def get_pairing(name: str) -> PairingSpec:
    try:
        return PAIRINGS[name]
    except KeyError:
        raise ValueError(
            f"unknown pairing mode {name!r}; choose from {sorted(PAIRINGS)}"
        ) from None


def pair_all(
    machines: Mapping[str, MachineData], cfg: PairingCfg, stats: CondStats
) -> list[Pair]:
    """Run the configured rule over a machine mapping."""
    return get_pairing(cfg.mode).build(PairingContext(machines, cfg, stats))
