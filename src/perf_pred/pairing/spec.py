"""Immutable request objects shared by every pairing rule."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from perf_pred.data.schemas import MachineData, Pair
from perf_pred.pairing.common import CondStats


@dataclass(frozen=True)
class MachinePair:
    """One directed machine pair as written under ``[[pairing.pairs]]``.

    ``phase_match`` and ``length_tol`` are already resolved: the config layer
    applies its global defaults before constructing the object.
    """

    src: str
    dst: str
    phase_match: str = "all"
    length_tol: float = 0.1


@dataclass(frozen=True)
class PairingCfg:
    """The whole ``[pairing]`` block, including the selected rule name."""

    mode: str = "directed"
    pairs: tuple[MachinePair, ...] = ()
    phase_match: str = "all"
    length_tol: float = 0.1


@dataclass(frozen=True)
class PairingContext:
    """Everything a pairing rule may read; rules do no loading themselves."""

    machines: Mapping[str, MachineData]
    cfg: PairingCfg
    stats: CondStats


@dataclass(frozen=True)
class PairingSpec:
    """Registry entry: a named rule plus the callable that builds ``Pair``s."""

    name: str
    build: Callable[[PairingContext], list[Pair]]
    description: str = ""
