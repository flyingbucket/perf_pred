"""Parse the ``[pairing]`` block: selected rule plus explicit machine pairs.

The block is a table, not an array of tables:

```toml
[pairing]
mode = "directed"
pairs = [
  { src = "magi_tp", dst = "magi_desktop" },
]
```

``mode`` selects a registry entry.  Each pair gets the block defaults unless
it overrides ``phase_match`` or ``length_tol``.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from perf_pred.data.machines import MACHINES
from perf_pred.pairing.registry import get_pairing
from perf_pred.pairing.spec import MachinePair, PairingCfg

PAIRING_KEYS = ("mode", "phase_match", "length_tol", "pairs")
PAIR_KEYS = ("src", "dst", "phase_match", "length_tol")
PHASE_MODES = ("all", "length", "same")


def _mode(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"mode must be a non-empty string, got {value!r}")
    get_pairing(value)
    return value


def _phase_match(name: str, value: Any) -> str:
    if value not in PHASE_MODES:
        raise ValueError(f"{name} must be one of {list(PHASE_MODES)}, got {value!r}")
    return value


def _length_tol(value: Any) -> float:
    try:
        tol = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"length_tol must be a number, got {value!r}") from None
    if tol < 0:
        raise ValueError(f"length_tol must be non-negative, got {tol:g}")
    return tol


def _machine(name: str, value: Any) -> str:
    if not isinstance(value, str) or value not in MACHINES:
        raise ValueError(
            f"unknown machine {value!r} for {name}; choose from {list(MACHINES)}"
        )
    return value


def _pair(raw: Mapping[str, Any], phase_match: str, length_tol: float) -> MachinePair:
    unknown = sorted(set(raw) - set(PAIR_KEYS))
    if unknown:
        raise ValueError(
            f"unknown pairing.pairs key(s) {unknown}; known keys: {list(PAIR_KEYS)}"
        )
    src = _machine("src", raw.get("src"))
    dst = _machine("dst", raw.get("dst"))
    if src == dst:
        raise ValueError(f"pairing.pairs cannot pair {src!r} with itself")
    return MachinePair(
        src=src,
        dst=dst,
        phase_match=_phase_match("phase_match", raw.get("phase_match", phase_match)),
        length_tol=_length_tol(raw.get("length_tol", length_tol)),
    )


def parse_pairing_cfg(mapping: Mapping[str, Any] | None) -> PairingCfg:
    """Build a ``PairingCfg`` from the ``[pairing]`` table."""
    block = dict(mapping or {})
    unknown = sorted(set(block) - set(PAIRING_KEYS))
    if unknown:
        raise ValueError(
            f"unknown [pairing] key(s) {unknown}; known keys: {list(PAIRING_KEYS)}"
        )
    mode = _mode(block.get("mode", "directed"))
    phase_match = _phase_match("phase_match", block.get("phase_match", "all"))
    length_tol = _length_tol(block.get("length_tol", 0.1))

    # Invalid TOML values use ValueError throughout the pairing parser.
    raw_pairs = block.get("pairs", ())
    if isinstance(raw_pairs, Mapping) or not isinstance(raw_pairs, Sequence):
        raise ValueError(f"pairing.pairs must be an array of tables, got {raw_pairs!r}")  # noqa: TRY004
    pairs: list[MachinePair] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_pairs:
        if not isinstance(raw, Mapping):
            raise ValueError(f"pairing.pairs entries must be tables, got {raw!r}")  # noqa: TRY004
        pair = _pair(raw, phase_match, length_tol)
        key = (pair.src, pair.dst)
        if key in seen:
            raise ValueError(
                f"duplicate pairing.pairs entry {pair.src!r} -> {pair.dst!r}"
            )
        seen.add(key)
        pairs.append(pair)
    return PairingCfg(
        mode=mode,
        pairs=tuple(pairs),
        phase_match=phase_match,
        length_tol=length_tol,
    )


def load_pairing_cfg(path: Path | str) -> PairingCfg:
    """Read the ``[pairing]`` table of a run TOML; absent means defaults."""
    path = Path(path)
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return parse_pairing_cfg(doc.get("pairing"))
