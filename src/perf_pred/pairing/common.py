"""Rule-independent pairing math: frequency parsing and phase rules."""

from __future__ import annotations

import re
from collections.abc import Mapping

from perf_pred.data.schemas import ProgressSeries

_FREQ_RE = re.compile(r"^(?P<major>\d+)\.(?P<minor>\d+)GHz$")


def freq_ghz(freq: str) -> float:
    """``4.10GHz`` -> ``4.1``; the model-side modulation value."""
    match = _FREQ_RE.match(freq)
    if match is None:
        raise ValueError(f"frequency {freq!r} is not <major>.<minor>GHz")
    return float(f"{match['major']}.{match['minor']}")


def _freq_key(freq: str) -> tuple[int, int]:
    """``4.10GHz`` -> ``(4, 10)``; numeric order only, never a match key."""
    match = _FREQ_RE.match(freq)
    if match is None:
        raise ValueError(f"frequency {freq!r} is not <major>.<minor>GHz")
    return int(match["major"]), int(match["minor"])


def phase_combinations(
    src: Mapping[int, ProgressSeries],
    dst: Mapping[int, ProgressSeries],
    mode: str,
    length_tol: float,
) -> list[tuple[int, int]]:
    """Ordered ``(src_phase, dst_phase)`` combinations allowed by ``mode``.

    ``all`` keeps the full cross product.  ``length`` keeps pairs whose retired
    instruction totals differ by at most ``length_tol`` relative to the larger.
    A series without a known total never passes the length test.
    """
    if mode == "all":
        return sorted((s, d) for s in src for d in dst)
    if mode == "same":
        return [(p, p) for p in sorted(src.keys() & dst.keys())]
    if mode != "length":
        raise ValueError(f"unknown phase_match {mode!r}; use 'all', 'same' or 'length'")
    if length_tol < 0:
        raise ValueError(f"length_tol must be non-negative, got {length_tol}")
    out: list[tuple[int, int]] = []
    for s in sorted(src):
        a = src[s].instructions
        for d in sorted(dst):
            b = dst[d].instructions
            if a <= 0 or b <= 0:
                continue
            if abs(a - b) / max(a, b) <= length_tol:
                out.append((s, d))
    return out
