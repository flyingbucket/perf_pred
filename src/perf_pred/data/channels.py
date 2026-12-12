"""Canonical PMU events and their per-machine CSV headers.

This module is a leaf: it imports nothing from the rest of the package, so both
preparation and progress reparameterization can depend on it without cycles.

Configuration selects channels by canonical event name (``cycles:u``).  The
table below maps each canonical name to the header that the machine's CSV files
actually use; a ``None`` cell means the machine cannot supply that event.
``CANONICAL`` row order is the global channel order.

Every rate series is per instruction, never per second.  ``instructions`` is
therefore the progress axis itself (``INSTRUCTIONS_COLUMN``), not a channel.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

# Progress axis: every series is binned by retired instructions.
INSTRUCTIONS_COLUMN = "instructions"

# Canonical event names, in global channel order (the table's row order).
CANONICAL: tuple[str, ...] = (
    "cycles:u",
    "branches:u",
    "branch-misses:u",
    "l1-dcache-loads:u",
    "l1-dcache-load-misses:u",
    "dtlb-load-misses:u",
)

# Table columns, alphabetical for a stable order.
MACHINES: tuple[str, ...] = (
    "arm_desktop",
    "arm_edge_heterogeneous",
    "arm_server",
    "magi_desktop",
    "magi_tp",
    "x86_desktop_heterogeneous",
    "x86_server",
)

# Canonical event -> machine -> CSV header (None when the machine lacks it).
# Only arm_server spells the L1 cache events with hyphens.
EVENT_COLUMNS: dict[str, dict[str, str | None]] = {
    "cycles:u": {
        "arm_desktop": "cpu_cycles",
        "arm_edge_heterogeneous": "cpu_cycles",
        "arm_server": "cpu_cycles",
        "magi_desktop": "cpu_cycles",
        "magi_tp": "cpu_cycles",
        "x86_desktop_heterogeneous": "cpu_cycles",
        "x86_server": "cpu_cycles",
    },
    "branches:u": {
        "arm_desktop": "branches",
        "arm_edge_heterogeneous": "branches",
        "arm_server": "branches",
        "magi_desktop": "branches",
        "magi_tp": "branches",
        "x86_desktop_heterogeneous": "branches",
        "x86_server": "branches",
    },
    "branch-misses:u": {
        "arm_desktop": "branch_misses",
        "arm_edge_heterogeneous": "branch_misses",
        "arm_server": "branch_misses",
        "magi_desktop": "branch_misses",
        "magi_tp": "branch_misses",
        "x86_desktop_heterogeneous": "branch_misses",
        "x86_server": "branch_misses",
    },
    "l1-dcache-loads:u": {
        "arm_desktop": "l1_dcache_loads",
        "arm_edge_heterogeneous": "l1_dcache_loads",
        "arm_server": "l1-dcache-loads",
        "magi_desktop": "l1_dcache_loads",
        "magi_tp": "l1_dcache_loads",
        "x86_desktop_heterogeneous": "l1_dcache_loads",
        "x86_server": "l1_dcache_loads",
    },
    "l1-dcache-load-misses:u": {
        "arm_desktop": "l1_dcache_load_misses",
        "arm_edge_heterogeneous": "l1_dcache_load_misses",
        "arm_server": "l1-dcache-load-misses",
        "magi_desktop": "l1_dcache_load_misses",
        "magi_tp": "l1_dcache_load_misses",
        "x86_desktop_heterogeneous": "l1_dcache_load_misses",
        "x86_server": "l1_dcache_load_misses",
    },
    "dtlb-load-misses:u": {
        "arm_desktop": "dtlb_load_misses",
        "arm_edge_heterogeneous": "dtlb_load_misses",
        "arm_server": "dtlb_load_misses",
        "magi_desktop": "dtlb_load_misses",
        "magi_tp": "dtlb_load_misses",
        "x86_desktop_heterogeneous": "dtlb_load_misses",
        "x86_server": "dtlb_load_misses",
    },
}


def _unknown_events(selected: Sequence[str]) -> list[str]:
    return [event for event in selected if event not in EVENT_COLUMNS]


def order(selected: Sequence[str]) -> tuple[str, ...]:
    """Sort canonical events into table row order, rejecting unknown names."""
    unknown = _unknown_events(selected)
    if unknown:
        raise ValueError(
            f"unknown event(s) {unknown}; "
            f"available events: {list(CANONICAL)}"
        )
    return tuple(sorted(set(selected), key=CANONICAL.index))


def validate(machine: str, selected: Sequence[str]) -> None:
    """Raise ``ValueError`` unless every selected event has a table cell."""
    if machine not in MACHINES:
        raise ValueError(
            f"unknown machine {machine!r}; available machines: {list(MACHINES)}"
        )
    unknown = _unknown_events(selected)
    if unknown:
        raise ValueError(
            f"unknown event(s) {unknown} for machine {machine!r}; "
            f"available events: {list(CANONICAL)}"
        )
    for event in selected:
        header = EVENT_COLUMNS[event].get(machine)
        if header is None:
            available = [
                name
                for name in CANONICAL
                if EVENT_COLUMNS[name].get(machine) is not None
            ]
            raise ValueError(
                f"machine {machine!r} has no CSV column for event {event!r}; "
                f"available events: {available}"
            )


def resolve(machine: str, selected: Sequence[str]) -> dict[str, str]:
    """Map selected canonical events to this machine's CSV headers."""
    validate(machine, selected)
    return {
        event: cast(str, EVENT_COLUMNS[event][machine]) for event in selected
    }
