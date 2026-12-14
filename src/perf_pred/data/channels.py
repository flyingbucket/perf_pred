"""Machine/event metadata loaded from ``event_map.csv``.

Rows are machines and columns are unified event names.  A cell holds the raw CSV
header used by that machine, or ``None`` when the machine lacks the event.  The
table is data, not code: adding a column is enough to expose a new event.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import polars as pl

INSTRUCTIONS_COLUMN = "instructions"
EVENT_MAP_PATH = Path(__file__).with_name("event_map.csv")


@dataclass(frozen=True, eq=False)
class EventMap:
    """Dense machine-by-event table plus the per-machine reverse index."""

    machines: tuple[str, ...]
    events: tuple[str, ...]
    table: dict[str, dict[str, str | None]]
    reverse: dict[str, dict[str, str]]

    def raw(self, machine: str, event: str) -> str | None:
        """Raw CSV header for ``event`` on ``machine``; ``None`` if unsupported."""
        self._check_machine(machine)
        if event not in self.events:
            raise ValueError(
                f"unknown event {event!r}; available events: {list(self.events)}"
            )
        return self.table[machine][event]

    def unified(self, machine: str, raw: str) -> str | None:
        """Unified event name for a raw header on ``machine``; ``None`` if absent."""
        self._check_machine(machine)
        return self.reverse[machine].get(raw)

    def order(self, selected: Sequence[str]) -> tuple[str, ...]:
        """Sort unified names into table order, rejecting and deduplicating."""
        unknown = [event for event in selected if event not in self.events]
        if unknown:
            raise ValueError(
                f"unknown event(s) {unknown}; available events: {list(self.events)}"
            )
        return tuple(sorted(set(selected), key=self.events.index))

    def validate(self, machine: str, selected: Sequence[str]) -> None:
        """Reject unknown names and events the machine cannot supply."""
        self._check_machine(machine)
        unknown = [event for event in selected if event not in self.events]
        if unknown:
            raise ValueError(
                f"unknown event(s) {unknown} for machine {machine!r}; "
                f"available events: {list(self.events)}"
            )
        for event in selected:
            if self.table[machine][event] is None:
                available = [
                    name
                    for name in self.events
                    if self.table[machine][name] is not None
                ]
                raise ValueError(
                    f"machine {machine!r} has no CSV column for event {event!r}; "
                    f"available events: {available}"
                )

    def resolve(self, machine: str, selected: Sequence[str]) -> dict[str, str]:
        """Map unified names to this machine's CSV headers."""
        self.validate(machine, selected)
        return {event: cast(str, self.table[machine][event]) for event in selected}

    def _check_machine(self, machine: str) -> None:
        if machine not in self.table:
            raise ValueError(
                f"unknown machine {machine!r}; available machines: {list(self.machines)}"
            )


def load_event_map(path: Path = EVENT_MAP_PATH) -> EventMap:
    """Read a machine-by-event CSV into an ``EventMap``.

    Empty and omitted trailing cells mean ``None``.  Duplicate machine rows and
    two unified events mapping to one raw header on the same machine are hard
    errors.
    """
    try:
        frame = pl.read_csv(path, infer_schema=False, null_values=[""])
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ValueError(f"event map {path}: {exc}") from exc

    columns = frame.columns
    if not columns or columns[0] != "machine":
        raise ValueError(f"event map {path} must start with a 'machine' column")
    events = tuple(name.strip() for name in columns[1:])
    if not events or any(not name for name in events):
        raise ValueError(f"event map {path} has an empty unified event name")

    table: dict[str, dict[str, str | None]] = {}
    reverse: dict[str, dict[str, str]] = {}
    for row in frame.iter_rows():
        machine = "" if row[0] is None else str(row[0]).strip()
        if not machine:
            raise ValueError(f"event map {path} has a row without a machine")
        if machine in table:
            raise ValueError(f"event map {path}: duplicate machine {machine!r}")
        mapping: dict[str, str | None] = {}
        headers: dict[str, str] = {}
        for event, cell in zip(events, row[1:], strict=True):
            raw = None if cell is None else str(cell).strip() or None
            mapping[event] = raw
            if raw is not None:
                if raw in headers:
                    raise ValueError(
                        f"event map {path}: duplicate header {raw!r} on "
                        f"{machine!r} for {headers[raw]!r} and {event!r}"
                    )
                headers[raw] = event
        table[machine] = mapping
        reverse[machine] = headers

    if not table:
        raise ValueError(f"event map {path} has no machine rows")
    return EventMap(tuple(table), events, table, reverse)


EVENT_MAP = load_event_map()
MACHINES = EVENT_MAP.machines
UNIFIED_EVENTS = EVENT_MAP.events
EVENT_COLUMNS = EVENT_MAP.table


def raw_name(machine: str, event: str) -> str | None:
    return EVENT_MAP.raw(machine, event)


def unified_name(machine: str, raw: str) -> str | None:
    return EVENT_MAP.unified(machine, raw)


def order(selected: Sequence[str]) -> tuple[str, ...]:
    return EVENT_MAP.order(selected)


def validate(machine: str, selected: Sequence[str]) -> None:
    EVENT_MAP.validate(machine, selected)


def resolve(machine: str, selected: Sequence[str]) -> dict[str, str]:
    return EVENT_MAP.resolve(machine, selected)
