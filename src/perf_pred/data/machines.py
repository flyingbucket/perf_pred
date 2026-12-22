"""Machine metadata loaded from ``machines.csv``.

Rows are the machine ids produced by ``index.scan``.  Each row names the CSV
host, the optional cpu suffix, the instruction set and the data family.  The
table is data, not code: adding a machine is a new CSV row.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

ARCHES = ("x86", "arm")
FAMILIES = ("perfcount", "magi", "perf_data")
MACHINES_PATH = Path(__file__).with_name("machines.csv")
_COLUMNS = ("machine", "host", "cpu", "arch", "family")


@dataclass(frozen=True)
class MachineMeta:
    machine: str
    host: str
    cpu: int | None
    arch: str
    family: str


@dataclass(frozen=True, eq=False)
class MachineTable:
    rows: tuple[MachineMeta, ...]
    by_id: dict[str, MachineMeta]

    def __getitem__(self, machine: str) -> MachineMeta:
        return self.by_id[machine]

    def __contains__(self, machine: object) -> bool:
        return machine in self.by_id

    @property
    def machines(self) -> tuple[str, ...]:
        return tuple(row.machine for row in self.rows)

    @property
    def arch_machines(self) -> dict[str, tuple[str, ...]]:
        return {
            arch: tuple(row.machine for row in self.rows if row.arch == arch)
            for arch in ARCHES
        }

    @property
    def perfcount_machines(self) -> tuple[str, ...]:
        return tuple(row.machine for row in self.rows if row.family == "perfcount")

    @property
    def magi_machines(self) -> tuple[str, ...]:
        return tuple(row.machine for row in self.rows if row.family == "magi")


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def load_machines(path: Path = MACHINES_PATH) -> MachineTable:
    """Read and validate a machine table.

    Missing columns, duplicate ids, an unknown arch/family, or a cpu suffix
    that disagrees with the machine id are hard errors.
    """
    try:
        frame = pl.read_csv(path, infer_schema=False, null_values=[""])
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ValueError(f"machine table {path}: {exc}") from exc
    missing = [name for name in _COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"machine table {path}: missing column(s) {missing}")

    rows: list[MachineMeta] = []
    by_id: dict[str, MachineMeta] = {}
    for row in frame.iter_rows():
        machine, host, cpu_text, arch, family = (_text(row[i]) for i in range(5))
        if not machine or not host:
            raise ValueError(f"machine table {path}: row has no machine or host")
        if machine in by_id:
            raise ValueError(f"machine table {path}: duplicate machine {machine!r}")
        if arch not in ARCHES:
            raise ValueError(
                f"machine table {path}: unknown arch {arch!r} for {machine!r}; "
                f"expected one of {list(ARCHES)}"
            )
        if family not in FAMILIES:
            raise ValueError(
                f"machine table {path}: unknown family {family!r} for {machine!r}; "
                f"expected one of {list(FAMILIES)}"
            )
        cpu = None
        if cpu_text:
            try:
                cpu = int(cpu_text)
            except ValueError:
                raise ValueError(
                    f"machine table {path}: cpu {cpu_text!r} for {machine!r} "
                    "is not an integer"
                ) from None
        expected = host if cpu is None else f"{host}_cpu{cpu}"
        if machine != expected:
            raise ValueError(
                f"machine table {path}: machine {machine!r} does not match "
                f"host/cpu ({expected!r})"
            )
        meta = MachineMeta(machine, host, cpu, arch, family)
        rows.append(meta)
        by_id[machine] = meta

    if not rows:
        raise ValueError(f"machine table {path} has no machine rows")
    return MachineTable(tuple(rows), by_id)


MACHINE_TABLE = load_machines()
MACHINES = MACHINE_TABLE.machines
ARCH_MACHINES = MACHINE_TABLE.arch_machines
PERFCOUNT_MACHINES = MACHINE_TABLE.perfcount_machines
MAGI_MACHINES = MACHINE_TABLE.magi_machines


def _meta(machine: str) -> MachineMeta:
    try:
        return MACHINE_TABLE[machine]
    except KeyError:
        raise ValueError(
            f"unknown machine {machine!r}; choose from {sorted(MACHINES)}"
        ) from None


def arch_of(machine: str) -> str:
    """Instruction-set group of a machine id."""
    return _meta(machine).arch


def host_of(machine: str) -> str:
    """CSV host directory of a machine id."""
    return _meta(machine).host


def cpu_of(machine: str) -> int | None:
    """CPU suffix of a machine id, or ``None`` when the host has one group."""
    return _meta(machine).cpu


def within_arch_pairs(machines: Sequence[str]) -> list[tuple[str, str]]:
    """Ordered same-architecture pairs, both directions, no self pairs."""
    return [
        (src, dst)
        for src in machines
        for dst in machines
        if src != dst and arch_of(src) == arch_of(dst)
    ]
